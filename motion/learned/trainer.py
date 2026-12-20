"""ACT / Diffusion training configuration and lazy LeRobot/PyTorch trainer."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect
import json
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from interface.experiment_log import compute_file_sha256
from interface.spec import load_robot_spec
from motion.learned.dataset_writer import _assert_no_privileged_keys, _atomic_write_text

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_RESUME_IGNORED_FIELDS: frozenset[str] = frozenset({"steps", "save_every_steps", "log_every_steps"})


class TrainConfig(BaseModel):
    """Strict, reproducible training configuration for ACT and Diffusion policies."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_type: Literal["act", "diffusion"]
    task: Literal["approach", "push_to"]
    seed: int = Field(ge=0)
    image_size: Literal[96, 128, 224] = 224
    chunk_len: Literal[5, 10, 20] = 10
    n_action_steps: int | None = Field(default=None, ge=1)
    horizon: int | None = Field(default=None, ge=1)
    use_proprio: bool = True
    vision_backbone: str = Field(default="resnet18", min_length=1)
    batch_size: int = Field(default=32, ge=1)
    steps: int = Field(default=50000, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    lr_backbone: float = Field(default=1e-5, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    kl_weight: float | None = Field(default=10.0, ge=0.0)
    n_obs_steps: int = Field(default=1, ge=1)
    num_workers: int = Field(default=2, ge=0)
    amp: bool = True
    grad_clip_norm: float = Field(default=10.0, gt=0.0)
    save_every_steps: int = Field(default=5000, ge=1)
    log_every_steps: int = Field(default=100, ge=1)
    max_episodes: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_policy_constraints(self) -> TrainConfig:
        if self.n_action_steps is not None and self.n_action_steps > self.chunk_len:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) must be <= chunk_len ({self.chunk_len})"
            )
        if self.horizon is not None and self.horizon < self.chunk_len:
            raise ValueError(f"horizon ({self.horizon}) must be >= chunk_len ({self.chunk_len})")
        if self.policy_type == "act" and self.kl_weight is None:
            raise ValueError("kl_weight must be set for policy_type='act'")
        return self

    @property
    def effective_n_action_steps(self) -> int:
        return int(self.n_action_steps if self.n_action_steps is not None else self.chunk_len)

    @property
    def effective_horizon(self) -> int:
        return int(self.horizon if self.horizon is not None else self.chunk_len)


def load_train_config(path: Path | str) -> TrainConfig:
    """Load and validate a YAML training configuration file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return TrainConfig.model_validate(raw)


def apply_config_overrides(cfg: TrainConfig, **overrides: Any) -> TrainConfig:
    """Apply non-None CLI/programmatic overrides and re-validate `TrainConfig`."""
    merged = cfg.model_dump()
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value
    return TrainConfig.model_validate(merged)


def compute_train_config_hash(cfg: TrainConfig, *, spec_hash: str = "") -> str:
    """Compute a deterministic SHA-256 hash of `TrainConfig` plus optional `spec_hash`."""
    payload = {
        "config": cfg.model_dump(mode="json"),
        "spec_hash": spec_hash,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compute_resume_hash(cfg: TrainConfig, *, spec_hash: str = "") -> str:
    """Hash fields that must stay identical when resuming a checkpoint across step extensions."""
    data = cfg.model_dump(mode="json")
    for field in _RESUME_IGNORED_FIELDS:
        data.pop(field, None)
    payload = {"config": data, "spec_hash": spec_hash}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_delta_timestamps(cfg: TrainConfig, fps: int) -> dict[str, list[float]]:
    """Build LeRobot `delta_timestamps` aligned to `fps` for ACT or Diffusion."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if cfg.policy_type == "act":
        return {"action": [i / float(fps) for i in range(cfg.chunk_len)]}

    obs_ts = [-(cfg.n_obs_steps - 1 - i) / float(fps) for i in range(cfg.n_obs_steps)]
    action_ts = [i / float(fps) for i in range(cfg.effective_horizon)]
    deltas: dict[str, list[float]] = {
        "observation.images.head": obs_ts,
        "action": action_ts,
    }
    if cfg.use_proprio:
        deltas["observation.state"] = obs_ts
    return deltas


def _import_first_available(candidates: tuple[str, ...]) -> Any:
    last_error: Exception | None = None
    for name in candidates:
        try:
            return importlib.import_module(name)
        except (ModuleNotFoundError, ImportError) as exc:
            last_error = exc
    raise ModuleNotFoundError(
        f"None of {candidates} could be imported"
    ) from last_error


def _import_attr_first_available(candidates: tuple[tuple[str, str], ...]) -> Any:
    last_error: Exception | None = None
    for mod_name, attr_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except (ModuleNotFoundError, ImportError) as exc:
            last_error = exc
            continue
        if hasattr(mod, attr_name):
            return getattr(mod, attr_name)
        last_error = AttributeError(f"Module '{mod_name}' has no attribute '{attr_name}'")
    raise ImportError(f"None of {candidates} could be resolved") from last_error


def _load_training_stack(policy_type: Literal["act", "diffusion"]) -> dict[str, Any]:
    """Lazily load PyTorch and LeRobot training classes without top-level GPU imports."""
    try:
        torch_mod = importlib.import_module("torch")
        lerobot_pkg = importlib.import_module("lerobot")
        ds_mod = _import_first_available(
            (
                "lerobot.datasets.lerobot_dataset",
                "lerobot.common.datasets.lerobot_dataset",
            )
        )
        dataset_to_policy_features = _import_attr_first_available(
            (
                ("lerobot.utils.feature_utils", "dataset_to_policy_features"),
                ("lerobot.datasets.utils", "dataset_to_policy_features"),
                ("lerobot.common.datasets.utils", "dataset_to_policy_features"),
            )
        )
        if policy_type == "act":
            cfg_mod = _import_first_available(
                (
                    "lerobot.policies.act.configuration_act",
                    "lerobot.common.policies.act.configuration_act",
                )
            )
            pol_mod = _import_first_available(
                (
                    "lerobot.policies.act.modeling_act",
                    "lerobot.common.policies.act.modeling_act",
                )
            )
            policy_cfg_cls = cfg_mod.ACTConfig
            policy_cls = pol_mod.ACTPolicy
        else:
            cfg_mod = _import_first_available(
                (
                    "lerobot.policies.diffusion.configuration_diffusion",
                    "lerobot.common.policies.diffusion.configuration_diffusion",
                )
            )
            pol_mod = _import_first_available(
                (
                    "lerobot.policies.diffusion.modeling_diffusion",
                    "lerobot.common.policies.diffusion.modeling_diffusion",
                )
            )
            policy_cfg_cls = cfg_mod.DiffusionConfig
            policy_cls = pol_mod.DiffusionPolicy
    except (ModuleNotFoundError, ImportError, AttributeError) as exc:
        raise RuntimeError(
            "PyTorch and LeRobot are required for policy training. "
            "Install the training stack with: uv sync --extra train"
        ) from exc

    make_pre_post: Any | None = None
    with contextlib.suppress(ModuleNotFoundError, ImportError, AttributeError):
        make_pre_post = _import_attr_first_available(
            (
                ("lerobot.policies.factory", "make_pre_post_processors"),
                ("lerobot.policies", "make_pre_post_processors"),
                ("lerobot.common.policies.factory", "make_pre_post_processors"),
            )
        )

    return {
        "torch": torch_mod,
        "torch_version": str(getattr(torch_mod, "__version__", "unknown")),
        "lerobot_version": str(getattr(lerobot_pkg, "__version__", "unknown")),
        "LeRobotDataset": ds_mod.LeRobotDataset,
        "LeRobotDatasetMetadata": ds_mod.LeRobotDatasetMetadata,
        "dataset_to_policy_features": dataset_to_policy_features,
        "PolicyConfig": policy_cfg_cls,
        "PolicyClass": policy_cls,
        "make_pre_post_processors": make_pre_post,
    }


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = res.stdout.strip()
        return commit if len(commit) >= 4 else "nogit"
    except Exception:
        return "nogit"


def _filter_kwargs_for_callable(fn: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return candidate_kwargs
    allowed = {
        name
        for name, param in sig.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in candidate_kwargs.items() if k in allowed}


def _resolve_device(torch_mod: Any, requested: str) -> str:
    if requested == "auto":
        return "cuda" if bool(torch_mod.cuda.is_available()) else "cpu"
    return requested


def _move_batch_to_device(batch: dict[str, Any], device: str, torch_mod: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, val in batch.items():
        if isinstance(val, torch_mod.Tensor):
            moved[key] = val.to(device, non_blocking=device.startswith("cuda"))
        else:
            moved[key] = val
    return moved


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _build_policy_config(
    cfg: TrainConfig,
    policy_cfg_cls: type[Any],
    policy_features: dict[str, Any],
    device: str,
) -> Any:
    input_features = {k: v for k, v in policy_features.items() if k != "action"}
    output_features = {k: v for k, v in policy_features.items() if k == "action"}
    candidates: dict[str, Any] = {
        "input_features": input_features,
        "output_features": output_features,
        "input_shapes": {k: getattr(v, "shape", v) for k, v in input_features.items()},
        "output_shapes": {k: getattr(v, "shape", v) for k, v in output_features.items()},
        "n_obs_steps": cfg.n_obs_steps,
        "chunk_size": cfg.chunk_len,
        "n_action_steps": cfg.effective_n_action_steps,
        "vision_backbone": cfg.vision_backbone,
        "device": device,
    }
    if cfg.policy_type == "act":
        candidates["kl_weight"] = float(cfg.kl_weight if cfg.kl_weight is not None else 10.0)
    else:
        candidates["horizon"] = cfg.effective_horizon

    filtered = _filter_kwargs_for_callable(policy_cfg_cls, candidates)
    return policy_cfg_cls(**filtered)


def _save_stage_checkpoint(
    *,
    output_path: Path,
    step: int,
    policy: Any,
    optimizer: Any,
    scaler: Any | None,
    preprocessor: Any | None,
    postprocessor: Any | None,
    torch_mod: Any,
    config_hash: str,
    resume_hash: str,
    wall_time_s: float,
    last_loss: float,
) -> Path:
    ckpt_dir = output_path / "checkpoints" / f"step_{step:07d}"
    model_dir = ckpt_dir / "pretrained_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(model_dir)

    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        prep_dir = ckpt_dir / "preprocessor"
        prep_dir.mkdir(parents=True, exist_ok=True)
        preprocessor.save_pretrained(prep_dir)
        preprocessor.save_pretrained(model_dir)
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        post_dir = ckpt_dir / "postprocessor"
        post_dir.mkdir(parents=True, exist_ok=True)
        postprocessor.save_pretrained(post_dir)
        postprocessor.save_pretrained(model_dir)

    state_payload: dict[str, Any] = {
        "step": int(step),
        "config_hash": config_hash,
        "resume_hash": resume_hash,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "wall_time_s": float(wall_time_s),
        "last_loss": float(last_loss),
    }
    torch_mod.save(state_payload, ckpt_dir / "trainer_state.pt")

    latest_dir = output_path / "checkpoints" / "latest"
    tmp_latest = output_path / "checkpoints" / ".latest_tmp"
    if tmp_latest.exists():
        shutil.rmtree(tmp_latest)
    # Copy instead of symlink for reliable sync with Google Drive on Colab.
    shutil.copytree(ckpt_dir, tmp_latest)
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    tmp_latest.replace(latest_dir)
    return ckpt_dir


def _resolve_resume_dir(output_path: Path, resume_from: Path | str | None) -> Path | None:
    if resume_from is None:
        return None
    if str(resume_from) == "auto":
        candidate = output_path / "checkpoints" / "latest"
        return candidate if (candidate / "trainer_state.pt").exists() else None
    candidate = Path(resume_from)
    if not (candidate / "trainer_state.pt").exists():
        raise FileNotFoundError(f"Resume checkpoint missing trainer_state.pt: {candidate}")
    return candidate


def train_policy(
    config: TrainConfig,
    dataset_dir: Path | str,
    output_dir: Path | str,
    *,
    repo_id: str | None = None,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
    device: str = "auto",
    resume_from: Path | str | None = None,
) -> dict[str, Any]:
    """Train an ACT or Diffusion policy on a converted LeRobotDataset with stage checkpointing."""
    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    resolved_spec_path = Path(spec_path)
    load_robot_spec(resolved_spec_path)
    spec_hash = compute_file_sha256(resolved_spec_path)
    config_hash = compute_train_config_hash(config, spec_hash=spec_hash)
    resume_hash = _compute_resume_hash(config, spec_hash=spec_hash)

    manifest_meta = _load_json_if_exists(dataset_path / "meta" / "conversion_manifest.json")
    info_meta = _load_json_if_exists(dataset_path / "meta" / "info.json")
    if manifest_meta is not None:
        _assert_no_privileged_keys(manifest_meta, "conversion_manifest.json")
        if config.use_proprio and manifest_meta.get("include_proprio") is False:
            raise ValueError(
                "Config requests use_proprio=True, but dataset manifest has include_proprio=False"
            )
        ds_image_size = manifest_meta.get("image_size")
        if ds_image_size is not None and int(ds_image_size) != config.image_size:
            raise ValueError(
                f"Config image_size ({config.image_size}) != dataset image_size ({ds_image_size})"
            )
    if info_meta is not None:
        _assert_no_privileged_keys(info_meta, "info.json")

    resolved_repo_id = (
        repo_id.strip()
        if isinstance(repo_id, str) and repo_id.strip()
        else str((manifest_meta or {}).get("repo_id", "")).strip()
    )
    if not resolved_repo_id:
        raise ValueError(
            "repo_id is required when meta/conversion_manifest.json does not specify one"
        )

    stack = _load_training_stack(config.policy_type)
    torch_mod = stack["torch"]
    resolved_device = _resolve_device(torch_mod, device)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch_mod.manual_seed(config.seed)
    if bool(torch_mod.cuda.is_available()):
        torch_mod.cuda.manual_seed_all(config.seed)
        if hasattr(torch_mod.cuda, "reset_peak_memory_stats"):
            torch_mod.cuda.reset_peak_memory_stats()

    ds_metadata = stack["LeRobotDatasetMetadata"](resolved_repo_id, root=dataset_path)
    fps = int(getattr(ds_metadata, "fps", (manifest_meta or {}).get("fps", 15)))
    delta_timestamps = build_delta_timestamps(config, fps)

    raw_features = stack["dataset_to_policy_features"](ds_metadata.features)
    _assert_no_privileged_keys({k: True for k in raw_features}, "policy_features")
    if not config.use_proprio:
        raw_features = {k: v for k, v in raw_features.items() if k != "observation.state"}

    policy_cfg = _build_policy_config(config, stack["PolicyConfig"], raw_features, resolved_device)
    policy_cls = stack["PolicyClass"]

    resume_dir = _resolve_resume_dir(output_path, resume_from)
    resumed_from_str: str | None = None
    start_step = 0
    prior_wall_time_s = 0.0
    last_loss = 0.0
    saved_state: dict[str, Any] | None = None

    if resume_dir is not None:
        saved_state = torch_mod.load(resume_dir / "trainer_state.pt", map_location=resolved_device)
        saved_resume_hash = saved_state.get("resume_hash")
        saved_config_hash = saved_state.get("config_hash")
        if saved_resume_hash is not None:
            if saved_resume_hash != resume_hash:
                raise ValueError(
                    "Resume checkpoint config_hash mismatch: incompatible training configuration"
                )
        elif saved_config_hash != config_hash:
            raise ValueError(
                "Resume checkpoint config_hash mismatch: incompatible training configuration"
            )
        policy = policy_cls.from_pretrained(resume_dir / "pretrained_model")
        start_step = int(saved_state.get("step", 0))
        prior_wall_time_s = float(saved_state.get("wall_time_s", 0.0))
        last_loss = float(saved_state.get("last_loss", 0.0))
        resumed_from_str = str(resume_dir)
    else:
        policy_init_kwargs = _filter_kwargs_for_callable(
            policy_cls,
            {"config": policy_cfg, "dataset_stats": getattr(ds_metadata, "stats", None)},
        )
        policy = policy_cls(**policy_init_kwargs)

    policy.to(resolved_device)
    policy.train()

    preprocessor: Any | None = None
    postprocessor: Any | None = None
    make_pre_post = stack["make_pre_post_processors"]
    if make_pre_post is not None:
        sig = inspect.signature(make_pre_post)
        pp_candidates: dict[str, Any] = {
            "dataset_stats": getattr(ds_metadata, "stats", None),
        }
        if "policy_cfg" in sig.parameters:
            pp_candidates["policy_cfg"] = policy_cfg
        elif "config" in sig.parameters:
            pp_candidates["config"] = policy_cfg
        else:
            pp_candidates["policy_cfg"] = policy_cfg
        pp_kwargs = _filter_kwargs_for_callable(make_pre_post, pp_candidates)
        preprocessor, postprocessor = make_pre_post(**pp_kwargs)

    num_meta_episodes = int(
        getattr(ds_metadata, "total_episodes", (manifest_meta or {}).get("num_episodes", 0))
    )
    ds_kwargs: dict[str, Any] = {
        "repo_id": resolved_repo_id,
        "root": dataset_path,
        "delta_timestamps": delta_timestamps,
    }
    if config.max_episodes is not None and num_meta_episodes > 0:
        limit = min(num_meta_episodes, config.max_episodes)
        ds_kwargs["episodes"] = list(range(limit))
    dataset_cls = stack["LeRobotDataset"]
    dataset = dataset_cls(**_filter_kwargs_for_callable(dataset_cls, ds_kwargs))

    num_episodes = int(getattr(dataset, "num_episodes", num_meta_episodes))
    total_frames = int(len(dataset))

    optimizer = torch_mod.optim.AdamW(
        policy.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    use_amp = bool(config.amp and resolved_device.startswith("cuda"))
    scaler: Any | None = None
    if use_amp and hasattr(torch_mod, "amp") and hasattr(torch_mod.amp, "GradScaler"):
        scaler = torch_mod.amp.GradScaler("cuda")
    elif use_amp and hasattr(torch_mod.cuda, "amp"):
        scaler = torch_mod.cuda.amp.GradScaler()

    if saved_state is not None:
        optimizer.load_state_dict(saved_state["optimizer_state_dict"])
        if scaler is not None and saved_state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(saved_state["scaler_state_dict"])

    dataloader = torch_mod.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=resolved_device.startswith("cuda"),
        drop_last=False,
    )

    def _infinite_batches() -> Any:
        while True:
            yield from dataloader

    batch_iter = _infinite_batches()
    t_start = time.perf_counter()
    last_ckpt_dir = resume_dir

    for step in range(start_step + 1, config.steps + 1):
        batch = next(batch_iter)
        if not config.use_proprio:
            batch = {k: v for k, v in batch.items() if k != "observation.state"}
        batch = _move_batch_to_device(batch, resolved_device, torch_mod)
        if preprocessor is not None:
            batch = preprocessor(batch)

        optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch_mod.autocast(device_type="cuda", enabled=True)
            if use_amp and hasattr(torch_mod, "autocast")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            out = policy.forward(batch)
            loss = out[0] if isinstance(out, tuple) else out

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch_mod.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch_mod.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip_norm)
            optimizer.step()

        last_loss = float(loss.detach().item())
        if step % config.save_every_steps == 0 or step == config.steps:
            elapsed_now = prior_wall_time_s + (time.perf_counter() - t_start)
            last_ckpt_dir = _save_stage_checkpoint(
                output_path=output_path,
                step=step,
                policy=policy,
                optimizer=optimizer,
                scaler=scaler,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                torch_mod=torch_mod,
                config_hash=config_hash,
                resume_hash=resume_hash,
                wall_time_s=elapsed_now,
                last_loss=last_loss,
            )

    final_wall_time_s = prior_wall_time_s + (time.perf_counter() - t_start)
    final_model_dir = output_path / "pretrained_model"
    final_model_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(final_model_dir)
    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        preprocessor.save_pretrained(final_model_dir)
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        postprocessor.save_pretrained(final_model_dir)

    peak_vram_mb = 0.0
    if bool(torch_mod.cuda.is_available()) and hasattr(torch_mod.cuda, "max_memory_allocated"):
        peak_vram_mb = round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

    completed_steps = max(start_step, config.steps)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "policy_type": config.policy_type,
        "task": config.task,
        "seed": config.seed,
        "git_commit": _git_commit(),
        "spec_hash": spec_hash,
        "config_hash": config_hash,
        "dataset_dir": str(dataset_path),
        "repo_id": resolved_repo_id,
        "num_episodes": num_episodes,
        "total_frames": total_frames,
        "completed_steps": completed_steps,
        "final_loss": last_loss,
        "wall_time_s": round(final_wall_time_s, 3),
        "peak_vram_mb": peak_vram_mb,
        "device": resolved_device,
        "lerobot_version": stack["lerobot_version"],
        "torch_version": stack["torch_version"],
        "checkpoint_dir": str(last_ckpt_dir) if last_ckpt_dir is not None else str(final_model_dir),
        "resumed_from": resumed_from_str,
        "config": config.model_dump(mode="json"),
    }
    _atomic_write_text(
        output_path / "train_manifest.json",
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
    )
    return manifest
