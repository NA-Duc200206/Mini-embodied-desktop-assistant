"""Lazy ACT / Diffusion checkpoint adapter implementing `SkillPolicy` over `Observation`."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import math
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from interface.spec import RobotSpec
from interface.types import ActionChunk, Observation
from motion.learned.dataset_writer import _assert_no_privileged_keys
from motion.learned.lerobot_bridge import resize_rgb_uint8


def _import_first_available(candidates: tuple[str, ...]) -> Any:
    last_error: Exception | None = None
    for name in candidates:
        try:
            return importlib.import_module(name)
        except (ModuleNotFoundError, ImportError) as exc:
            last_error = exc
    raise ModuleNotFoundError(f"None of {candidates} could be imported") from last_error


def _load_inference_stack(policy_type: Literal["act", "diffusion"]) -> dict[str, Any]:
    """Lazily import PyTorch and LeRobot policy classes without top-level GPU dependencies."""
    try:
        torch_mod = importlib.import_module("torch")
        if policy_type == "act":
            pol_mod = _import_first_available(
                (
                    "lerobot.policies.act.modeling_act",
                    "lerobot.common.policies.act.modeling_act",
                )
            )
            policy_cls = pol_mod.ACTPolicy
        else:
            pol_mod = _import_first_available(
                (
                    "lerobot.policies.diffusion.modeling_diffusion",
                    "lerobot.common.policies.diffusion.modeling_diffusion",
                )
            )
            policy_cls = pol_mod.DiffusionPolicy
    except (ModuleNotFoundError, ImportError, AttributeError) as exc:
        raise RuntimeError(
            "PyTorch and LeRobot are required to load trained checkpoints. "
            "Install the training stack with: uv sync --extra train"
        ) from exc

    processor_cls: Any | None = None
    with contextlib.suppress(ModuleNotFoundError, ImportError, AttributeError):
        proc_mod = _import_first_available(
            (
                "lerobot.processor",
                "lerobot.policies.factory",
                "lerobot.common.policies.factory",
            )
        )
        processor_cls = getattr(proc_mod, "PolicyProcessorPipeline", None)

    make_pre_post: Any | None = None
    for mod_name in (
        "lerobot.policies.factory",
        "lerobot.policies",
        "lerobot.common.policies.factory",
    ):
        with contextlib.suppress(ModuleNotFoundError, ImportError, AttributeError):
            factory_mod = importlib.import_module(mod_name)
            candidate = getattr(factory_mod, "make_pre_post_processors", None)
            if callable(candidate):
                make_pre_post = candidate
                break

    return {
        "torch": torch_mod,
        "PolicyClass": policy_cls,
        "PolicyProcessorPipeline": processor_cls,
        "make_pre_post_processors": make_pre_post,
    }


def load_train_manifest(checkpoint_dir: Path | str) -> dict[str, Any]:
    """Locate and validate `train_manifest.json` near a checkpoint directory if present."""
    ckpt_path = Path(checkpoint_dir)
    for candidate in (
        ckpt_path / "train_manifest.json",
        ckpt_path.parent / "train_manifest.json",
        ckpt_path.parent.parent / "train_manifest.json",
    ):
        if candidate.exists():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object in {candidate}")
            _assert_no_privileged_keys(data, candidate.name)
            return data
    return {}


class ACTPolicyAdapter:
    """Adapt a trained ACT/Diffusion checkpoint (or mock callable) to `SkillPolicy`."""

    def __init__(
        self,
        checkpoint_dir: Path | str | None,
        spec: RobotSpec,
        *,
        n_action_steps: int | None = None,
        temporal_ensemble_coeff: float | None = None,
        device: str = "auto",
        image_size: int | None = None,
        use_proprio: bool | None = None,
        policy_type: Literal["act", "diffusion"] | None = None,
        policy_fn: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None,
    ) -> None:
        if checkpoint_dir is None and policy_fn is None:
            raise ValueError("Provide either checkpoint_dir or policy_fn")

        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self._spec = spec
        self._hz = float(spec.control.policy_hz)
        self._action_dim = len(spec.policy_action_names())
        self._device_req = device
        self._policy_fn = policy_fn

        self._manifest: dict[str, Any] = (
            load_train_manifest(self._checkpoint_dir) if self._checkpoint_dir is not None else {}
        )
        cfg_meta = self._manifest.get("config", {})
        if not isinstance(cfg_meta, dict):
            cfg_meta = {}

        resolved_policy_type = policy_type or self._manifest.get("policy_type") or "act"
        if resolved_policy_type not in ("act", "diffusion"):
            raise ValueError(
                f"Unsupported policy_type {resolved_policy_type!r}; expected 'act' or 'diffusion'"
            )
        self._policy_type: Literal["act", "diffusion"] = resolved_policy_type

        default_h = int(spec.sensors.head_camera.resolution[0])
        self._image_size = int(
            image_size
            if image_size is not None
            else cfg_meta.get("image_size", default_h)
        )
        if self._image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self._image_size}")

        self._use_proprio = bool(
            use_proprio if use_proprio is not None else cfg_meta.get("use_proprio", True)
        )

        default_steps = int(
            cfg_meta.get("n_action_steps")
            or cfg_meta.get("chunk_len")
            or spec.control.chunk_len
        )
        self._n_action_steps = int(n_action_steps if n_action_steps is not None else default_steps)
        if self._n_action_steps < 1:
            raise ValueError(f"n_action_steps must be >= 1, got {self._n_action_steps}")

        if temporal_ensemble_coeff is not None and (
            not math.isfinite(temporal_ensemble_coeff) or temporal_ensemble_coeff <= 0.0
        ):
            raise ValueError(
                f"temporal_ensemble_coeff must be positive finite or None, "
                f"got {temporal_ensemble_coeff}"
            )
        self._temporal_ensemble_coeff = temporal_ensemble_coeff
        self._config_hash = str(self._manifest.get("config_hash", "")).strip()

        self._loaded = False
        self._torch: Any | None = None
        self._device = "cpu"
        self._policy: Any | None = None
        self._preprocessor: Any | None = None
        self._postprocessor: Any | None = None

        self._action_queue: deque[np.ndarray] = deque()
        self._ensemble_history: list[tuple[int, np.ndarray]] = []
        self._step_counter = 0
        self._chunk_id = 0
        self.inference_times_ms: list[float] = []

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def use_proprio(self) -> bool:
        return self._use_proprio

    @property
    def n_action_steps(self) -> int:
        return self._n_action_steps

    @property
    def policy_type(self) -> Literal["act", "diffusion"]:
        return self._policy_type

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    @property
    def mean_inference_ms(self) -> float:
        if not self.inference_times_ms:
            return 0.0
        return float(sum(self.inference_times_ms) / len(self.inference_times_ms))

    def _resolve_model_dir(self) -> Path:
        assert self._checkpoint_dir is not None
        sub = self._checkpoint_dir / "pretrained_model"
        if sub.exists():
            return sub
        if self._checkpoint_dir.exists():
            return self._checkpoint_dir
        raise FileNotFoundError(f"Checkpoint directory does not exist: {self._checkpoint_dir}")

    def _ensure_loaded(self) -> None:
        if self._policy_fn is not None or self._loaded:
            return
        model_dir = self._resolve_model_dir()
        stack = _load_inference_stack(self._policy_type)
        torch_mod = stack["torch"]
        device = (
            ("cuda" if bool(torch_mod.cuda.is_available()) else "cpu")
            if self._device_req == "auto"
            else self._device_req
        )
        policy = stack["PolicyClass"].from_pretrained(model_dir)
        policy.to(device)
        policy.eval()

        processor_cls = stack["PolicyProcessorPipeline"]
        make_pre_post = stack.get("make_pre_post_processors")
        preprocessor = None
        postprocessor = None
        base_dir = model_dir.parent if model_dir.name == "pretrained_model" else model_dir
        if make_pre_post is not None and (model_dir / "policy_preprocessor.json").exists():
            with contextlib.suppress(Exception):
                sig = inspect.signature(make_pre_post)
                pp_kwargs: dict[str, Any] = {}
                if "policy_cfg" in sig.parameters:
                    pp_kwargs["policy_cfg"] = policy.config
                elif "config" in sig.parameters:
                    pp_kwargs["config"] = policy.config
                if "pretrained_path" in sig.parameters:
                    pp_kwargs["pretrained_path"] = model_dir
                if "preprocessor_overrides" in sig.parameters:
                    pp_kwargs["preprocessor_overrides"] = {
                        "device_processor": {"device": device}
                    }
                preprocessor, postprocessor = make_pre_post(**pp_kwargs)
        if (
            (preprocessor is None or postprocessor is None)
            and processor_cls is not None
            and hasattr(processor_cls, "from_pretrained")
        ):
            prep_dir = base_dir / "preprocessor"
            post_dir = base_dir / "postprocessor"
            if prep_dir.exists() and preprocessor is None:
                with contextlib.suppress(Exception):
                    preprocessor = processor_cls.from_pretrained(prep_dir)
            if post_dir.exists() and postprocessor is None:
                with contextlib.suppress(Exception):
                    postprocessor = processor_cls.from_pretrained(post_dir)

        self._torch = torch_mod
        self._device = device
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._loaded = True

    def _prepare_inputs(self, obs: Observation) -> dict[str, np.ndarray]:
        obs.validate(self._spec)
        img_hwc = resize_rgb_uint8(obs.image, (self._image_size, self._image_size))
        img_chw = np.transpose(img_hwc.astype(np.float32) / 255.0, (2, 0, 1))
        inputs: dict[str, np.ndarray] = {
            "observation.images.head": np.expand_dims(img_chw, axis=0).astype(
                np.float32, copy=False
            ),
        }
        if self._use_proprio:
            inputs["observation.state"] = obs.to_proprio_vector().reshape(1, 8).astype(
                np.float32, copy=False
            )
        return inputs

    def _normalize_sequence(self, raw_actions: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_actions, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self._action_dim:
            raise ValueError(
                f"Expected predicted action shape (T>=1, {self._action_dim}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Policy predicted non-finite actions")
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

    def _infer_sequence(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        if self._policy_fn is not None:
            return self._normalize_sequence(self._policy_fn(inputs))

        self._ensure_loaded()
        assert self._torch is not None and self._policy is not None
        torch_mod = self._torch
        batch = {k: torch_mod.from_numpy(v).to(self._device) for k, v in inputs.items()}

        with torch_mod.no_grad():
            if self._preprocessor is not None:
                batch = self._preprocessor(batch)
            if hasattr(self._policy, "predict_action_chunk"):
                out = self._policy.predict_action_chunk(batch)
            else:
                out = self._policy.select_action(batch)
            if self._postprocessor is not None:
                out = self._postprocessor(out)
            if isinstance(out, torch_mod.Tensor):
                raw_np = out.detach().cpu().numpy()
            else:
                raw_np = np.asarray(out, dtype=np.float32)
        return self._normalize_sequence(raw_np)

    def _temporal_ensemble_step(self, seq: np.ndarray) -> np.ndarray:
        assert self._temporal_ensemble_coeff is not None
        coeff = float(self._temporal_ensemble_coeff)
        curr_step = self._step_counter
        self._ensemble_history.append((curr_step, seq))

        weighted_sum = np.zeros((self._action_dim,), dtype=np.float64)
        total_weight = 0.0
        kept: list[tuple[int, np.ndarray]] = []
        for start_step, pred_seq in self._ensemble_history:
            offset = curr_step - start_step
            if 0 <= offset < pred_seq.shape[0]:
                weight = math.exp(-coeff * float(offset))
                weighted_sum += weight * pred_seq[offset].astype(np.float64)
                total_weight += weight
                if offset + 1 < pred_seq.shape[0]:
                    kept.append((start_step, pred_seq))
        self._ensemble_history = kept
        self._step_counter += 1

        if total_weight <= 0.0:
            return seq[0].copy()
        avg = (weighted_sum / total_weight).astype(np.float32)
        return np.clip(avg, -1.0, 1.0).astype(np.float32, copy=False)

    def reset(self) -> None:
        """Reset buffered chunks, temporal ensemble history, and internal policy state."""
        self._action_queue.clear()
        self._ensemble_history.clear()
        self._step_counter = 0
        self._chunk_id = 0
        if self._policy is not None and hasattr(self._policy, "reset"):
            self._policy.reset()

    def predict_chunk(self, obs: Observation) -> ActionChunk:
        """Run inference from `obs` and return a validated normalized `(T, 4)` `ActionChunk`."""
        inputs = self._prepare_inputs(obs)
        t0 = time.perf_counter()
        seq = self._infer_sequence(inputs)
        self.inference_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if self._temporal_ensemble_coeff is not None:
            step_action = self._temporal_ensemble_step(seq)
            actions = step_action.reshape(1, self._action_dim)
        else:
            actions = seq[: self._n_action_steps]

        chunk = ActionChunk(actions=actions, hz=self._hz, chunk_id=self._chunk_id)
        chunk.validate(self._spec)
        self._chunk_id += 1
        return chunk

    def predict_step(self, obs: Observation) -> np.ndarray:
        """Return one `(4,) float32` action per `15 Hz` tick, consuming buffered chunks."""
        if self._temporal_ensemble_coeff is not None:
            return self.predict_chunk(obs).actions[0].copy()
        if not self._action_queue:
            chunk = self.predict_chunk(obs)
            for row in chunk.actions:
                self._action_queue.append(row.copy())
        return self._action_queue.popleft()
