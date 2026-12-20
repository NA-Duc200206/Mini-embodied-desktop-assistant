"""Unit tests for training YAML configs, trainer resume logic, and CLI (no GPU deps)."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from motion.learned import trainer as trainer_mod
from motion.learned.trainer import (
    TrainConfig,
    apply_config_overrides,
    build_delta_timestamps,
    compute_train_config_hash,
    load_train_config,
    train_policy,
)
from scripts import train_policy as train_cli

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CFG_DIR = ROOT / "configs" / "train"
SPEC_PATH = ROOT / "robot_spec.yaml"


def test_all_train_yaml_configs_validate_and_have_expected_defaults() -> None:
    expected = ("act_approach.yaml", "act_push_to.yaml", "diffusion_fallback.yaml")
    found = sorted(p.name for p in TRAIN_CFG_DIR.glob("*.yaml"))
    assert found == sorted(expected)

    act_approach = load_train_config(TRAIN_CFG_DIR / "act_approach.yaml")
    assert act_approach.policy_type == "act"
    assert act_approach.task == "approach"
    assert act_approach.image_size == 224
    assert act_approach.chunk_len == 10
    assert act_approach.effective_n_action_steps == 10
    assert act_approach.use_proprio is True
    assert act_approach.kl_weight == pytest.approx(10.0)

    act_push = load_train_config(TRAIN_CFG_DIR / "act_push_to.yaml")
    assert act_push.policy_type == "act"
    assert act_push.task == "push_to"
    assert act_push.steps == 80000

    diffusion = load_train_config(TRAIN_CFG_DIR / "diffusion_fallback.yaml")
    assert diffusion.policy_type == "diffusion"
    assert diffusion.effective_horizon == 16
    assert diffusion.n_obs_steps == 2
    assert diffusion.effective_n_action_steps == 8
    assert diffusion.kl_weight is None


def test_train_config_rejects_invalid_values_and_extra_fields() -> None:
    base = load_train_config(TRAIN_CFG_DIR / "act_approach.yaml").model_dump()

    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**base, "unexpected_key": 123})
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**base, "image_size": 64})
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**base, "chunk_len": 7})
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**base, "n_action_steps": 12})
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**base, "horizon": 5})
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**base, "kl_weight": None})


def test_apply_config_overrides_and_stable_config_hash() -> None:
    base = load_train_config(TRAIN_CFG_DIR / "act_approach.yaml")
    h1 = compute_train_config_hash(base, spec_hash="abc123")
    h2 = compute_train_config_hash(base, spec_hash="abc123")
    assert h1 == h2 and len(h1) == 64

    overridden = apply_config_overrides(
        base,
        image_size=96,
        chunk_len=20,
        use_proprio=False,
        vision_backbone="resnet34",
        max_episodes=1000,
        seed=7,
    )
    assert overridden.image_size == 96
    assert overridden.chunk_len == 20
    assert overridden.use_proprio is False
    assert overridden.vision_backbone == "resnet34"
    assert overridden.max_episodes == 1000
    assert overridden.seed == 7
    assert compute_train_config_hash(overridden, spec_hash="abc123") != h1
    assert compute_train_config_hash(base, spec_hash="other") != h1

    act_deltas = build_delta_timestamps(base, fps=15)
    assert len(act_deltas["action"]) == 10
    assert act_deltas["action"][0] == pytest.approx(0.0)

    diff_cfg = load_train_config(TRAIN_CFG_DIR / "diffusion_fallback.yaml")
    diff_deltas = build_delta_timestamps(diff_cfg, fps=15)
    assert len(diff_deltas["observation.images.head"]) == 2
    assert diff_deltas["observation.images.head"][-1] == pytest.approx(0.0)
    assert len(diff_deltas["action"]) == 16
    assert "observation.state" in diff_deltas
    no_prop_diff = apply_config_overrides(diff_cfg, use_proprio=False)
    assert "observation.state" not in build_delta_timestamps(no_prop_diff, fps=15)


def test_missing_training_stack_raises_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise ModuleNotFoundError(f"No module named '{name}'")

    monkeypatch.setattr(importlib, "import_module", _fail_import)
    with pytest.raises(RuntimeError, match="uv sync --extra train"):
        trainer_mod._load_training_stack("act")


def test_load_training_stack_resolves_lerobot_070_feature_utils(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    def _sentinel_fn(features: dict[str, Any]) -> dict[str, Any]:
        return dict(features)

    def _sentinel_pp(**kwargs: Any) -> tuple[None, None]:
        del kwargs
        return (None, None)

    fake_modules = {
        "torch": types.SimpleNamespace(__version__="2.15.0"),
        "lerobot": types.SimpleNamespace(__version__="0.7.0"),
        "lerobot.datasets.lerobot_dataset": types.SimpleNamespace(
            LeRobotDataset=object, LeRobotDatasetMetadata=object
        ),
        # Simulate lerobot 0.7.0 where datasets.utils no longer exposes dataset_to_policy_features
        "lerobot.datasets.utils": types.SimpleNamespace(),
        "lerobot.utils.feature_utils": types.SimpleNamespace(
            dataset_to_policy_features=_sentinel_fn
        ),
        "lerobot.policies.act.configuration_act": types.SimpleNamespace(ACTConfig=object),
        "lerobot.policies.act.modeling_act": types.SimpleNamespace(ACTPolicy=object),
        "lerobot.policies.factory": types.SimpleNamespace(
            make_pre_post_processors=_sentinel_pp
        ),
    }

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        if name in fake_modules:
            return fake_modules[name]
        raise ModuleNotFoundError(f"No module named '{name}'")

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    stack = trainer_mod._load_training_stack("act")
    assert stack["dataset_to_policy_features"] is _sentinel_fn
    assert stack["make_pre_post_processors"] is _sentinel_pp
    assert stack["lerobot_version"] == "0.7.0"


def test_train_policy_cli_dry_run_and_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    rc = train_cli.main(
        [
            "--config",
            str(TRAIN_CFG_DIR / "act_approach.yaml"),
            "--dry-run",
            "--image-size",
            "128",
            "--chunk-len",
            "5",
            "--n-action-steps",
            "5",
            "--no-proprio",
            "--backbone",
            "resnet34",
            "--max-episodes",
            "100",
            "--seed",
            "99",
            "--steps",
            "20",
            "--no-amp",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["config_hash"]) == 64
    assert len(payload["spec_hash"]) == 64
    cfg = payload["config"]
    assert cfg["image_size"] == 128
    assert cfg["chunk_len"] == 5
    assert cfg["n_action_steps"] == 5
    assert cfg["use_proprio"] is False
    assert cfg["vision_backbone"] == "resnet34"
    assert cfg["max_episodes"] == 100
    assert cfg["seed"] == 99
    assert cfg["steps"] == 20
    assert cfg["amp"] is False


def test_trainer_has_no_static_torch_lerobot_or_backend_imports() -> None:
    forbidden = {"torch", "lerobot", "mujoco", "serial", "socket", "sim"}
    for path in (
        ROOT / "motion" / "learned" / "trainer.py",
        ROOT / "scripts" / "train_policy.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                names = set()
            assert not (names & forbidden), f"{path} imports forbidden module {names & forbidden}"


class _FakeTensor:
    def __init__(self, value: float) -> None:
        self.value = value

    def to(self, device: str, non_blocking: bool = False) -> _FakeTensor:
        del device, non_blocking
        return self

    def backward(self) -> None:
        return None

    def detach(self) -> _FakeTensor:
        return self

    def item(self) -> float:
        return self.value


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def manual_seed_all(seed: int) -> None:
        del seed


class _FakeOptim:
    def __init__(self, params: Any, lr: float, weight_decay: float) -> None:
        del params
        self.lr = lr
        self.weight_decay = weight_decay
        self.steps_taken = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        del set_to_none

    def step(self) -> None:
        self.steps_taken += 1

    def state_dict(self) -> dict[str, Any]:
        return {"steps_taken": self.steps_taken, "lr": self.lr}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.steps_taken = int(state["steps_taken"])


class _FakeTorch:
    Tensor = _FakeTensor
    cuda = _FakeCuda()

    class optim:
        AdamW = _FakeOptim

    class nn:
        class utils:
            @staticmethod
            def clip_grad_norm_(params: Any, max_norm: float) -> float:
                del params, max_norm
                return 0.1

    class utils:
        class data:
            class DataLoader:
                def __init__(self, dataset: Any, batch_size: int, **kwargs: Any) -> None:
                    del batch_size, kwargs
                    self._dataset = dataset

                def __iter__(self) -> Any:
                    for idx in range(len(self._dataset)):
                        yield self._dataset[idx]

    @staticmethod
    def manual_seed(seed: int) -> None:
        del seed

    @staticmethod
    def save(obj: Any, path: Path) -> None:
        Path(path).write_text(json.dumps(obj), encoding="utf-8")

    @staticmethod
    def load(path: Path, map_location: str = "cpu") -> dict[str, Any]:
        del map_location
        return json.loads(Path(path).read_text(encoding="utf-8"))


class _FakePolicyConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakePolicy:
    forward_calls = 0

    def __init__(self, config: Any) -> None:
        self.config = config
        self.step_val = 0

    def to(self, device: str) -> _FakePolicy:
        del device
        return self

    def train(self) -> None:
        return None

    def parameters(self) -> list[Any]:
        return []

    def forward(self, batch: dict[str, Any]) -> tuple[_FakeTensor, dict[str, float]]:
        del batch
        _FakePolicy.forward_calls += 1
        self.step_val += 1
        return _FakeTensor(1.0 / self.step_val), {"loss": 1.0 / self.step_val}

    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "model.json").write_text(
            json.dumps({"step_val": self.step_val}), encoding="utf-8"
        )

    @classmethod
    def from_pretrained(cls, model_dir: Path) -> _FakePolicy:
        data = json.loads((Path(model_dir) / "model.json").read_text(encoding="utf-8"))
        inst = cls(config=None)
        inst.step_val = int(data["step_val"])
        return inst


class _FakeMetadata:
    def __init__(self, repo_id: str, root: Path) -> None:
        del repo_id, root
        self.fps = 15
        self.total_episodes = 5
        self.stats: dict[str, Any] = {}
        self.features = {
            "observation.images.head": {"dtype": "video", "shape": (224, 224, 3)},
            "observation.state": {"dtype": "float32", "shape": (8,)},
            "action": {"dtype": "float32", "shape": (4,)},
        }


class _FakeDataset:
    def __init__(
        self,
        repo_id: str,
        root: Path,
        delta_timestamps: dict[str, list[float]],
        episodes: list[int] | None = None,
    ) -> None:
        del repo_id, root, delta_timestamps
        self.num_episodes = len(episodes) if episodes is not None else 5

    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, Any]:
        del idx
        return {
            "observation.images.head": _FakeTensor(0.5),
            "observation.state": _FakeTensor(0.1),
            "action": _FakeTensor(0.0),
        }


def test_train_policy_end_to_end_and_resume_with_mock_stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakePolicy.forward_calls = 0
    mock_stack = {
        "torch": _FakeTorch,
        "torch_version": "2.15.0+mock",
        "lerobot_version": "0.7.0+mock",
        "LeRobotDataset": _FakeDataset,
        "LeRobotDatasetMetadata": _FakeMetadata,
        "dataset_to_policy_features": lambda features: dict(features),
        "PolicyConfig": _FakePolicyConfig,
        "PolicyClass": _FakePolicy,
        "make_pre_post_processors": None,
    }
    monkeypatch.setattr(trainer_mod, "_load_training_stack", lambda policy_type: mock_stack)

    ds_dir = tmp_path / "ds_lerobot"
    (ds_dir / "meta").mkdir(parents=True)
    (ds_dir / "meta" / "conversion_manifest.json").write_text(
        json.dumps(
            {
                "repo_id": "local/smoke_approach",
                "fps": 15,
                "image_size": 224,
                "include_proprio": True,
                "num_episodes": 5,
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "ckpt_out"
    base_cfg = load_train_config(TRAIN_CFG_DIR / "act_approach.yaml")
    cfg_6 = apply_config_overrides(base_cfg, steps=6, save_every_steps=3, batch_size=2)

    manifest_6 = train_policy(cfg_6, ds_dir, out_dir, spec_path=SPEC_PATH, device="cpu")
    assert manifest_6["completed_steps"] == 6
    assert manifest_6["resumed_from"] is None
    assert _FakePolicy.forward_calls == 6
    assert (out_dir / "checkpoints" / "step_0000003" / "trainer_state.pt").exists()
    assert (out_dir / "checkpoints" / "step_0000006" / "trainer_state.pt").exists()
    assert (out_dir / "checkpoints" / "latest" / "trainer_state.pt").exists()
    assert (out_dir / "pretrained_model" / "model.json").exists()
    assert (out_dir / "train_manifest.json").exists()
    for field in (
        "seed",
        "git_commit",
        "spec_hash",
        "config_hash",
        "wall_time_s",
        "peak_vram_mb",
        "num_episodes",
        "total_frames",
        "completed_steps",
    ):
        assert field in manifest_6

    # Resume from 'latest' extending steps 6 -> 10 (only 4 additional forward calls)
    cfg_10 = apply_config_overrides(cfg_6, steps=10)
    manifest_10 = train_policy(
        cfg_10, ds_dir, out_dir, spec_path=SPEC_PATH, device="cpu", resume_from="auto"
    )
    assert manifest_10["completed_steps"] == 10
    assert manifest_10["resumed_from"] is not None
    assert _FakePolicy.forward_calls == 10
    assert (out_dir / "checkpoints" / "step_0000010" / "trainer_state.pt").exists()

    # Incompatible config change on resume must fail loudly
    bad_cfg = apply_config_overrides(cfg_10, chunk_len=20)
    with pytest.raises(ValueError, match="config_hash"):
        train_policy(
            bad_cfg, ds_dir, out_dir, spec_path=SPEC_PATH, device="cpu", resume_from="auto"
        )
