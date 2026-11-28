"""Structured JSONL episode logging and reproducibility checksums (Rules 5 & 8)."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FailureReason(StrEnum):
    TIMEOUT = "timeout"
    FELL_OFF = "fell_off"
    LOST_TARGET = "lost_target"
    COLLISION = "collision"
    OTHER = "other"


class EpisodeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    episode_id: str = Field(min_length=1)
    task: Literal["approach", "push_to", "look_at"]
    split: Literal["train", "test_seen", "test_unseen", "test_real"]
    seed: int
    git_commit: str = Field(min_length=4)
    config_hash: str = Field(min_length=4)
    start_pose: dict[str, float]
    object_id: str = Field(min_length=1)
    lighting: str = Field(min_length=1)
    success: bool
    duration_s: float = Field(ge=0.0)
    reflex_triggers: int = Field(ge=0)
    failure_reason: FailureReason | None = None
    extra_metrics: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_outcome_consistency(self) -> EpisodeRecord:
        if not self.success and self.failure_reason is None:
            raise ValueError("Failed episodes must specify a failure_reason")
        if self.success and self.failure_reason is not None:
            raise ValueError("Successful episodes must have failure_reason=None")
        return self


class EpisodeLogger:
    """Append-only JSON Lines logger for reproducible evaluation episodes."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def log(self, record: EpisodeRecord) -> None:
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
            fh.flush()

    def read_all(self) -> list[EpisodeRecord]:
        if not self._path.exists():
            return []
        records: list[EpisodeRecord] = []
        with self._path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(EpisodeRecord.model_validate_json(stripped))
        return records


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
