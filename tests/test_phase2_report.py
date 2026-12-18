"""Tests for Phase 2 evaluation summary and DoD report artifacts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_phase2_reports_exist_and_have_required_dod_sections() -> None:
    summary_md = (ROOT / "experiments" / "phase2_eval_summary.md").read_text(encoding="utf-8")
    for token in (
        "approach_expert",
        "push_to_expert",
        "visual_servoing",
        "look_at_pid",
        "test_seen",
        "test_unseen",
        "FailureReason",
    ):
        assert token in summary_md

    report_md = (ROOT / "experiments" / "phase2_report.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Việc đã làm",
        "## 2. Kết quả đo",
        "## 3. Vấn đề gặp phải",
        "## 4. Quyết định đã đưa ra",
        "## 5. Rủi ro mới",
        "## 6. Xác nhận DoD",
    ):
        assert heading in report_md
    assert "demos/day" in report_md or "demo/ngày" in report_md
