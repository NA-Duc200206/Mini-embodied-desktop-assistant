"""Audio pipeline contracts and deterministic offline/sim adapters."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class AudioSegment:
    """Captured user audio segment ready for VAD + STT."""

    samples: np.ndarray
    sample_rate_hz: int = 16000
    language_hint: str = "vi"
    transcript_hint: str | None = None

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz}")
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"AudioSegment samples must be 1-D, got shape {arr.shape}")


@dataclass(frozen=True)
class TranscriptResult:
    """Speech-to-text output with language and timing metadata."""

    text: str
    language: str
    confidence: float
    latency_ms: float


@dataclass(frozen=True)
class SpeechAudio:
    """Synthesized assistant TTS waveform and timing metadata."""

    samples: np.ndarray
    sample_rate_hz: int
    text: str
    language: str
    latency_ms: float
    cancelled: bool = False


class VADEngine(Protocol):
    """Voice activity detector contract (e.g. Silero VAD)."""

    def is_speech(self, segment: AudioSegment) -> bool:
        """Return True if the audio segment contains active speech."""


class STTEngine(Protocol):
    """Speech-to-text engine contract (e.g. faster-whisper)."""

    def transcribe(self, segment: AudioSegment) -> TranscriptResult:
        """Transcribe `segment` into text."""


class TTSEngine(Protocol):
    """Text-to-speech engine contract (e.g. Piper or edge-tts) with barge-in."""

    def synthesize(self, text: str, language: str = "vi") -> SpeechAudio:
        """Convert assistant `text` into playable speech audio."""

    def cancel(self) -> None:
        """Interrupt active speech output (barge-in)."""


class EnergyVAD:
    """Simple RMS-energy voice activity detector for offline/sim pipelines."""

    def __init__(self, rms_threshold: float = 0.01) -> None:
        if rms_threshold < 0.0 or not math.isfinite(rms_threshold):
            raise ValueError(f"Invalid rms_threshold: {rms_threshold}")
        self._threshold = float(rms_threshold)

    def is_speech(self, segment: AudioSegment) -> bool:
        arr = np.asarray(segment.samples, dtype=np.float32)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return False
        rms = float(np.sqrt(np.mean(np.square(arr))))
        return rms >= self._threshold


class StubSTTEngine:
    """Deterministic STT adapter using `segment.transcript_hint` when ASR weights are absent."""

    def transcribe(self, segment: AudioSegment) -> TranscriptResult:
        t0 = time.perf_counter()
        text = (segment.transcript_hint or "").strip()
        confidence = 1.0 if text else 0.0
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TranscriptResult(
            text=text,
            language=segment.language_hint,
            confidence=confidence,
            latency_ms=latency_ms,
        )


class SyntheticTTSEngine:
    """Deterministic waveform TTS stand-in for testing audio output and barge-in."""

    def __init__(self, sample_rate_hz: int = 16000) -> None:
        self._sample_rate_hz = int(sample_rate_hz)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def synthesize(self, text: str, language: str = "vi") -> SpeechAudio:
        t0 = time.perf_counter()
        was_cancelled = self._cancelled
        self._cancelled = False
        cleaned = text.strip()
        duration_s = min(0.5, max(0.08, 0.02 * max(1, len(cleaned))))
        n_samples = int(round(duration_s * self._sample_rate_hz))
        t = np.arange(n_samples, dtype=np.float32) / float(self._sample_rate_hz)
        freq_hz = 440.0 if language == "vi" else 523.25
        samples = (0.15 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SpeechAudio(
            samples=samples,
            sample_rate_hz=self._sample_rate_hz,
            text=cleaned,
            language=language,
            latency_ms=latency_ms,
            cancelled=was_cancelled,
        )


class AudioPipeline:
    """Coordinates VAD, STT, and TTS with barge-in support."""

    def __init__(
        self,
        vad: VADEngine | None = None,
        stt: STTEngine | None = None,
        tts: TTSEngine | None = None,
    ) -> None:
        self.vad: VADEngine = vad or EnergyVAD()
        self.stt: STTEngine = stt or StubSTTEngine()
        self.tts: TTSEngine = tts or SyntheticTTSEngine()

    def listen_and_transcribe(
        self, segment: AudioSegment
    ) -> tuple[bool, TranscriptResult | None, float]:
        """Run VAD then STT; returns `(speech_detected, transcript, vad_latency_ms)`."""
        t0 = time.perf_counter()
        speech_detected = self.vad.is_speech(segment)
        vad_ms = (time.perf_counter() - t0) * 1000.0
        if not speech_detected:
            return False, None, vad_ms
        transcript = self.stt.transcribe(segment)
        if not transcript.text.strip():
            return False, None, vad_ms
        return True, transcript, vad_ms

    def speak(self, text: str, language: str = "vi") -> SpeechAudio:
        """Synthesize assistant speech response."""
        return self.tts.synthesize(text, language=language)

    def interrupt_speech(self) -> None:
        """Trigger barge-in to cancel active TTS output."""
        self.tts.cancel()
