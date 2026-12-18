"""
Voice Activity Detection (Phase 3).

Primary backend: Silero VAD (via torch.hub). Loads from models/silero-vad/
when present for fully offline use; otherwise downloads model weights from
the public GitHub repo (snakers4/silero-vad) on first run -- no HuggingFace
account, token, or license acceptance needed.
Fallback backend: a dependency-free energy-based VAD so the pipeline still
runs in offline/air-gapped environments or during early development.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SpeechSegment:
    start: float  # seconds
    end: float    # seconds


class EnergyVAD:
    """Simple RMS-energy-threshold VAD. No external downloads required."""

    def __init__(self, sr: int = 16000, frame_ms: int = 30, energy_threshold: float = 0.01,
                 min_speech_ms: int = 200, min_silence_ms: int = 200):
        self.sr = sr
        self.frame_len = int(sr * frame_ms / 1000)
        self.energy_threshold = energy_threshold
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.min_silence_frames = max(1, min_silence_ms // frame_ms)

    def _frame_energies(self, audio: np.ndarray) -> np.ndarray:
        n_frames = len(audio) // self.frame_len
        frames = audio[: n_frames * self.frame_len].reshape(n_frames, self.frame_len)
        return np.sqrt(np.mean(frames ** 2, axis=1))

    def get_speech_segments(self, audio: np.ndarray) -> list[SpeechSegment]:
        energies = self._frame_energies(audio)
        is_speech = energies > self.energy_threshold

        segments: list[SpeechSegment] = []
        start_frame = None
        silence_run = 0

        for i, speech in enumerate(is_speech):
            if speech:
                if start_frame is None:
                    start_frame = i
                silence_run = 0
            else:
                if start_frame is not None:
                    silence_run += 1
                    if silence_run >= self.min_silence_frames:
                        end_frame = i - silence_run + 1
                        if end_frame - start_frame >= self.min_speech_frames:
                            segments.append(self._frame_to_time(start_frame, end_frame))
                        start_frame = None
                        silence_run = 0

        if start_frame is not None:
            segments.append(self._frame_to_time(start_frame, len(is_speech)))

        return segments

    def _frame_to_time(self, start_frame: int, end_frame: int) -> SpeechSegment:
        return SpeechSegment(
            start=round(start_frame * self.frame_len / self.sr, 3),
            end=round(end_frame * self.frame_len / self.sr, 3),
        )


class SileroVAD:
    """Wrapper around Silero VAD. Loads locally from models/silero-vad/ when
    available, otherwise downloads from snakers4/silero-vad via torch.hub."""

    def __init__(self, sr: int = 16000, threshold: float = 0.5):
        import torch  # local import so this backend is optional

        self.sr = sr
        self.threshold = threshold
        local_dir = Path(__file__).resolve().parent.parent / "models" / "silero-vad"

        if (local_dir / "hubconf.py").is_file():
            print(f"Loading Silero VAD from local folder: {local_dir}")
            self.model, utils = torch.hub.load(
                repo_or_dir=str(local_dir),
                model="silero_vad",
                source="local",
                trust_repo=True,
            )
        else:
            self.model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True
            )
        self.get_speech_timestamps = utils[0]

    def get_speech_segments(self, audio: np.ndarray) -> list[SpeechSegment]:
        import torch

        wav = torch.from_numpy(audio)
        timestamps = self.get_speech_timestamps(
            wav, self.model, sampling_rate=self.sr, threshold=self.threshold
        )
        return [
            SpeechSegment(start=ts["start"] / self.sr, end=ts["end"] / self.sr)
            for ts in timestamps
        ]


def get_vad(backend: str = "energy", **kwargs):
    """Factory. backend='silero' loads from models/silero-vad/ if present."""
    if backend == "silero":
        try:
            vad = SileroVAD(**kwargs)
            print("VAD backend requested: silero | VAD object:", type(vad).__name__)
            return vad
        except Exception:
            import logging
            logging.getLogger("vad").exception(
                "SileroVAD failed to load; falling back to the low-accuracy "
                "EnergyVAD. This should not happen in production -- fix the "
                "underlying error above."
            )
            fallback = EnergyVAD(**{k: v for k, v in kwargs.items() if k in ("sr",)})
            print("VAD backend requested: silero | FELL BACK TO:", type(fallback).__name__)
            return fallback
    vad = EnergyVAD(**kwargs)
    print("VAD backend requested:", backend, "| VAD object:", type(vad).__name__)
    return vad