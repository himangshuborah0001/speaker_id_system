"""
Enrollment Quality Gate (design doc section 3).

Runs configurable checks on a candidate enrollment recording before it is
allowed to contribute to a speaker profile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vad.vad import EnergyVAD


@dataclass
class QualityConfig:
    min_speech_seconds: float = 3.0
    max_clipping_ratio: float = 0.01       # fraction of samples near full scale
    min_snr_db: float = 10.0


@dataclass
class QualityReport:
    passed: bool
    speech_seconds: float
    clipping_ratio: float
    estimated_snr_db: float | None  # None when there's no silence to use as a noise reference
    reasons: list[str] = field(default_factory=list)


def _estimate_snr_db(audio: np.ndarray, speech_mask: np.ndarray,
                      min_noise_samples: int = 800) -> float | None:
    """min_noise_samples (default 800 = 50ms @ 16kHz): a noise-floor estimate
    from a sliver of audio shorter than this isn't reliable -- e.g. a few
    leftover samples at a VAD frame boundary in an otherwise gap-free clip
    aren't real silence, just rounding, and would otherwise read as a false
    near-zero SNR."""
    non_speech_count = int(np.sum(~speech_mask))
    if not speech_mask.any() or non_speech_count < min_noise_samples:
        return None
    signal_power = np.mean(audio[speech_mask] ** 2)
    noise_power = np.mean(audio[~speech_mask] ** 2) + 1e-10
    return float(10 * np.log10(signal_power / noise_power)) if signal_power > 0 else None


def check_quality(audio: np.ndarray, sr: int, config: QualityConfig | None = None) -> QualityReport:
    config = config or QualityConfig()
    reasons: list[str] = []

    vad = EnergyVAD(sr=sr)
    segments = vad.get_speech_segments(audio)
    speech_seconds = sum(s.end - s.start for s in segments)

    speech_mask = np.zeros(len(audio), dtype=bool)
    for seg in segments:
        speech_mask[int(seg.start * sr):int(seg.end * sr)] = True

    clipping_ratio = float(np.mean(np.abs(audio) > 0.99)) if audio.size else 1.0
    snr_db = _estimate_snr_db(audio, speech_mask)

    if speech_seconds < config.min_speech_seconds:
        reasons.append(f"insufficient speech duration ({speech_seconds:.1f}s < {config.min_speech_seconds}s)")
    if clipping_ratio > config.max_clipping_ratio:
        reasons.append(f"excessive clipping ({clipping_ratio:.3%})")
    if snr_db is not None and snr_db < config.min_snr_db:
        reasons.append(f"low estimated SNR ({snr_db:.1f}dB < {config.min_snr_db}dB)")

    return QualityReport(
        passed=len(reasons) == 0,
        speech_seconds=speech_seconds,
        clipping_ratio=clipping_ratio,
        estimated_snr_db=snr_db,
        reasons=reasons,
    )
