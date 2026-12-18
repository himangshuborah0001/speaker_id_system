"""
Audio preprocessing: loading, resampling, normalization, denoising, silence trim.

Deliberately librosa-free. librosa's internal lazy-loading (`lazy.load("resampy")`
in librosa/core/audio.py) calls `inspect.stack()`, which makes Python's `inspect`
module walk every entry in `sys.modules` -- including SpeechBrain's optional
`k2_fsa` integration stub. SpeechBrain's lazy-module wrapper doesn't degrade
gracefully under that probe and raises `ImportError: Please install k2`, even
though this project never uses k2. Since we only ever handle WAV files, we don't
need librosa: soundfile + scipy cover loading, resampling, and STFT/ISTFT.
"""
from __future__ import annotations

import io
import os
import subprocess
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft, istft, butter, filtfilt


SUPPORTED_UPLOAD_EXTENSIONS = (".wav", ".mp3")


def ensure_wav(input_path: str, output_path: str) -> None:
    """
    Converts any ffmpeg-supported audio file (MP3, etc.) to a clean WAV at
    output_path. Explicit ffmpeg conversion is used instead of relying on
    soundfile/libsndfile to decode MP3 directly -- MP3 read support in
    libsndfile is version-dependent, and the project's requirements.txt
    only pins soundfile>=0.12, without guaranteeing which bundled
    libsndfile version resolves at build time. ffmpeg is already a
    confirmed, pinned system dependency in the Dockerfile, so this is more
    reliable across environments.
    """
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", output_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"Could not convert audio file (ffmpeg error): {result.stderr[-500:]}")


TARGET_SAMPLE_RATE = 16000


def load_audio(file_path_or_bytes, target_sr: int = TARGET_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load a WAV file from path or bytes, downmix to mono, and resample to target_sr."""
    if isinstance(file_path_or_bytes, bytes):
        file_path_or_bytes = io.BytesIO(file_path_or_bytes)

    audio, sr = sf.read(file_path_or_bytes, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)  # downmix to mono

    if sr != target_sr:
        common = gcd(target_sr, sr)
        up, down = target_sr // common, sr // common
        audio = resample_poly(audio, up, down).astype(np.float32)

    return audio, target_sr


def apply_tactical_bandpass(
    audio: np.ndarray,
    sr: int,
    lowcut: float = 200.0,
    highcut: float = 3800.0,
    order: int = 4,
) -> np.ndarray:
    """
    Applies a zero-phase Butterworth bandpass filter.
    Eliminates out-of-band noise (sirens, high-end hiss) that the radio channel
    never transmitted, isolating the core speech frequencies.
    """
    if audio.size == 0:
        return audio

    nyquist = 0.5 * sr
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype="band")
    filtered_audio = filtfilt(b, a, audio).astype(np.float32)
    return filtered_audio


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """
    Robust percentile-based normalization.
    Ignores loud outliers (like radio clicks) so the actual speech isn't crushed to silence.
    """
    if audio.size == 0:
        return audio

    peak = np.percentile(np.abs(audio), 99.9)
    if peak == 0:
        peak = np.max(np.abs(audio))
    if peak == 0:
        return audio

    normalized = (audio / peak) * target_peak
    return np.clip(normalized, -target_peak, target_peak).astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    top_db: int = 30,
    frame_ms: int = 20,
    return_offset: bool = False,
):
    """Remove leading/trailing silence via an RMS-energy threshold.
    When return_offset=True, returns (trimmed_audio, start_offset_seconds).
    """
    if audio.size == 0:
        return (audio, 0.0) if return_offset else audio

    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return (audio, 0.0) if return_offset else audio

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    ref = rms.max() if rms.max() > 0 else 1.0
    db = 20 * np.log10(np.maximum(rms, 1e-10) / ref)
    is_loud = db > -top_db

    if not is_loud.any():
        empty = audio[:0]
        return (empty, 0.0) if return_offset else empty

    first = int(np.argmax(is_loud))
    last = n_frames - 1 - int(np.argmax(is_loud[::-1]))
    start = first * frame_len
    end = min((last + 1) * frame_len, len(audio))
    trimmed = audio[start:end]

    if return_offset:
        return trimmed, start / float(sr)
    return trimmed


def spectral_denoise(
    audio: np.ndarray,
    sr: int,
    noise_clip_seconds: float = 0.5,
    min_noise_gap_ratio: float = 0.5,
) -> np.ndarray:
    """Lightweight spectral-gating denoiser using the first `noise_clip_seconds`."""
    if audio.size == 0:
        return audio

    nperseg = 1024
    noverlap = nperseg - 256

    _, _, Zxx = stft(audio, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag, phase = np.abs(Zxx), np.angle(Zxx)

    noise_samples = min(int(noise_clip_seconds * sr), audio.shape[0])
    if noise_samples < nperseg:
        return audio

    _, _, noise_stft = stft(audio[:noise_samples], fs=sr, nperseg=nperseg, noverlap=noverlap)
    noise_profile = np.mean(np.abs(noise_stft), axis=1, keepdims=True)

    if mag.mean() == 0 or noise_profile.mean() / mag.mean() > min_noise_gap_ratio:
        return audio

    gated_mag = np.maximum(mag - noise_profile, 0.1 * mag)
    denoised_stft = gated_mag * np.exp(1j * phase)
    _, denoised = istft(denoised_stft, fs=sr, nperseg=nperseg, noverlap=noverlap)

    denoised = denoised[: audio.shape[0]]
    if denoised.shape[0] < audio.shape[0]:
        denoised = np.pad(denoised, (0, audio.shape[0] - denoised.shape[0]))
    return denoised.astype(np.float32)


def detect_audio_mode(audio: np.ndarray, sr: int) -> str:
    """
    Estimates whether audio is narrowband/radio-style based on where
    95% of its energy is concentrated.
    """
    from scipy.signal import welch

    if audio.size < sr:  # too short to reliably analyze
        return "standard"

    freqs, psd = welch(audio, sr, nperseg=min(4096, audio.size))
    total = np.sum(psd)
    if total <= 0:
        return "standard"

    cumulative = np.cumsum(psd) / total
    high_cutoff = freqs[np.searchsorted(cumulative, 0.95)]

    return "radio-noisy" if high_cutoff < 4000 else "standard"


def preprocess(
    file_path_or_bytes,
    mode: str = "auto",
    denoise: bool = True,
    return_info: bool = False,
):
    """
    Master preprocessing pipeline with Dual-Mode support.
    mode options: "standard", "radio-noisy", "auto"

    Converts non-WAV file paths (like .mp3) using ffmpeg before loading.
    When return_info=True, returns (audio, sr, resolved_mode, start_offset).
    """
    tmp_wav_path = None
    try:
        target_input = file_path_or_bytes
        if isinstance(file_path_or_bytes, (str, Path)):
            p = Path(file_path_or_bytes)
            if p.suffix.lower() != ".wav":
                fd, tmp_wav_path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                ensure_wav(str(p), tmp_wav_path)
                target_input = tmp_wav_path

        audio, sr = load_audio(target_input, target_sr=TARGET_SAMPLE_RATE)
    finally:
        if tmp_wav_path and os.path.exists(tmp_wav_path):
            os.remove(tmp_wav_path)

    mode = mode.lower()
    if mode == "auto":
        mode = detect_audio_mode(audio, sr)

    if mode == "radio-noisy":
        # 1. Tactical Bandpass isolates speech and kills sirens/hiss.
        audio = apply_tactical_bandpass(audio, sr)
        # 2. Do NOT apply spectral_denoise to radio audio (squelch clicks ruin the noise profile).
        # 3. Handle zero-phase filter overshoot and aggressive clipping.
        audio = normalize_audio(audio, target_peak=0.99)
    else:
        if denoise:
            audio = spectral_denoise(audio, sr)
        audio = normalize_audio(audio, target_peak=0.95)

    # Trim leading/trailing empty space while keeping the start offset
    audio, start_offset = trim_silence(audio, sr, return_offset=True)

    if return_info:
        return audio, sr, mode, start_offset
    return audio, sr


def save_audio(path: str, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> None:
    sf.write(path, audio, sr)