"""
Speaker embedding extraction (Phase 5).

Primary backend: ECAPA-TDNN via SpeechBrain (state-of-the-art speaker
embeddings, requires model download on first use).
Fallback backend: a simple spectral-band-energy embedding. It is NOT suitable
for production identification accuracy, but lets the rest of the pipeline
(matching, thresholds, database wiring) be developed and tested offline.

Deliberately librosa-free -- see audio/preprocessing.py for why: librosa's
lazy-loading internals can trigger a spurious "Please install k2" ImportError
when SpeechBrain is also imported in the same process, even though this
project never uses k2.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft


class SpectralStatsEmbedder:
    """Offline, dependency-light embedder for development/testing only.

    Computes mean/std log-energy across coarse frequency bands via scipy's
    STFT -- a rough, non-learned stand-in for MFCC/mel features. Good enough
    to exercise the pipeline end-to-end offline; not a substitute for a real
    speaker-embedding model.
    """

    def __init__(self, n_bands: int = 40):
        self.n_bands = n_bands
        self.dim = n_bands * 2  # mean + std

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        if audio.size < sr * 0.1:
            return np.zeros(self.dim, dtype=np.float32)

        _, _, Zxx = stft(audio, fs=sr, nperseg=1024, noverlap=768)
        mag = np.abs(Zxx)

        edges = np.linspace(0, mag.shape[0], self.n_bands + 1).astype(int)
        band_energy = np.stack([
            mag[edges[i]:edges[i + 1]].mean(axis=0) if edges[i + 1] > edges[i]
            else np.zeros(mag.shape[1])
            for i in range(self.n_bands)
        ])
        log_energy = np.log(band_energy + 1e-8)

        vec = np.concatenate([log_energy.mean(axis=1), log_energy.std(axis=1)])
        norm = np.linalg.norm(vec)
        return (vec / norm if norm > 0 else vec).astype(np.float32)


# Backwards-compatible alias: earlier versions of this project used an
# MFCC-based embedder under this name.
MFCCEmbedder = SpectralStatsEmbedder


class ECAPAEmbedder:
    """Production embedder using SpeechBrain's pretrained ECAPA-TDNN model."""

    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb",
                 savedir: str = "models/ecapa"):
        from speechbrain.inference.speaker import EncoderClassifier  # optional heavy dep
        import torch

        self.torch = torch

        # local_strategy=COPY_SKIP_CACHE avoids a Windows-specific failure:
        # symlinks need admin/developer-mode on Windows, and a partially
        # created or since-invalidated symlink causes
        # OSError [WinError 1920] on every subsequent load. Falls back
        # gracefully on older SpeechBrain versions that don't expose
        # local_strategy.
        try:
            from speechbrain.utils.fetching import LocalStrategy
            self.classifier = EncoderClassifier.from_hparams(
                source=source, savedir=savedir, local_strategy=LocalStrategy.COPY_SKIP_CACHE
            )
        except (ImportError, TypeError):
            self.classifier = EncoderClassifier.from_hparams(source=source, savedir=savedir)

        self.dim = 192  # ECAPA-TDNN voxceleb embedding size

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        wav = self.torch.from_numpy(audio).unsqueeze(0)
        with self.torch.no_grad():
            emb = self.classifier.encode_batch(wav).squeeze().cpu().numpy()
        norm = np.linalg.norm(emb)
        return (emb / norm if norm > 0 else emb).astype(np.float32)


def get_embedder(backend: str = "mfcc", **kwargs):
    """Factory. backend='ecapa' requires speechbrain + torch + model download."""
    if backend == "ecapa":
        try:
            return ECAPAEmbedder(**kwargs)
        except Exception:
            import logging
            logging.getLogger("embedding").exception(
                "ECAPAEmbedder failed to load; falling back to the low-accuracy "
                "SpectralStatsEmbedder dev placeholder (80-dim instead of 192-dim). "
                "This should not happen in production -- fix the underlying error above."
            )
            return SpectralStatsEmbedder()
    return SpectralStatsEmbedder(**{k: v for k, v in kwargs.items() if k == "n_bands"})
