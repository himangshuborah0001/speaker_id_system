"""
Speaker diarization using Auto-Tuned Spectral Clustering with Graph Sparsification.
Fully offline, optimized for extreme noise via Normalized Laplacians and Adaptive Thresholding.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import SpectralClustering
from vad.vad import SpeechSegment

@dataclass
class DiarizedSegment:
    start: float
    end: float
    speaker_label: str
    overlap_detected: bool = False

class ClusteringDiarizer:
    """
    Advanced Offline Diarizer:
1. Extracts embeddings and applies Mean Subtraction.
2. Builds an Adaptive Sparsified Affinity Graph to sever radio noise connections.
3. Isolates pure static (zero-degree nodes) to prevent math crashes.
4. Computes the Normalized Symmetric Laplacian to locate the maximum eigengap.
    """
    def __init__(
        self,
        embedder,
        window_seconds: float = 0.8,
        step_seconds: float = 0.4,
        max_speakers: int = 8,
        sr: int = 16000,
        **kwargs
    ):
        self.embedder = embedder
        self.window_seconds = window_seconds
        self.step_seconds = step_seconds
        self.max_speakers = max_speakers
        self.sr = sr

    def diarize(self, audio: np.ndarray, speech_segments: list[SpeechSegment], audio_mode: str = "standard") -> list[DiarizedSegment]:
        windows: list[tuple[float, float, np.ndarray]] = []

        for seg in speech_segments:
            t = seg.start
            while t < seg.end:
                w_end = min(t + self.window_seconds, seg.end)
                clip = audio[int(t * self.sr):int(w_end * self.sr)]

                if clip.size >= int(self.sr * 0.4):
                    windows.append((t, w_end, self.embedder.embed(clip, self.sr).flatten()))

                if w_end >= seg.end:
                    break
                t += self.step_seconds

        if not windows:
            return []

        embeddings = np.stack([w[2] for w in windows])

        # 1. Channel Bias Removal
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        embeddings = embeddings - embeddings.mean(axis=0)
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

        # Note: Temporal Smoothing was intentionally removed here to prevent 
        # boundary smearing across rapid tactical micro-utterances.

        if len(windows) == 1:
            labels = [0]
        else:
            # 2. Dynamic Graph Sparsification based on Audio Mode
            affinity = np.inner(embeddings, embeddings)
            np.clip(affinity, 0.0, 1.0, out=affinity)
            np.fill_diagonal(affinity, 0.0)

            # Dynamically measure the noise floor and average voice similarity
            row_means = np.mean(affinity, axis=1, keepdims=True)
            row_stds = np.std(affinity, axis=1, keepdims=True)
            
            # Use the gentle threshold for both clean and noisy audio.
            # The older +1.5*std "radio-noisy" cutoff split real speakers into 8 groups.
            adaptive_threshold = row_means - (0.5 * row_stds)
            
            affinity[affinity < adaptive_threshold] = 0.0
            affinity = np.maximum(affinity, affinity.T)  # Force symmetry

            degrees = np.sum(affinity, axis=1)

            # Isolated windows (zero degree after sparsification) handling
            connected_mask = degrees > 1e-8
            n_connected = int(connected_mask.sum())

            # Initialize all labels to -1 (NOISE) by default to safely trap anomalies
            labels = np.full(len(windows), -1, dtype=int)

            if n_connected >= 2:
                sub_affinity = affinity[np.ix_(connected_mask, connected_mask)]
                sub_degrees = degrees[connected_mask]

                # 3. Normalized Symmetric Laplacian (L_sym = I - D^-1/2 * A * D^-1/2)
                d_inv_sqrt = np.diag(1.0 / np.sqrt(sub_degrees))
                l_sym = np.eye(n_connected) - np.dot(d_inv_sqrt, np.dot(sub_affinity, d_inv_sqrt))

                eigenvalues = np.sort(np.linalg.eigh(l_sym)[0])
                max_spk = min(self.max_speakers, n_connected - 1)

                if max_spk < 1:
                    optimal_clusters = 1
                else:
                    gaps = np.diff(eigenvalues[:max_spk + 1])
                    optimal_clusters = int(np.argmax(gaps)) + 1

                n_isolated = len(windows) - n_connected
                print(f"DEBUG: Normalized Eigengap detected {optimal_clusters} speaker(s) "
                      f"among {n_connected} connected windows "
                      f"({n_isolated} isolated/outlier window(s) excluded).", flush=True)

                if optimal_clusters == 1:
                    sub_labels = [0] * n_connected
                else:
                    sc = SpectralClustering(
                        n_clusters=optimal_clusters,
                        affinity="precomputed",
                        assign_labels="kmeans",
                        random_state=42
                    )
                    sub_labels = sc.fit_predict(sub_affinity)

                # Map the valid clusters back to the connected indices in the main array
                connected_indices = np.where(connected_mask)[0]
                for idx, lab in zip(connected_indices, sub_labels):
                    labels[idx] = int(lab)
            
            elif n_connected == 1:
                # Edge case fallback: Exactly 1 window survived sparsification
                connected_indices = np.where(connected_mask)[0]
                labels[connected_indices[0]] = 0
                print(f"DEBUG: Only 1 window connected. 1 speaker detected. ({len(windows)-1} isolated).", flush=True)

        # Build raw window segments. -1 is mapped to NOISE.
        raw_segments = [
            DiarizedSegment(
                start=w[0], 
                end=w[1], 
                speaker_label="NOISE" if label == -1 else f"Unknown_{label+1}"
            )
            for w, label in zip(windows, labels)
        ]

        merged: list[DiarizedSegment] = []
        for seg in raw_segments:
            if not merged:
                merged.append(seg)
                continue

            last = merged[-1]
            if seg.speaker_label == last.speaker_label and seg.start <= last.end + 0.3:
                merged[-1] = DiarizedSegment(
                    start=last.start,
                    end=max(last.end, seg.end),
                    speaker_label=last.speaker_label,
                    overlap_detected=False
                )
            else:
                merged.append(seg)

        # Pad segment boundaries by 0.2s without extending into neighboring turns
        PAD = 0.2
        total_duration = len(audio) / self.sr
        merged.sort(key=lambda s: s.start)
        orig = [(s.start, s.end) for s in merged]

        for i, seg in enumerate(merged):
            start, end = orig[i]
            new_start = max(0.0, start - PAD)
            new_end = min(total_duration, end + PAD)

            if i > 0:
                prev_end = orig[i - 1][1]
                if prev_end <= start:
                    mid = (prev_end + start) / 2.0
                    new_start = max(new_start, mid)
                else:
                    # Already overlapping from sliding windows: keep original start
                    new_start = start

            if i < len(merged) - 1:
                next_start = orig[i + 1][0]
                if next_start >= end:
                    mid = (end + next_start) / 2.0
                    new_end = min(new_end, mid)
                else:
                    # Already overlapping from sliding windows: keep original end
                    new_end = end

            seg.start, seg.end = new_start, new_end

        return merged

def get_diarizer(backend: str = "clustering", **kwargs):
    return ClusteringDiarizer(**kwargs)