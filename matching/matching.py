"""
Decision engine (design doc section 3, "Operational Safeguards").

Implements open-set recognition: a candidate is only matched to an enrolled
speaker if similarity clears a configurable threshold. Otherwise it is
labeled UNKNOWN_NEW_SPEAKER rather than forced to the nearest neighbor.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNKNOWN_LABEL = "UNKNOWN_NEW_SPEAKER"


@dataclass
class MatchResult:
    speaker_id: str
    confidence: float
    is_unknown: bool
    overlap_detected: bool = False


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class DecisionEngine:
    def __init__(self, similarity_threshold: float = 0.65,
                 overlap_confidence_penalty: float = 0.15):
        """
        similarity_threshold: minimum cosine similarity to accept a match
            against an enrolled speaker. Tune this per deployment using a
            labeled validation set (see Testing Strategy, section 10).
        overlap_confidence_penalty: subtracted from confidence when the
            segment was flagged as overlapping speech.
        """
        self.similarity_threshold = similarity_threshold
        self.overlap_confidence_penalty = overlap_confidence_penalty

    def identify(self, query_embedding: np.ndarray,
                 enrolled: dict[str, np.ndarray],
                 overlap_detected: bool = False) -> MatchResult:
        """
        enrolled: mapping of speaker_id -> embedding (or centroid embedding
        if the speaker was enrolled from multiple recordings; see
        matching.enrollment.average_embeddings).
        """
        if not enrolled:
            return MatchResult(UNKNOWN_LABEL, 0.0, True, overlap_detected)

        best_id, best_score = None, -1.0
        DEBUG = False
        if DEBUG:
         print("\n========== MATCHING ==========")

        for speaker_id, emb in enrolled.items():
        
            score = cosine_similarity(query_embedding, emb)
            if DEBUG:
             print(f"{speaker_id} -> {score:.4f}")
        
            if score > best_score:
                best_id = speaker_id
                best_score = score
        if DEBUG:
         print("-----------------------------")
         print("Best:", best_id)
         print("Best Score:", best_score)
         print("Threshold:", self.similarity_threshold)
         print("=============================\n")

        confidence = best_score
        if DEBUG:
         print("Final confidence:", confidence)
        if overlap_detected:
            confidence = max(0.0, confidence - self.overlap_confidence_penalty)

        if best_score < self.similarity_threshold:
            return MatchResult(UNKNOWN_LABEL, confidence, True, overlap_detected)

        return MatchResult(best_id, confidence, False, overlap_detected)


def average_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
    """Combine multiple enrollment recordings into a single robust profile
    (design doc: 'Enrollment Calibration')."""
    stacked = np.stack(embeddings)
    centroid = stacked.mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm > 0 else centroid


def weighted_average_embeddings(existing_embedding: np.ndarray, existing_count: int,
                                 new_embeddings: list[np.ndarray]) -> np.ndarray:
    """
    Combines an existing speaker profile (already an average of
    existing_count prior recordings) with one or more brand-new recordings,
    weighting the existing profile by how many recordings already went into
    it -- otherwise a profile built from 5 recordings would get diluted by
    50% from a single new sample instead of the correct ~17%.
    """
    total_count = existing_count + len(new_embeddings)
    weighted_sum = existing_embedding * existing_count
    for emb in new_embeddings:
        weighted_sum = weighted_sum + emb
    centroid = weighted_sum / total_count
    norm = np.linalg.norm(centroid)
    return (centroid / norm if norm > 0 else centroid), total_count
