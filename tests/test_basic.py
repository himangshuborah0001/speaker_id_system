"""
Tests that exercise pure-Python/numpy logic only, so they run without
installing torch/pyannote/speechbrain/faiss. Run with: pytest tests/
"""
import numpy as np
import pytest

from matching.matching import DecisionEngine, cosine_similarity, average_embeddings, UNKNOWN_LABEL
from vad.vad import EnergyVAD
from audio.preprocessing import normalize_audio, trim_silence


def test_cosine_similarity_identical_vectors():
    v = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_decision_engine_accepts_close_match():
    engine = DecisionEngine(similarity_threshold=0.65)
    enrolled_emb = np.array([1.0, 0.0, 0.0])
    query_emb = np.array([0.99, 0.05, 0.0])
    result = engine.identify(query_emb, {"speaker_1": enrolled_emb})
    assert result.is_unknown is False
    assert result.speaker_id == "speaker_1"


def test_decision_engine_rejects_far_match_as_unknown():
    engine = DecisionEngine(similarity_threshold=0.9)
    enrolled_emb = np.array([1.0, 0.0, 0.0])
    query_emb = np.array([0.0, 1.0, 0.0])  # orthogonal -> similarity 0
    result = engine.identify(query_emb, {"speaker_1": enrolled_emb})
    assert result.is_unknown is True
    assert result.speaker_id == UNKNOWN_LABEL


def test_decision_engine_empty_enrollment_is_unknown():
    engine = DecisionEngine()
    result = engine.identify(np.array([1.0, 0.0]), {})
    assert result.is_unknown is True


def test_overlap_lowers_confidence():
    engine = DecisionEngine(similarity_threshold=0.5, overlap_confidence_penalty=0.2)
    emb = np.array([1.0, 0.0])
    no_overlap = engine.identify(emb, {"s1": emb}, overlap_detected=False)
    with_overlap = engine.identify(emb, {"s1": emb}, overlap_detected=True)
    assert with_overlap.confidence < no_overlap.confidence


def test_average_embeddings_normalizes():
    embs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    centroid = average_embeddings(embs)
    assert np.linalg.norm(centroid) == pytest.approx(1.0)


def test_energy_vad_detects_tone_over_silence():
    sr = 16000
    silence = np.zeros(sr)  # 1s silence
    t = np.linspace(0, 1, sr)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)  # 1s tone at moderate volume
    audio = np.concatenate([silence, tone, silence]).astype(np.float32)

    vad = EnergyVAD(sr=sr, energy_threshold=0.05)
    segments = vad.get_speech_segments(audio)

    assert len(segments) >= 1
    assert segments[0].start >= 0.9  # roughly where the tone starts
    assert segments[0].end <= 2.1    # roughly where the tone ends


def test_normalize_audio_peak():
    audio = np.array([0.1, -0.4, 0.2], dtype=np.float32)
    normed = normalize_audio(audio, target_peak=0.95)
    assert np.max(np.abs(normed)) == pytest.approx(0.95, rel=1e-3)


def test_normalize_audio_handles_silence():
    audio = np.zeros(100, dtype=np.float32)
    normed = normalize_audio(audio)
    assert np.all(normed == 0)


def test_trim_silence_shrinks_padded_audio():
    sr = 16000
    silence = np.zeros(sr)
    t = np.linspace(0, 0.5, sr // 2)
    tone = 0.8 * np.sin(2 * np.pi * 440 * t)
    audio = np.concatenate([silence, tone, silence]).astype(np.float32)

    trimmed = trim_silence(audio)
    assert len(trimmed) < len(audio)
