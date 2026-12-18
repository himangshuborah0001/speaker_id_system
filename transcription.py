"""
Offline Speech-to-Text Transcription using faster-whisper.
Optimized for in-memory NumPy execution, dynamic language override,
and anti-hallucination controls.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


def _collapse_repetitions(text: str) -> str:
    """Collapse runaway 1-4 word loops repeated 4 or more times in a row."""
    if not text:
        return text
    cleaned = re.sub(
        r"\b((?:\w+[\s,.-]+){0,3}\w+)(?:[\s,.-]+\1){3,}\b",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s{2,}", " ", cleaned).strip()


class AudioTranscriber:
    """Faster-Whisper wrapper for transcribing audio segments."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        default_language: str | None = None,
    ):
        local_dir = Path("models") / f"whisper-{model_size}"
        if local_dir.is_dir() and (local_dir / "model.bin").is_file():
            logger.info(
                f"Loading local Whisper model from '{local_dir}' on {device} "
                f"(compute_type={compute_type}, offline)..."
            )
            self.model = WhisperModel(
                str(local_dir),
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        else:
            logger.info(
                f"Local folder '{local_dir}' not found; loading Whisper model "
                f"'{model_size}' on {device} (compute_type={compute_type})..."
            )
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
            )
        self.model_size = model_size
        self.device = device
        self.default_language = default_language
        logger.info("Whisper model loaded successfully.")

    def transcribe_clip(
        self,
        audio_chunk: np.ndarray,
        sr: int = 16000,
        language: str | None = None,
    ) -> dict:
        """
        Transcribes a 16kHz float32 NumPy array directly in memory.
        Accepts dynamic language override per call.
        """
        min_duration_samples = int(sr * 0.5)
        if audio_chunk.size < min_duration_samples:
            return {"text": "", "translation": "", "confidence": 0.0, "language": None, "segments": 0}

        if audio_chunk.dtype != np.float32:
            audio_chunk = audio_chunk.astype(np.float32)
        max_val = np.max(np.abs(audio_chunk)) if audio_chunk.size else 0.0
        if max_val > 1.0:
            audio_chunk = audio_chunk / max_val

        target_lang = language if language is not None else self.default_language

        try:
            # Pass 1: Transcribe in the original spoken language
            segments, info = self.model.transcribe(
                audio_chunk,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500, threshold=0.4),
                language=target_lang,
                condition_on_previous_text=False,
                temperature=(0.0, 0.2, 0.4),
                compression_ratio_threshold=2.2,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )

            segments_list = list(segments)
            raw_text = " ".join([seg.text for seg in segments_list]).strip() if segments_list else ""
            text = _collapse_repetitions(raw_text)
            detected_lang = info.language if info else target_lang

            # Pass 2: Translate to English (if it isn't already English)
            translation = ""
            if text and detected_lang != "en":
                trans_segments, _ = self.model.transcribe(
                    audio_chunk,
                    task="translate",
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500, threshold=0.4),
                    language=detected_lang,
                    condition_on_previous_text=False,
                    temperature=(0.0, 0.2, 0.4),
                    compression_ratio_threshold=2.2,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                )
                raw_trans = " ".join([seg.text for seg in trans_segments]).strip()
                translation = _collapse_repetitions(raw_trans)

            mean_conf = (
                float(np.mean([float(np.exp(s.avg_logprob)) for s in segments_list]))
                if segments_list
                else 0.0
            )

            return {
                "text": text,
                "translation": translation,
                "confidence": mean_conf,
                "language": detected_lang,
                "segments": len(segments_list),
            }

        except Exception as e:
            logger.error(f"Transcription failed: {type(e).__name__}: {e}")
            return {
                "text": "[Transcription Error]",
                "translation": "",
                "confidence": 0.0,
                "language": None,
                "segments": 0,
                "error": str(e),
            }

    transcribe_segment = transcribe_clip


def get_transcriber(
    model_size: str = "small",
    device: str = "cpu",
    language: str | None = None,
) -> AudioTranscriber:
    return AudioTranscriber(model_size=model_size, device=device, default_language=language)