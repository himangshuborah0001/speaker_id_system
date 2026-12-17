"""
Offline Speech-to-Text Transcription using faster-whisper.
Optimized for in-memory NumPy execution, dynamic language override,
and anti-hallucination controls.
"""
from __future__ import annotations
import logging
import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

class AudioTranscriber:
    """Faster-Whisper wrapper for transcribing audio segments."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        default_language: str | None = None,
    ):
        logger.info(
            f"Loading Whisper model '{model_size}' on {device} (compute_type={compute_type})..."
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
                temperature=0.0,
            )

            segments_list = list(segments)
            text = " ".join([seg.text for seg in segments_list]).strip() if segments_list else ""
            detected_lang = info.language if info else target_lang

            # Pass 2: Translate to English (if it isn't already English)
            translation = ""
            if text and detected_lang != "en":
                trans_segments, _ = self.model.transcribe(
                    audio_chunk,
                    task="translate",  # Whisper's translation mode
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500, threshold=0.4),
                    language=detected_lang,
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                translation = " ".join([seg.text for seg in trans_segments]).strip()

            mean_conf = float(np.mean([float(np.exp(s.avg_logprob)) for s in segments_list])) if segments_list else 0.0

            return {
                "text": text,
                "translation": translation,
                "confidence": mean_conf,
                "language": detected_lang,
                "segments": len(segments_list),
            }

        except Exception as e:
            logger.error(f"Transcription failed: {type(e).__name__}: {e}")
            return {"text": "[Transcription Error]", "translation": "", "confidence": 0.0, "language": None, "segments": 0, "error": str(e)}

    transcribe_segment = transcribe_clip

def get_transcriber(
    model_size: str = "small",
    device: str = "cpu",
    language: str | None = None,
) -> AudioTranscriber:
    return AudioTranscriber(model_size=model_size, device=device, default_language=language)