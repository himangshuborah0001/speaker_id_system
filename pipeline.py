"""
End-to-end orchestration: preprocessing -> VAD -> diarization -> embedding
-> matching -> persistence. Mirrors the "Overall Architecture" diagram in
the design doc (section 4), minus the Kafka ingestion layer, which is a
Phase 10 concern (see workers/worker.py for the scaling seam).
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from logging_config import logger
from config import Config
from audio.preprocessing import preprocess, ensure_wav
from vad.vad import get_vad
from diarization.diarization import get_diarizer
from embedding.embedding import get_embedder
from matching.matching import DecisionEngine
from database.db import get_session, init_db
from database.models import Call, Result
from database.vector_store import get_vector_store
from transcription import get_transcriber


class _ShortSegmentMatch:
    is_unknown = True
    confidence = 0.0
    overlap_detected = False


class EnrollmentQualityError(ValueError):
    """Raised when one or more enrollment recordings fail the quality gate.
    Carries the FULL quality_reports list (not just the failing sample) so
    the caller can show the complete report, not just an error string."""

    def __init__(self, message: str, quality_reports: list[dict]):
        super().__init__(message)
        self.quality_reports = quality_reports


class SpeakerIdPipeline:
    def __init__(
        self,
        vad_backend=Config.VAD_BACKEND,
        diarizer_backend=Config.DIARIZER_BACKEND,
        embedder_backend=Config.EMBEDDER_BACKEND,
        vector_store_backend=Config.VECTOR_STORE_BACKEND,
        similarity_threshold=Config.SIMILARITY_THRESHOLD,
        model_version=Config.MODEL_VERSION,
    ):
        init_db()
        self.embedder = get_embedder(embedder_backend)
        print("Embedder object:", type(self.embedder))
        self.vad = get_vad(vad_backend)
        self.diarizer = get_diarizer(
            diarizer_backend,
            embedder=self.embedder,
            n_speakers=2,
            window_seconds=1.5,
            step_seconds=0.5,
        )
        self.decision_engine = DecisionEngine(similarity_threshold=similarity_threshold)
        self.vector_store = get_vector_store(
            vector_store_backend,
            dim=self.embedder.dim
        )
        self.transcriber = get_transcriber("small")
        self.model_version = model_version

    def identify_chunk(self, audio_bytes: bytes) -> dict:
        """
        Fast path for live/streaming identification (Live Monitoring tab).
        Deliberately skips full diarization -- pyannote's pipeline has too
        much per-call overhead to run on every ~1-2 second chunk and assumes
        a complete utterance anyway. Instead: VAD confirms there's actual
        speech in this chunk, then goes straight to embedding + matching,
        treating the whole chunk as one speaker (reasonable for short
        windows in a live single-channel feed).

        Works directly on in-memory bytes (no temp file) to minimize
        per-chunk latency -- soundfile.read() accepts a file-like object
        just as well as a path.
        """
        import io
        from audio.preprocessing import load_audio, spectral_denoise, normalize_audio, trim_silence

        audio, sr = load_audio(io.BytesIO(audio_bytes))
        audio = spectral_denoise(audio, sr)
        audio = normalize_audio(audio)

        speech_segments = self.vad.get_speech_segments(audio)
        if not speech_segments:
            return {"speaker_id": None, "confidence": 0.0, "status": "silence"}

        trimmed = trim_silence(audio, sr)
        if trimmed.size < sr * 0.3:
            return {"speaker_id": None, "confidence": 0.0, "status": "too_short"}

        #sf.write("debug_live.wav", trimmed, sr)

        query_emb = self.embedder.embed(trimmed, sr)
        enrolled = self.vector_store.get_all()
        match = self.decision_engine.identify(query_emb, enrolled, overlap_detected=False)
        #print("===================")
        #print("Speaker:", match.speaker_id)
        #print("Confidence:", match.confidence)
        #print("Unknown:", match.is_unknown)
        #sprint("===================")

        return {
            "speaker_id": None if match.is_unknown else match.speaker_id,
            "confidence": match.confidence,
            "status": "unknown" if match.is_unknown else "identified",
        }

    def process_file(
        self,
        audio_path: str,
        filename: str | None = None,
        audio_mode: str = "auto",
        transcription_language: str | None = None,
    ) -> str:
        """Runs the full pipeline on one audio file and persists results.
        Returns the call_id for lookup via GET /results/{call_id}."""
        start_time = time.time()
        logger.info(f"Processing started : {filename}")
        filename = filename or audio_path

        with get_session() as session:
            call = Call(id=str(uuid.uuid4()), filename=filename, status="processing")
            session.add(call)
            session.flush()
            call_id = call.id

        tmp_wav_path = None
        working_audio_path = audio_path

        try:
            # Convert non-WAV files (such as MP3) if process_file is called directly
            if Path(audio_path).suffix.lower() != ".wav":
                fd, tmp_wav_path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                ensure_wav(audio_path, tmp_wav_path)
                working_audio_path = tmp_wav_path

            # Persist the audio permanently, keyed by call_id, so it can be
            # played back later (e.g. from search results) instead of only
            # working while the file is still in the current browser session's
            # memory.
            processed_folder = Path("audio") / "processed"
            processed_folder.mkdir(parents=True, exist_ok=True)
            saved_audio_path = str(processed_folder / f"{call_id}.wav")
            try:
                shutil.copy(working_audio_path, saved_audio_path)
                with get_session() as session:
                    call_row = session.get(Call, call_id)
                    call_row.audio_path = saved_audio_path
            except OSError:
                # Playback is a nice-to-have, not core functionality -- if
                # saving the audio copy fails for some reason (disk full,
                # permissions), log it but don't fail the whole processing
                # request over it.
                logger.exception(f"Could not save processed audio copy for call {call_id}")

            audio, sr, resolved_mode, start_offset = preprocess(
                working_audio_path, mode=audio_mode, return_info=True
            )
            logger.info(
                f"Preprocess: requested_mode={audio_mode}, "
                f"resolved_mode={resolved_mode}, start_offset={start_offset:.3f}s"
            )
            total_duration = (len(audio) / sr) + start_offset

            speech_segments = self.vad.get_speech_segments(audio)
            logger.info(f"Speech Segments : {len(speech_segments)}")
            diarized_segments = self.diarizer.diarize(
                audio, speech_segments, audio_mode=resolved_mode
            )
            logger.info(f"Diarized Segments : {len(diarized_segments)}")

            enrolled = self.vector_store.get_all()
            results = []
            for seg in diarized_segments:

                seg_duration = seg.end - seg.start

                logger.info(
                    f"Segment: {seg.start:.2f}s -> {seg.end:.2f}s "
                    f"(Duration = {seg_duration:.2f}s)"
                )

                clip = audio[int(seg.start * sr):int(seg.end * sr)]

                if clip.size == 0:
                    continue
                # ----------------------------------------------------
                if seg_duration < 0.8:
                    logger.info(f"Short segment ({seg_duration:.2f}s): saved with diarizer label, no identification")
                    results.append((seg, _ShortSegmentMatch()))
                    continue
                # ----------------------------------------------------

                query_emb = self.embedder.embed(clip, sr)

                #print("\n========== QUERY ==========")
                #print("Embedding shape:", query_emb.shape)
                #print("Embedding dtype:", query_emb.dtype)
                #print("Embedding norm:", np.linalg.norm(query_emb))
                #print("===========================\n")

                match = self.decision_engine.identify(
                    query_emb,
                    enrolled,
                    seg.overlap_detected
                )

                results.append((seg, match))
            with get_session() as session:
                for seg, match in results:
                    final_label = seg.speaker_label if getattr(match, "is_unknown", True) else match.speaker_id

                    transcript_text = ""
                    translation_text = ""
                    transcript_conf = 0.0

                    if final_label != "NOISE":
                        clip = audio[int(seg.start * sr):int(seg.end * sr)]
                        trans_res = self.transcriber.transcribe_clip(clip, language=transcription_language)
                        transcript_text = trans_res["text"]
                        translation_text = trans_res.get("translation", "")
                        transcript_conf = trans_res["confidence"]

                    session.add(Result(
                        call_id=call_id,
                        speaker_label=final_label,
                        confidence=match.confidence,
                        start_time=seg.start + start_offset,
                        end_time=seg.end + start_offset,
                        overlap_detected=match.overlap_detected,
                        model_version=self.model_version,
                        transcript=transcript_text,
                        translation=translation_text,
                    ))
                call_row = session.get(Call, call_id)
                call_row.status = "completed"
                call_row.duration = total_duration
                call_row.processing_time = time.time() - start_time
                logger.info(f"Completed : {call_id} Time = {call_row.processing_time:.3f} sec")

        except Exception:
            logger.exception(f"Pipeline failed for call_id={call_id}")
            with get_session() as session:
                call_row = session.get(Call, call_id)
                call_row.status = "failed"
            raise
        finally:
            if tmp_wav_path and os.path.exists(tmp_wav_path):
                os.remove(tmp_wav_path)

        return call_id

    def enroll_speaker(self, name: str, audio_paths: list[str],
                       quality_check: bool = True) -> str:
        """Builds a speaker profile from one or more high-quality recordings
        (design doc: 'Enrollment Quality Gate' + 'Enrollment Calibration')."""
        from audio.preprocessing import load_audio, spectral_denoise, normalize_audio, trim_silence
        from matching.enrollment_quality import check_quality
        from matching.matching import average_embeddings
        from database.models import Speaker
        from sqlalchemy import func

        embeddings = []
        quality_reports = []
        denoised_audios = []  # (audio, sr) per path -- only trimmed/embedded if ALL pass
        any_failed = False

        with get_session() as session:
            existing = (
                session.query(Speaker)
                .filter(func.lower(Speaker.name) == name.lower())
                .first()
            )

            if existing:
                raise ValueError(
                    f"A speaker named '{name}' already exists. "
                    f"Use 'Add Samples' instead of creating a new speaker."
                )

        for path in audio_paths:
            # Quality is checked on denoised/normalized-but-NOT-trimmed audio,
            # since trim_silence() removes the very pauses needed to estimate
            # a noise floor. Trimming happens afterward, just before embedding
            # -- and only if every sample passes, so we don't waste work.
            audio, sr = load_audio(path)
            audio = spectral_denoise(audio, sr)
            audio = normalize_audio(audio)
            denoised_audios.append((audio, sr))

            if quality_check:
                report = check_quality(audio, sr)

                quality_reports.append({
                    "file": path,
                    "passed": report.passed,
                    "speech_seconds": round(report.speech_seconds, 2),
                    "snr_db": (
                        round(report.estimated_snr_db, 2)
                        if report.estimated_snr_db is not None
                        else None
                    ),
                    "clipping_ratio": round(report.clipping_ratio * 100, 3),
                    "reasons": report.reasons,
                })
                if not report.passed:
                    any_failed = True
                    logger.warning(f"Enrollment recording '{path}' failed quality gate: {report.reasons}")

        if any_failed:
            failing_files = [r["file"] for r in quality_reports if not r["passed"]]
            raise EnrollmentQualityError(
                f"{len(failing_files)} of {len(audio_paths)} recording(s) failed the quality gate.",
                quality_reports=quality_reports,
            )

        for audio, sr in denoised_audios:
            audio = trim_silence(audio, sr)
            #sf.write("debug_process.wav", audio, sr)
            embeddings.append(self.embedder.embed(audio, sr))

        profile_embedding = average_embeddings(embeddings)

        # ---------------------------------------------------------
        # Duplicate voice detection
        # ---------------------------------------------------------
        existing_id, similarity = self.vector_store.search(profile_embedding)

        DUPLICATE_THRESHOLD = 0.92

        if existing_id is not None and similarity >= DUPLICATE_THRESHOLD:
            with get_session() as session:
                existing_speaker = session.get(Speaker, existing_id)

                existing_name = (
                    existing_speaker.name
                    if existing_speaker is not None
                    else existing_id
                )

            raise ValueError(
                f"DUPLICATE_SPEAKER::{existing_id}::{existing_name}::{similarity:.3f}"
            )

        print("\n========== ENROLLMENT ==========")
        print("Embedding shape:", profile_embedding.shape)
        print("Embedding dtype:", profile_embedding.dtype)
        print("Embedding norm:", np.linalg.norm(profile_embedding))
        print("===============================\n")
        speaker_id = str(uuid.uuid4())
        self.vector_store.add(speaker_id, profile_embedding)

        with get_session() as session:
            session.add(Speaker(id=speaker_id, name=name, embedding_id=speaker_id, sample_count=len(audio_paths)))

        logger.info(
            f"Enrolled speaker '{name}' ({speaker_id}) from {len(audio_paths)} recording(s)"
        )

        return {
            "speaker_id": speaker_id,
            "quality_reports": quality_reports,
        }

    def add_speaker_samples(self, speaker_id: str, audio_paths: list[str],
                            quality_check: bool = True) -> dict:
        """
        Strengthens an EXISTING speaker's profile with additional recordings,
        instead of creating a new speaker. Combines the new recordings with
        the existing stored embedding via a count-weighted average (see
        matching.weighted_average_embeddings), then updates both the vector
        store and the DB's sample_count.
        """
        from audio.preprocessing import load_audio, spectral_denoise, normalize_audio, trim_silence
        from matching.enrollment_quality import check_quality
        from matching.matching import weighted_average_embeddings
        from database.models import Speaker

        with get_session() as session:
            speaker = session.get(Speaker, speaker_id)
            if speaker is None:
                raise ValueError(f"Speaker '{speaker_id}' not found")
            existing_count = speaker.sample_count or 1

        existing = self.vector_store.get_all()
        if speaker_id not in existing:
            raise ValueError(
                f"Speaker '{speaker_id}' exists in the database but has no "
                f"stored embedding in the vector store -- data is out of "
                f"sync, re-enroll this speaker from scratch instead."
            )
        existing_embedding = existing[speaker_id]

        new_embeddings = []
        for path in audio_paths:
            audio, sr = load_audio(path)
            audio = spectral_denoise(audio, sr)
            audio = normalize_audio(audio)

            if quality_check:
                report = check_quality(audio, sr)
                if not report.passed:
                    logger.warning(f"Additional sample '{path}' failed quality gate: {report.reasons}")
                    raise ValueError(f"Additional sample '{path}' failed quality gate: {report.reasons}")

            audio = trim_silence(audio, sr)
            new_embeddings.append(self.embedder.embed(audio, sr))

        updated_embedding, new_total_count = weighted_average_embeddings(
            existing_embedding, existing_count, new_embeddings
        )

        self.vector_store.update(speaker_id, updated_embedding)

        with get_session() as session:
            speaker = session.get(Speaker, speaker_id)
            speaker.sample_count = new_total_count

        logger.info(
            f"Added {len(audio_paths)} sample(s) to speaker '{speaker_id}' "
            f"(sample_count {existing_count} -> {new_total_count})"
        )
        return {
            "speaker_id": speaker_id,
            "samples_added": len(audio_paths),
            "total_samples": new_total_count,
        }