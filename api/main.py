"""
FastAPI backend (Phase 8). Endpoints per design doc section 6:
POST /enroll, POST /process, GET /results/{call_id}, GET /health
Additional management endpoints: GET /speakers, DELETE /speakers/{speaker_id}, GET /history
"""
from __future__ import annotations

import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import Config
from pipeline import SpeakerIdPipeline, EnrollmentQualityError
from audio.preprocessing import ensure_wav
from database.db import get_session
from database.models import Call, Result, Speaker
from matching.matching import UNKNOWN_LABEL

app = FastAPI(title=Config.API_TITLE)

pipeline = SpeakerIdPipeline(
    vad_backend=Config.VAD_BACKEND,
    diarizer_backend=Config.DIARIZER_BACKEND,
    embedder_backend=Config.EMBEDDER_BACKEND,
    vector_store_backend=Config.VECTOR_STORE_BACKEND,
)

# ---------------------------------------------------------
# Schemas
# ---------------------------------------------------------

class ResultOut(BaseModel):
    speaker_label: str
    confidence: float
    start_time: float
    end_time: float
    overlap_detected: bool
    model_version: str
    transcript: str = ""
    translation: str = ""


MIN_SPEAKER_SECONDS = 5.0
MIN_SPEAKER_SHARE = 0.03


class SpeakerTimelineOut(BaseModel):
    speaker_label: str
    is_known: bool
    included_in_count: bool = True
    segment_count: int
    total_speaking_time: float
    segments: list[ResultOut]


class SummaryOut(BaseModel):
    total_speakers_detected: int
    known_speaker_count: int
    has_unknown_speech: bool
    per_speaker: list[SpeakerTimelineOut]
    raw_speakers_detected: int = 0
    raw_known_speaker_count: int = 0
    unknown_speaker_count: int = 0
    raw_unknown_speaker_count: int = 0
    excluded_speaker_count: int = 0
    min_speaker_seconds: float = MIN_SPEAKER_SECONDS
    min_speaker_share: float = MIN_SPEAKER_SHARE
    filter_rule: str = ""


class CallResultsOut(BaseModel):
    call_id: str
    filename: str
    status: str
    duration: float
    processing_time: float
    results: list[ResultOut]
    summary: SummaryOut


class SpeakerOut(BaseModel):
    id: str
    name: str

class LabelRequest(BaseModel):
    old_label: str
    new_label: str

# ---------------------------------------------------------
# Core System Endpoints
# ---------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process_audio(
    file: UploadFile = File(...),
    audio_mode: str = Form("auto"),
    transcription_language: str = Form("auto") # <-- NEW FIELD
):
    filename_lower = file.filename.lower()
    if not filename_lower.endswith((".wav", ".mp3")):
        raise HTTPException(status_code=400, detail="Only WAV or MP3 files are supported")

    suffix = ".mp3" if filename_lower.endswith(".mp3") else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        raw_path = tmp.name

    tmp_path = raw_path
    # Convert "auto" back to Python's None so Whisper knows to auto-detect
    lang_param = None if transcription_language == "auto" else transcription_language

    try:
        if suffix == ".mp3":
            wav_path = raw_path[:-4] + ".wav"
            ensure_wav(raw_path, wav_path)
            tmp_path = wav_path

        # Pass the parameters down into the pipeline
        call_id = pipeline.process_file(
            tmp_path,
            filename=file.filename,
            audio_mode=audio_mode,
            transcription_language=lang_param
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        Path(raw_path).unlink(missing_ok=True)
        if tmp_path != raw_path:
            Path(tmp_path).unlink(missing_ok=True)

    return {"call_id": call_id}

@app.post("/identify-chunk")
async def identify_chunk(file: UploadFile = File(...)):
    """
    Fast path for the Live Monitoring tab: identifies a short (~1-2s) audio
    chunk WITHOUT running full diarization or persisting a Call/Result row
    -- this is called repeatedly (every couple seconds) while live
    monitoring is active, so it needs to be lightweight. See
    pipeline.identify_chunk for what it skips and why.
    """
    audio_bytes = await file.read()

    try:
        result = pipeline.identify_chunk(audio_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not process audio chunk: {e}")

    speaker_name = None
    if result["speaker_id"] is not None:
        with get_session() as session:
            speaker = session.get(Speaker, result["speaker_id"])
            speaker_name = speaker.name if speaker is not None else result["speaker_id"]

    return {
        "status": result["status"],
        "speaker_id": result["speaker_id"],
        "speaker_name": speaker_name,
        "confidence": result["confidence"],
    }


@app.post("/enroll")
async def enroll_speaker(
    name: str = Form(...),
    files: list[UploadFile] = File(...)
):
    """
    Enrollment audio is kept permanently for the audit trail (design doc
    section 7), but is written to a TEMP location first and only copied into
    permanent storage -- keyed by the generated speaker_id, not the
    user-supplied name -- after enroll_speaker() succeeds. This avoids:
      - folder collisions when two different people share a display name
      - path traversal from unsanitized name/filename input
      - orphaned audio files left behind when enrollment fails quality checks
    """
    tmp_paths = []       # raw uploaded files (original format), always cleaned up
    wav_paths = []       # converted WAV paths actually passed to the pipeline
    try:
        for f in files:
            filename_lower = f.filename.lower()
            if not filename_lower.endswith((".wav", ".mp3")):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {f.filename} (only WAV or MP3)")

            suffix = ".mp3" if filename_lower.endswith(".mp3") else ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                shutil.copyfileobj(f.file, tmp)
                tmp_paths.append(tmp.name)

            if suffix == ".mp3":
                wav_path = tmp.name[:-4] + ".wav"
                ensure_wav(tmp.name, wav_path)
                wav_paths.append(wav_path)
            else:
                wav_paths.append(tmp.name)

        enrollment = pipeline.enroll_speaker(name, wav_paths)

        speaker_id = enrollment["speaker_id"]
        quality_reports = enrollment["quality_reports"]

        # Enrollment succeeded: persist permanent copies keyed by speaker_id.
        # Filenames are fully re-generated (not taken from client input) so
        # there's no path-traversal surface here at all. Always saved as
        # WAV, regardless of original upload format, for consistency.
        speaker_folder = Path("audio") / "enrolled" / speaker_id
        speaker_folder.mkdir(parents=True, exist_ok=True)
        for i, wav_path in enumerate(wav_paths):
            shutil.copy(wav_path, speaker_folder / f"sample_{i}.wav")

    except EnrollmentQualityError as e:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "quality_gate_failed",
                "message": str(e),
                "quality_reports": e.quality_reports,
            },
        )
    except ValueError as e:
        msg = str(e)
    
        if msg.startswith("DUPLICATE_SPEAKER::"):
            _, speaker_id, speaker_name, similarity = msg.split("::")
        
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "duplicate_speaker",
                    "speaker_id": speaker_id,
                    "speaker": speaker_name,
                    "similarity": float(similarity),
                },
            )
    
        raise HTTPException(status_code=422, detail=msg)
    finally:
        # Temp files (both raw uploads and any converted WAVs) are always
        # cleaned up, success or failure -- permanent copies (if any) were
        # made separately above before this runs.
        for p in tmp_paths + wav_paths:
            Path(p).unlink(missing_ok=True)

    return {
        "speaker_id": speaker_id,
        "name": name,
        "quality_reports": quality_reports,
    }


@app.post("/speakers/{speaker_id}/add-samples")
async def add_speaker_samples(
    speaker_id: str,
    files: list[UploadFile] = File(...)
):
    """
    Strengthens an existing speaker's profile with additional recordings
    (see pipeline.add_speaker_samples for the weighted-averaging logic).
    Same temp-file-first pattern as /enroll: audio is only persisted
    permanently after the quality gate + embedding succeed.
    """
    tmp_paths = []
    wav_paths = []
    try:
        for f in files:
            filename_lower = f.filename.lower()
            if not filename_lower.endswith((".wav", ".mp3")):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {f.filename} (only WAV or MP3)")

            suffix = ".mp3" if filename_lower.endswith(".mp3") else ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                shutil.copyfileobj(f.file, tmp)
                tmp_paths.append(tmp.name)

            if suffix == ".mp3":
                wav_path = tmp.name[:-4] + ".wav"
                ensure_wav(tmp.name, wav_path)
                wav_paths.append(wav_path)
            else:
                wav_paths.append(tmp.name)

        result = pipeline.add_speaker_samples(speaker_id, wav_paths)

        speaker_folder = Path("audio") / "enrolled" / speaker_id
        speaker_folder.mkdir(parents=True, exist_ok=True)
        existing_sample_files = list(speaker_folder.glob("sample_*.wav"))
        next_index = len(existing_sample_files)
        for i, wav_path in enumerate(wav_paths):
            shutil.copy(wav_path, speaker_folder / f"sample_{next_index + i}.wav")

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        for p in tmp_paths + wav_paths:
            Path(p).unlink(missing_ok=True)

    return result


@app.get("/results/{call_id}", response_model=CallResultsOut)
def get_results(call_id: str):
    with get_session() as session:
        call = session.get(Call, call_id)

        if call is None:
            raise HTTPException(status_code=404, detail="call_id not found")

        results = session.query(Result).filter(Result.call_id == call_id).all()

        output = []

        for r in results:
            speaker = (
                session.query(Speaker)
                .filter(Speaker.id == r.speaker_label)
                .first()
            )

            speaker_name = (
                speaker.name
                if speaker is not None
                else r.speaker_label
            )

            output.append(
                ResultOut(
                    speaker_label=speaker_name,
                    confidence=r.confidence,
                    start_time=r.start_time,
                    end_time=r.end_time,
                    overlap_detected=r.overlap_detected,
                    model_version=r.model_version,
                    transcript=r.transcript or "",
                    translation=getattr(r, "translation", "") or "",
                )
            )

        # --------------------------------------------------
        # Speaker count + per-speaker timestamp summary.
        # Purely reshapes data that's already computed and stored --
        # no new ML logic, so this is low-risk by design.
        # --------------------------------------------------
        grouped: dict[str, list[ResultOut]] = defaultdict(list)
        for res in output:
            grouped[res.speaker_label].append(res)

        min_speaker_seconds = 5.0
        min_speaker_share = 0.03

        total_speech_time = sum(
            max(0.0, s.end_time - s.start_time)
            for s in output
            if s.speaker_label.upper() != "NOISE"
        )

        per_speaker = []
        for label, segs in grouped.items():
            segs_sorted = sorted(segs, key=lambda s: s.start_time)
            talk_time = round(sum(max(0.0, s.end_time - s.start_time) for s in segs_sorted), 2)
            share = (talk_time / total_speech_time) if total_speech_time > 0 else 0.0

            is_noise = label.upper() == "NOISE"
            is_unknown = (label == UNKNOWN_LABEL) or ("unknown" in label.lower())
            is_known = (not is_unknown) and (not is_noise)
            included_in_count = (not is_noise) and (
                (talk_time >= MIN_SPEAKER_SECONDS) or (share >= MIN_SPEAKER_SHARE)
            )

            per_speaker.append(SpeakerTimelineOut(
                speaker_label=label,
                is_known=is_known,
                included_in_count=included_in_count,
                segment_count=len(segs_sorted),
                total_speaking_time=talk_time,
                segments=segs_sorted,
            ))

        # Known speakers first, then included unknowns, then excluded short labels.
        per_speaker.sort(key=lambda p: (not p.included_in_count, not p.is_known, p.speaker_label))

        non_noise = [p for p in per_speaker if p.speaker_label.upper() != "NOISE"]
        included = [p for p in non_noise if p.included_in_count]
        excluded_count = len(non_noise) - len(included)

        summary = SummaryOut(
            total_speakers_detected=len(included),
            raw_speakers_detected=len(non_noise),
            known_speaker_count=sum(1 for p in included if p.is_known),
            raw_known_speaker_count=sum(1 for p in non_noise if p.is_known),
            unknown_speaker_count=sum(1 for p in included if not p.is_known),
            raw_unknown_speaker_count=sum(1 for p in non_noise if not p.is_known),
            excluded_speaker_count=excluded_count,
            min_speaker_seconds=MIN_SPEAKER_SECONDS,
            min_speaker_share=MIN_SPEAKER_SHARE,
            filter_rule=f"minimum {MIN_SPEAKER_SECONDS:.0f}s or {MIN_SPEAKER_SHARE * 100:.0f}% of total speech",
            has_unknown_speech=any(not p.is_known for p in non_noise),
            per_speaker=per_speaker,
        )

        return CallResultsOut(
            call_id=call.id,
            filename=call.filename,
            status=call.status,
            duration=call.duration,
            processing_time=call.processing_time,
            results=output,
            summary=summary,
        )


@app.get("/audio/{call_id}")
def get_call_audio(call_id: str):
    """
    Returns the saved audio for a processed call, for playback -- e.g. from
    search results or the history tab, not just the file the user is
    currently uploading in this browser session.
    """
    with get_session() as session:
        call = session.get(Call, call_id)
        if call is None:
            raise HTTPException(status_code=404, detail="call_id not found")
        if not call.audio_path:
            raise HTTPException(
                status_code=404,
                detail="No saved audio for this call (it may predate audio persistence, "
                       "or saving it failed at the time -- check backend logs).",
            )

    audio_file = Path(call.audio_path)
    if not audio_file.exists():
        raise HTTPException(status_code=404, detail="Audio file is recorded but missing on disk")

    return FileResponse(audio_file, media_type="audio/wav", filename=call.filename)


@app.post("/results/{call_id}/label")
def label_unknown_speaker(call_id: str, req: LabelRequest):
    """Action 1: Updates an Unknown_X label to a specific name for THIS CALL ONLY."""
    from database.db import get_session
    from database.models import Result
    
    with get_session() as session:
        results = session.query(Result).filter(
            Result.call_id == call_id,
            Result.speaker_label == req.old_label
        ).all()

        if not results:
            raise HTTPException(status_code=404, detail="No segments found for that label.")

        for r in results:
            r.speaker_label = req.new_label

        session.commit()
        return {"status": "success", "updated_segments": len(results)}


from fastapi import File, Form, UploadFile, HTTPException

@app.post("/results/{call_id}/enroll-unknown")
def enroll_unknown_from_call(
    call_id: str, 
    old_label: str = Form(...), 
    new_label: str = Form(...),
    file: UploadFile = File(...)
):
    """Action 2: Extracts clean audio from the uploaded call, averages embeddings, and permanently enrolls to FAISS."""
    import uuid
    from database.db import get_session
    from database.models import Call, Result, Speaker
    from audio.preprocessing import load_audio
    from matching.matching import average_embeddings

    with get_session() as session:
        call = session.get(Call, call_id)
        if not call:
            raise HTTPException(status_code=404, detail="Call record not found.")

        segments = session.query(Result).filter(
            Result.call_id == call_id,
            Result.speaker_label == old_label
        ).all()

        if not segments:
            raise HTTPException(status_code=404, detail="No segments found.")

        # FIX: Load raw audio directly from the file uploaded by the frontend!
        audio, sr = load_audio(file.file)
        embeddings = []
        
        # Filter for high-quality, long-enough segments
        for seg in segments:
            duration = seg.end_time - seg.start_time
            if duration >= 0.8:
                clip = audio[int(seg.start_time * sr):int(seg.end_time * sr)]
                if clip.size > 0:
                    embeddings.append(pipeline.embedder.embed(clip, sr))

        if not embeddings:
            raise HTTPException(status_code=400, detail="Not enough clean speech (>0.8s) to build a voiceprint.")

        # Create the permanent profile
        profile_embedding = average_embeddings(embeddings)
        speaker_id = str(uuid.uuid4())
        pipeline.vector_store.add(speaker_id, profile_embedding)

        # Save to DB
        new_speaker = Speaker(
            id=speaker_id,
            name=new_label,
            embedding_id=speaker_id,
            sample_count=len(embeddings)
        )
        session.add(new_speaker)

        # Relabel the current call's transcript
        for seg in segments:
            seg.speaker_label = new_label

        session.commit()
        return {"status": "enrolled", "speaker_id": speaker_id, "samples_used": len(embeddings)}

# ---------------------------------------------------------
# Management & History Endpoints (For Dashboard)
# ---------------------------------------------------------

@app.get("/speakers", response_model=list[SpeakerOut])
def list_speakers():
    """Lists all enrolled speakers from relational database."""
    with get_session() as session:
        speakers = session.query(Speaker).all()
        return [SpeakerOut(id=s.id, name=s.name) for s in speakers]


@app.delete("/speakers/{speaker_id}")
def delete_speaker(speaker_id: str):
    """Deletes speaker from DB, vector store, and their enrolled audio files."""
    with get_session() as session:
        speaker = session.get(Speaker, speaker_id)
        if not speaker:
            raise HTTPException(status_code=404, detail="Speaker not found")

        # Do the filesystem + vector store removal BEFORE the DB commit below.
        # These are more likely to hit a permissions/IO error than the DB
        # delete; if something fails here, the DB row is untouched and the
        # caller can safely retry, rather than ending up with a deleted DB
        # row but orphaned embeddings/audio.
        speaker_folder = Path("audio") / "enrolled" / speaker_id
        if speaker_folder.exists():
            shutil.rmtree(speaker_folder, ignore_errors=True)

        pipeline.vector_store.remove(speaker_id)

        session.delete(speaker)
        # get_session()'s context manager commits on clean exit.

        return {"status": "success", "message": f"Speaker {speaker_id} deleted"}


@app.get("/history")
def get_call_history():
    """Returns call history for dashboard logs."""
    with get_session() as session:
        calls = session.query(Call).all()
        return [
            {
                "call_id": c.id,
                "filename": c.filename,
                "status": c.status,
                "duration": c.duration,
                "processing_time": c.processing_time
            }
            for c in calls
        ]

@app.get("/search")
def global_search(q: str):
    """Searches the database for matching Speaker names OR File names."""
    from database.db import get_session
    from database.models import Call, Result, Speaker
    
    with get_session() as session:
        # 1. Search for Speakers (by name, case-insensitive)
        speakers = session.query(Speaker).filter(Speaker.name.ilike(f"%{q}%")).all()
        speaker_results = []
        for spk in speakers:
            # Find all calls this person was detected in
            call_ids = [r[0] for r in session.query(Result.call_id).filter(Result.speaker_label == spk.id).distinct().all()]
            calls = session.query(Call).filter(Call.id.in_(call_ids)).all()
            
            # FIX: Deduplicate intercepts - only keep the most recent run per filename
            unique_calls = {c.filename: c for c in calls}.values()
            
            speaker_results.append({
                "id": spk.id,
                "name": spk.name,
                "sample_count": spk.sample_count,
                "calls": [{"id": c.id, "filename": c.filename} for c in unique_calls]
            })
            
        # 2. Search for Audio Files (by filename, case-insensitive)
        calls = session.query(Call).filter(Call.filename.ilike(f"%{q}%")).all()
        
        # FIX: Deduplicate files - only keep the most recent run per filename
        unique_file_calls = {c.filename: c for c in calls}.values()
        
        file_results = []
        for c in unique_file_calls:
            # Find all unique speakers that were detected in this specific file
            labels = [r[0] for r in session.query(Result.speaker_label).filter(Result.call_id == c.id).distinct().all()]
            resolved_names = []
            for lbl in labels:
                if "unknown" in lbl.lower():
                    resolved_names.append(lbl)
                else:
                    s = session.get(Speaker, lbl)
                    resolved_names.append(s.name if s else lbl)
            
            file_results.append({
                "id": c.id,
                "filename": c.filename,
                "speakers": resolved_names
            })
            
        return {"speakers": speaker_results, "files": file_results}

@app.post("/search/voice")
async def search_by_voice(file: UploadFile = File(...)):
    """Reverse voice search: extracts embedding, finds speaker, returns historical intercepts."""
    from database.db import get_session
    from database.models import Call, Result, Speaker

    filename_lower = file.filename.lower()
    if not filename_lower.endswith((".wav", ".mp3")):
        raise HTTPException(status_code=400, detail="Only WAV or MP3 files are supported")

    suffix = ".mp3" if filename_lower.endswith(".mp3") else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        raw_path = tmp.name

    wav_path = raw_path
    try:
        if suffix == ".mp3":
            wav_path = raw_path[:-4] + ".wav"
            ensure_wav(raw_path, wav_path)

        with open(wav_path, "rb") as f:
            audio_bytes = f.read()

        try:
            # Extract voiceprint and search FAISS vector database
            match = pipeline.identify_chunk(audio_bytes)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Audio processing failed: {e}")
    finally:
        Path(raw_path).unlink(missing_ok=True)
        if wav_path != raw_path:
            Path(wav_path).unlink(missing_ok=True)

    spk_id = match.get("speaker_id")
    
    if not spk_id:
        return {"status": "not_found", "message": "No matching enrolled target found for this voice."}
        
    with get_session() as session:
        spk = session.get(Speaker, spk_id)
        if not spk:
            return {"status": "not_found", "message": "Speaker matched but database record missing."}
            
        # Retrieve all historical calls featuring this speaker
        call_ids = [r[0] for r in session.query(Result.call_id).filter(Result.speaker_label == spk.id).distinct().all()]
        calls = session.query(Call).filter(Call.id.in_(call_ids)).all()
        
        return {
            "status": "success",
            "confidence": match["confidence"],
            "speaker": {
                "id": spk.id,
                "name": spk.name,
                "sample_count": spk.sample_count,
                "calls": [{"id": c.id, "filename": c.filename} for c in calls]
            }
        }