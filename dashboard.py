import io
import json
import os
import queue
import threading
import uuid
import wave
from datetime import datetime

import av
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
import logging


def get_sliced_audio(audio_bytes, start_s, end_s):
    """Universal audio slicer supporting MP3, Float-WAV, and PCM audio."""
    if not audio_bytes:
        return None

    # 1. Fast path for standard 16-bit PCM WAV
    try:
        with wave.open(io.BytesIO(audio_bytes), 'rb') as w_in:
            if w_in.getcomptype() == 'NONE' and w_in.getsampwidth() in (1, 2, 4):
                n_channels = w_in.getnchannels()
                sampwidth = w_in.getsampwidth()
                framerate = w_in.getframerate()
                n_frames = w_in.getnframes()

                start_frame = max(0, int(start_s * framerate))
                end_frame = min(n_frames, int(end_s * framerate))

                if start_frame < end_frame:
                    w_in.setpos(start_frame)
                    raw_frames = w_in.readframes(end_frame - start_frame)
                    out_io = io.BytesIO()
                    with wave.open(out_io, 'wb') as w_out:
                        w_out.setnchannels(n_channels)
                        w_out.setsampwidth(sampwidth)
                        w_out.setframerate(framerate)
                        w_out.writeframes(raw_frames)
                    return out_io.getvalue()
    except Exception:
        pass

    # 2. Universal fallback using PyAV (handles MP3, AAC, 32-bit Float, etc.)
    try:
        container = av.open(io.BytesIO(audio_bytes))
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)

        frames = []
        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            for rf in resampled_frames:
                frames.append(rf.to_ndarray().flatten())

        if not frames:
            return None

        audio_data = np.concatenate(frames)
        start_sample = max(0, int(start_s * 16000))
        end_sample = min(len(audio_data), int(end_s * 16000))

        if start_sample >= end_sample:
            return None

        sliced = audio_data[start_sample:end_sample].astype(np.int16)

        out_io = io.BytesIO()
        with wave.open(out_io, 'wb') as w_out:
            w_out.setnchannels(1)
            w_out.setsampwidth(2)
            w_out.setframerate(16000)
            w_out.writeframes(sliced.tobytes())

        return out_io.getvalue()
    except Exception:
        return None


# Suppress streamlit-webrtc frame drop logger warnings
logging.getLogger("streamlit_webrtc").setLevel(logging.ERROR)

# Environment-driven API URL with fallback for Docker Compose
API_URL = os.getenv("API_URL", "http://backend:8000")

st.set_page_config(
    page_title="Speaker Identification System",
    page_icon="🎤",
    layout="wide"
)

st.title("🎤 Speaker Identification & Diarization System")

# ---------------------------------------------------------
# Sidebar: System Status only
# ---------------------------------------------------------
st.sidebar.title("System Status")

backend_online = False
try:
    health_check = requests.get(f"{API_URL}/health", timeout=2)
    if health_check.status_code == 200:
        backend_online = True
        st.sidebar.success("🟢 Backend Online")
    else:
        st.sidebar.error("🔴 Backend Error")
except requests.exceptions.RequestException:
    st.sidebar.error("🔴 Backend Offline")

st.sidebar.markdown("---")
st.sidebar.write("**Pipeline Info**")
st.sidebar.info(
    f"Target URL: `{API_URL}`\n\n"
    "VAD: Silero VAD\n\n"
    "Model: ECAPA-TDNN\n\n"
    "Vector Store: FAISS\n\n"
    "Transcription: Faster-Whisper\n\n"
    "API: FastAPI"
)

if not backend_online:
    st.error(f"❌ Cannot connect to FastAPI backend at `{API_URL}`. Please verify the backend container is running.")
    st.stop()


# ---------------------------------------------------------
# Helper: Map enrolled speaker UUID -> readable name
# ---------------------------------------------------------
def fetch_speaker_name_map() -> dict:
    """Fetch {speaker_id: speaker_name} from /speakers for clearer display."""
    try:
        res = requests.get(f"{API_URL}/speakers", timeout=2)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list):
                return {
                    str(s["id"]): str(s["name"])
                    for s in data
                    if s.get("id") and s.get("name")
                }
    except Exception:
        pass
    return {}


def format_speaker_display(raw_label: str, speaker_name_map: dict) -> str:
    """Show 'Name (short_id…)' for enrolled UUIDs; leave other labels unchanged."""
    name = speaker_name_map.get(raw_label)
    if name:
        return f"{name} ({raw_label[:8]}…)"
    return raw_label


# ---------------------------------------------------------
# Helper: Confidence badge (color-coded)
# ---------------------------------------------------------
def render_confidence_badge(conf_pct: float):
    if conf_pct >= 90:
        st.success(f"{conf_pct:.1f}%")
    elif conf_pct >= 70:
        st.warning(f"{conf_pct:.1f}%")
    else:
        st.error(f"{conf_pct:.1f}%")


# ---------------------------------------------------------
# Helper: Waveform plot (WAV fast path + PyAV fallback for MP3/Float-WAV)
# ---------------------------------------------------------
def plot_waveform(file_bytes: bytes):
    audio_data = None
    time_axis = None

    try:
        with wave.open(io.BytesIO(file_bytes), 'rb') as wav_file:
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            if sample_width not in (2, 4):
                raise ValueError("Unsupported PCM width; use PyAV fallback")
            frames = wav_file.readframes(n_frames)

        dtype = np.int16 if sample_width == 2 else np.int32
        audio_data = np.frombuffer(frames, dtype=dtype)

        if n_channels > 1:
            audio_data = audio_data[::n_channels]  # downmix to mono visually

        time_axis = np.linspace(0, len(audio_data) / framerate, num=len(audio_data))
    except Exception:
        try:
            container = av.open(io.BytesIO(file_bytes))
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)

            chunks = []
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().flatten())

            if not chunks:
                return None

            audio_data = np.concatenate(chunks)
            time_axis = np.linspace(0, len(audio_data) / 16000, num=len(audio_data))
        except Exception:
            return None

    if audio_data is None or len(audio_data) == 0:
        return None

    step = max(100, len(audio_data) // 10000)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_axis[::step],
        y=audio_data[::step],
        mode='lines',
        name='Audio Waveform',
        line=dict(color='#888888', width=1),
        hoverinfo='skip'
    ))
    fig.update_layout(
        title="🔊 Audio Signal Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False
    )
    return fig


# ---------------------------------------------------------
# Helper: Plotly diarization timeline (Gantt-style)
# ---------------------------------------------------------
def plot_timeline(segments: list, speaker_name_map: dict | None = None):
    if not segments:
        return None
    name_map = speaker_name_map or {}
    df_segments = pd.DataFrame(segments)
    df_segments["Display_Label"] = df_segments["speaker_label"].apply(
        lambda lbl: format_speaker_display(str(lbl), name_map)
    )
    df_segments["Start_Sec"] = df_segments["start_time"]
    df_segments["End_Sec"] = df_segments["end_time"]
    df_segments["Duration_Sec"] = df_segments["end_time"] - df_segments["start_time"]
    df_segments["Confidence (%)"] = (df_segments["confidence"] * 100).round(1)

    fig = px.bar(
        df_segments,
        x="Duration_Sec",
        y="Display_Label",
        base="Start_Sec",
        color="Display_Label",
        orientation="h",
        hover_data={
            "Start_Sec": ":.2f",
            "End_Sec": ":.2f",
            "Confidence (%)": ":.1f",
            "speaker_label": True,
        },
        labels={
            "Display_Label": "Speaker Identity",
            "speaker_label": "Raw Label",
            "Duration_Sec": "Segment Duration (s)",
            "Start_Sec": "Start Time (s)"
        },
        title="Interactive Speaker Segments Timeline"
    )
    fig.update_xaxes(title="Time (seconds)")
    fig.update_yaxes(title="Speaker Identity")
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
    return fig


# Custom memory slicer cuts audio physically before sending to the browser
def render_segment_audio(file_bytes: bytes, start: float, end: float):
    sliced_audio = get_sliced_audio(file_bytes, start, end)
    if sliced_audio:
        st.audio(sliced_audio, format="audio/wav")
    else:
        st.warning("Audio slice unavailable.")


# ---------------------------------------------------------
# Top Tabs Navigation
# ---------------------------------------------------------
tab_process, tab_live, tab_search, tab_manage, tab_logs = st.tabs([
    "🎙 Process Audio",
    "🔴 Live Identification",
    "🔍 Intelligence Search",
    "👥 Speaker Management",
    "📋 Logs & Exports"
])

# =========================================================
# TAB 1: Process Audio, Timeline, Confidence & Playback
# =========================================================
with tab_process:
    st.header("Analyze Audio File")

    st.info(
        "**Known limitations:** Voice separation was tested on synthetic clips with "
        "measured error—real military radio speaker counts have not yet been validated. "
        "Short transcripts on noisy audio can be unreliable, and overlapping speech "
        "(two people talking at the same time) is not separated."
    )

    process_input_mode = st.radio(
        "Audio source",
        ["Upload a file", "Record via microphone"],
        key="process_input_mode",
        horizontal=True,
    )

    col_mode, col_lang = st.columns(2)
    with col_mode:
        selected_mode = st.selectbox(
            "Acoustic Processing Profile",
            options=["Auto", "Standard", "Radio-Noisy"],
            index=0,
            help=(
                "Auto picks Standard or Radio-Noisy using a 4000 Hz energy cutoff. "
                "Standard uses spectral denoising; Radio-Noisy applies a 200-3800 Hz "
                "bandpass filter for narrowband radio audio (no spectral denoising)."
            )
        )
    with col_lang:
        language_options = {
            "Auto-Detect": "auto",
            "English": "en",
            "Russian": "ru",
            "Vietnamese": "vi",
            "Arabic": "ar",
            "Mandarin": "zh",
            "Spanish": "es",
            "French": "fr"
        }
        selected_lang_name = st.selectbox(
            "Transcription Language Override",
            options=list(language_options.keys()),
            index=0,
            help="Force the AI to use a specific language, or let it auto-detect."
        )
        selected_lang_code = language_options[selected_lang_name]

    process_file = None
    process_mic = None

    if process_input_mode == "Upload a file":
        process_file = st.file_uploader(
            "Upload a WAV or MP3 file for speaker identification and diarization",
            type=["wav", "mp3"],
            key="process_audio"
        )
        if process_file is not None:
            preview_format = "audio/mp3" if process_file.name.lower().endswith(".mp3") else "audio/wav"
            st.audio(process_file, format=preview_format)
    else:
        process_mic = st.audio_input("Record audio to identify", key="process_mic_input")
        if process_mic is not None:
            st.audio(process_mic, format="audio/wav")

    active_input = process_file if process_input_mode == "Upload a file" else process_mic

    if st.button("🚀 Process Audio", type="primary"):
        if active_input is None:
            st.warning("Please upload or record a WAV or MP3 clip first.")
        else:
            file_bytes = active_input.getvalue()
            if process_input_mode == "Upload a file":
                source_name = active_input.name
            else:
                source_name = f"live_{uuid.uuid4().hex}.wav"
            upload_mime = "audio/mpeg" if source_name.lower().endswith(".mp3") else "audio/wav"
            with st.spinner("Processing audio with ECAPA-TDNN & Diarizer..."):
                try:
                    response = requests.post(
                        f"{API_URL}/process",
                        data={
                            "audio_mode": selected_mode.lower(),
                            "transcription_language": selected_lang_code
                        },
                        files={"file": (source_name, file_bytes, upload_mime)},
                        timeout=1800,
                    )
                    if response.status_code == 200:
                        try:
                            call_id = response.json().get("call_id")
                            st.session_state["active_call_id"] = call_id
                            st.session_state["active_file_bytes"] = file_bytes
                            st.session_state["process_call_lookup"] = call_id
                        except json.JSONDecodeError:
                            st.error("Received an invalid JSON response from the backend processing endpoint.")
                    else:
                        st.error(f"Processing failed (Status {response.status_code}): {response.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Network error during audio processing: {e}")

    st.divider()

    # Apply pending lookup from search before the widget is instantiated
    if "pending_call_lookup" in st.session_state:
        st.session_state["process_call_lookup"] = st.session_state.pop("pending_call_lookup")

    target_call_id = st.text_input("Lookup Call ID Results", key="process_call_lookup")

    if target_call_id:
        with st.spinner("Fetching diarization and speaker results..."):
            try:
                result_response = requests.get(f"{API_URL}/results/{target_call_id}", timeout=30)
                if result_response.status_code == 200:
                    try:
                        result = result_response.json()
                        segments = result.get("results", [])
                        speaker_name_map = fetch_speaker_name_map()
                        have_audio = (
                            target_call_id == st.session_state.get("active_call_id")
                            and "active_file_bytes" in st.session_state
                        )
                        file_bytes = st.session_state.get("active_file_bytes")

                        st.divider()
                        st.subheader("📊 Execution Metrics")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Audio Duration", f"{result.get('duration', 0):.2f} sec")
                        c2.metric("Processing Time", f"{result.get('processing_time', 0):.3f} sec")
                        c3.metric("Segments Found", len(segments))

                        summary = result.get("summary") or {}
                        if summary or segments:
                            # ---------------------------------------------------------
                            # Dynamic Speaker Summary & Dual-Action Labeling
                            # ---------------------------------------------------------
                            st.divider()
                            st.subheader("🧑‍🤝‍🧑 Speaker Summary & Target Intelligence")

                            unique_speakers = sorted(set(seg.get("speaker_label", "Unknown") for seg in segments))
                            per_speaker_map = {
                                p.get("speaker_label"): p
                                for p in summary.get("per_speaker", [])
                            }

                            # Use the exact same counts computed by the backend API / JSON report
                            fallback_known = [s for s in unique_speakers if "unknown" not in s.lower() and s.upper() != "NOISE"]
                            fallback_unknown = [s for s in unique_speakers if "unknown" in s.lower()]

                            main_total = summary.get("total_speakers_detected", len(unique_speakers))
                            raw_total = summary.get("raw_speakers_detected", main_total)
                            known_count = summary.get("known_speaker_count", len(fallback_known))
                            raw_known_count = summary.get("raw_known_speaker_count", known_count)
                            unknown_count = summary.get("unknown_speaker_count", len(fallback_unknown))
                            raw_unknown_count = summary.get("raw_unknown_speaker_count", unknown_count)
                            excluded_count = summary.get("excluded_speaker_count", max(0, raw_total - main_total))
                            filter_rule = summary.get("filter_rule") or "minimum 5s or 3% of total speech"

                            total_display = f"{main_total} ({raw_total} detected)" if raw_total != main_total else str(main_total)
                            known_display = f"{known_count} ({raw_known_count} detected)" if raw_known_count != known_count else str(known_count)
                            unknown_display = f"{unknown_count} ({raw_unknown_count} detected)" if raw_unknown_count != unknown_count else str(unknown_count)

                            if excluded_count > 0:
                                count_help = (
                                    f"Counts speakers meeting the rule ({filter_rule}). "
                                    f"{excluded_count} label(s) below this threshold were excluded "
                                    "from the main count, but all raw segments are kept below."
                                )
                            else:
                                count_help = (
                                    f"Counts speakers meeting the rule ({filter_rule}). "
                                    "All detected labels met the threshold."
                                )

                            sc1, sc2, sc3 = st.columns(3)
                            with sc1:
                                st.metric("Total Speakers Detected", main_total, help=count_help)
                                if raw_total != main_total:
                                    st.caption(f"({raw_total} detected)")
                            with sc2:
                                st.metric("Known Matches", known_count)
                                if raw_known_count != known_count:
                                    st.caption(f"({raw_known_count} detected)")
                            with sc3:
                                st.metric("Unknown Speakers", unknown_count)
                                if raw_unknown_count != unknown_count:
                                    st.caption(f"({raw_unknown_count} detected)")

                            if excluded_count > 0:
                                st.caption(
                                    f"ℹ️ {excluded_count} speaker label(s) did not meet the filter rule "
                                    f"({filter_rule}) and were excluded from the main count. "
                                    "All raw segments are still listed below."
                                )
                            else:
                                st.caption(f"Filter rule: {filter_rule} (all detected labels met the rule).")

                            for spk in unique_speakers:
                                spk_segments = [seg for seg in segments if seg.get("speaker_label") == spk]
                                total_time = sum(seg.get("end_time", 0) - seg.get("start_time", 0) for seg in spk_segments)
                                is_unk = "unknown" in spk.lower()
                                display_label = format_speaker_display(spk, speaker_name_map)

                                icon = "🟡" if is_unk else "🟢"
                                label_display = display_label if not is_unk else f"Unknown Target ({spk})"

                                spk_meta = per_speaker_map.get(spk, {})
                                excluded_tag = " [excluded: short]" if spk_meta and not spk_meta.get("included_in_count", True) else ""
                                with st.expander(f"{icon} {label_display}{excluded_tag} — {len(spk_segments)} segment(s), {total_time:.1f}s total"):
                                    # DUAL-ACTION OPERATOR LABELING UI
                                    if is_unk:
                                        st.markdown("**Target Identity Management**")
                                        new_name = st.text_input("Assign Target Name", key=f"name_{spk}", placeholder="e.g., Commander Alpha")

                                        col_btn1, col_btn2 = st.columns(2)

                                        with col_btn1:
                                            if st.button("📝 Rename in Call Only", key=f"btn_local_{spk}", use_container_width=True, help="Updates the transcript locally. Does not save to the FAISS DB."):
                                                if not new_name:
                                                    st.warning("Enter a name first.")
                                                else:
                                                    with st.spinner("Updating transcript..."):
                                                        res = requests.post(f"{API_URL}/results/{target_call_id}/label", json={"old_label": spk, "new_label": new_name})
                                                        if res.status_code == 200:
                                                            st.success("Transcript updated!")
                                                            st.rerun()
                                                        else:
                                                            st.error(f"Failed to rename: {res.text}")

                                        with col_btn2:
                                            if st.button("🎯 Extract & Enroll Target", type="primary", key=f"btn_enroll_{spk}", use_container_width=True, help="Averages clean audio segments and permanently enrolls the voiceprint into the FAISS vector database."):
                                                if not new_name:
                                                    st.warning("Enter a name first.")
                                                elif not have_audio:
                                                    st.error("Audio file is no longer in memory. Please re-upload the file to extract a permanent voiceprint.")
                                                else:
                                                    with st.spinner(f"Extracting voiceprint for {new_name}..."):
                                                        payload_data = {"old_label": spk, "new_label": new_name}
                                                        payload_files = {"file": ("audio.wav", file_bytes, "audio/wav")}

                                                        res = requests.post(f"{API_URL}/results/{target_call_id}/enroll-unknown", data=payload_data, files=payload_files)

                                                        if res.status_code == 200:
                                                            st.success(f"Target Enrolled! Used {res.json().get('samples_used')} clean samples.")
                                                            st.rerun()
                                                        else:
                                                            st.error(f"Enrollment failed: {res.text}")

                                        st.divider()

                                    # Show Timestamps
                                    st.markdown("**Segment Breakdown:**")
                                    for seg in spk_segments:
                                        seg_dur = seg["end_time"] - seg["start_time"]
                                        conf_val = seg["confidence"] * 100
                                        if conf_val == 0.0 and seg_dur < 0.8:
                                            conf_text = "0.0% — too short (<0.8s), match skipped"
                                        else:
                                            conf_text = f"{conf_val:.1f}% confidence"
                                        st.write(
                                            f"⏱ `{seg['start_time']:.2f}s` → `{seg['end_time']:.2f}s`  "
                                            f"({conf_text})"
                                        )

                        if segments:
                            st.divider()
                            st.subheader("⏱ Speaker Diarization Timeline")
                            fig_timeline = plot_timeline(segments, speaker_name_map)
                            if fig_timeline:
                                st.plotly_chart(fig_timeline, width='stretch')
                            st.caption(
                                "Note: Simultaneous (overlapping) speech is not separated into "
                                "separate voices or transcripts in this version."
                            )

                            if have_audio:
                                fig_waveform = plot_waveform(file_bytes)
                                if fig_waveform:
                                    st.plotly_chart(fig_waveform, width='stretch')
                            else:
                                st.caption(
                                    "Audio playback/waveform is only available immediately after "
                                    "processing a file in this session -- looking up a different "
                                    "or older Call ID shows the timeline and data, but not playback."
                                )

                            st.divider()
                            st.subheader("🎧 Segment Breakdown & Audio Playback")
                            for idx, seg in enumerate(segments):
                                spk = seg.get("speaker_label", "Unknown")
                                display_label = format_speaker_display(spk, speaker_name_map)
                                start = seg.get("start_time", 0.0)
                                end = seg.get("end_time", 0.0)
                                conf = seg.get("confidence", 0.0) * 100

                                with st.container(border=True):
                                    if have_audio:
                                        col_info, col_conf, col_play = st.columns([3, 1, 2])
                                    else:
                                        col_info, col_conf = st.columns([3, 1])
                                        col_play = None

                                    with col_info:
                                        if spk == "NOISE":
                                            st.warning(f"**Segment {idx+1}: {display_label}**")
                                        elif "unknown" in spk.lower():
                                            st.error(f"**Segment {idx+1}: {display_label}**")
                                        else:
                                            st.success(f"**Segment {idx+1}: {display_label}**")

                                        overlap_str = " ⚠️ [Overlap Detected]" if seg.get("overlap_detected") else ""
                                        st.write(f"⏱ `{start:.2f}s` → `{end:.2f}s`{overlap_str}")

                                        transcript_text = seg.get("transcript", "")
                                        translation_text = seg.get("translation", "")

                                        if transcript_text:
                                            st.markdown(f"> 💬 **Native:** *\"{transcript_text}\"*")
                                            if translation_text and translation_text != transcript_text:
                                                st.markdown(f"> 🌐 **English:** *\"{translation_text}\"*")
                                        else:
                                            st.caption("_(No transcript generated)_")

                                    with col_conf:
                                        render_confidence_badge(conf)
                                        if conf == 0.0 and (end - start) < 0.8:
                                            st.caption("Too short (<0.8s) — match skipped")

                                    if col_play is not None:
                                        with col_play:
                                            render_segment_audio(file_bytes, start, end)

                            st.divider()
                            st.download_button(
                                label="⬇️ Download Full JSON Report",
                                data=json.dumps(result, indent=4),
                                file_name=f"diarization_report_{target_call_id}.json",
                                mime="application/json"
                            )
                        else:
                            st.warning("No speech segments detected.")
                    except json.JSONDecodeError:
                        st.error("Failed to parse results response as valid JSON.")
                elif result_response.status_code == 404:
                    st.warning("No results found for the requested Call ID.")
                else:
                    st.error(f"Could not fetch call results (Status {result_response.status_code}).")
            except requests.exceptions.RequestException as e:
                st.error(f"Could not fetch results from the backend: {e}")


# =========================================================
# TAB 2: Live Monitoring (continuous mic listening)
# =========================================================

CHUNK_SECONDS = 5
SILENCE_RMS_THRESHOLD = 300.0  # tunable RMS threshold
MAX_TIMELINE_ENTRIES = 100


class LiveIdentifyProcessor(AudioProcessorBase):
    """
    Ultra-lightweight recv() processor.
    recv() ONLY puts raw frame arrays into an internal queue (< 0.1ms execution time).
    All array concatenation, RMS checks, WAV encoding, and API requests happen on
    a background consumer thread, reducing frame drops and pipeline stalls.
    """

    def __init__(self):
        self.frame_queue: "queue.Queue[tuple[np.ndarray, int]]" = queue.Queue()
        self.results_queue: "queue.Queue[dict]" = queue.Queue()
        self.raw_audio_queue: "queue.Queue[np.ndarray]" = queue.Queue()

        # Background thread handles buffering, RMS, normalization, and API calls
        threading.Thread(target=self._process_loop, daemon=True).start()

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        arr = frame.to_ndarray().astype(np.float32)

        if frame.layout.name == "stereo":
            mono = arr.reshape(-1, 2).mean(axis=1)
        else:
            mono = arr.reshape(-1)

        # Non-blocking push to background queue
        self.frame_queue.put((mono, frame.sample_rate))
        return frame

    def _process_loop(self) -> None:
        buffer: list[np.ndarray] = []
        buffered_samples = 0
        sample_rate: int | None = None

        while True:
            mono, sr = self.frame_queue.get()
            sample_rate = sr
            buffer.append(mono)
            buffered_samples += len(mono)

            needed_samples = int(sample_rate * CHUNK_SECONDS)
            if buffered_samples >= needed_samples:
                full_audio = np.concatenate(buffer)
                chunk = full_audio[:needed_samples]
                remaining = full_audio[needed_samples:]

                buffer = [remaining] if len(remaining) > 0 else []
                buffered_samples = len(remaining)

                self._handle_chunk(chunk, sample_rate)

    def _handle_chunk(self, chunk: np.ndarray, sr: int) -> None:
        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) if chunk.size else 0.0

        # Push to raw audio queue for live waveform plotting
        self.raw_audio_queue.put(chunk)

        if rms < SILENCE_RMS_THRESHOLD:
            self.results_queue.put({
                "status": "silence", "speaker_id": None,
                "speaker_name": None, "confidence": 0.0,
            })
            return

        peak = np.max(np.abs(chunk))
        normalized = (chunk / peak * 32767 * 0.95) if peak > 0 else chunk
        pcm16 = normalized.astype(np.int16)

        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        try:
            resp = requests.post(
                f"{API_URL}/identify-chunk",
                files={"file": (f"live_chunk_{uuid.uuid4().hex}.wav", wav_io.getvalue(), "audio/wav")},
                timeout=10,
            )
            if resp.status_code == 200:
                self.results_queue.put(resp.json())
        except requests.exceptions.RequestException:
            pass


with tab_live:
    st.header("🔴 LIVE SPEAKER MONITORING")

    webrtc_ctx = webrtc_streamer(
        key="live-speaker-monitor",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=LiveIdentifyProcessor,
        media_stream_constraints={"audio": True, "video": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )

    if "live_feed" not in st.session_state:
        st.session_state["live_feed"] = []
    if "last_speaker" not in st.session_state:
        st.session_state["last_speaker"] = None
    if "latest_raw_chunk" not in st.session_state:
        st.session_state["latest_raw_chunk"] = None

    @st.fragment(run_every=1)
    def render_live_status():
        processor = webrtc_ctx.audio_processor if webrtc_ctx.state.playing else None

        if processor is not None:
            while True:
                try:
                    info = processor.results_queue.get_nowait()
                except queue.Empty:
                    break
                else:
                    ts = datetime.now().strftime("%H:%M:%S")
                    if info.get("status") in ("silence", "too_short"):
                        entry = {"time": ts, "speaker": "(no speech)", "confidence": 0.0}
                    elif info.get("status") == "unknown":
                        entry = {"time": ts, "speaker": "Unknown Speaker", "confidence": info.get("confidence", 0.0)}
                    else:
                        entry = {
                            "time": ts,
                            "speaker": info.get("speaker_name") or info.get("speaker_id"),
                            "confidence": info.get("confidence", 0.0)
                        }

                    st.session_state["live_feed"].append(entry)
                    st.session_state["live_feed"] = st.session_state["live_feed"][-MAX_TIMELINE_ENTRIES:]

            while True:
                try:
                    chunk_arr = processor.raw_audio_queue.get_nowait()
                except queue.Empty:
                    break
                else:
                    st.session_state["latest_raw_chunk"] = chunk_arr

        # 2. Add live status badges
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Microphone", "Listening" if webrtc_ctx.state.playing else "Stopped")
        m_col2.metric("Chunk", f"{CHUNK_SECONDS} sec")
        m_col3.metric("Backend", "Online" if backend_online else "Offline")

        st.divider()

        # 1. Focus Status Card & 10. Speaker change alert
        current = st.session_state["live_feed"][-1] if st.session_state["live_feed"] else None

        if current:
            curr_spk = current["speaker"]

            # Toast alert on speaker switch
            if st.session_state["last_speaker"] and st.session_state["last_speaker"] != curr_spk:
                st.toast(f"🔄 Speaker changed: {st.session_state['last_speaker']} → {curr_spk}")
            st.session_state["last_speaker"] = curr_spk

            conf_pct = min(max(current["confidence"], 0.0), 1.0)

            with st.container(border=True):
                if curr_spk == "(no speech)":
                    st.markdown("### ⚫ CURRENT SPEAKER: No Speech Detected")
                elif curr_spk == "Unknown Speaker":
                    st.markdown("### 🟡 CURRENT SPEAKER")
                    st.title("Unknown Speaker")
                    st.caption(f"Confidence: {conf_pct * 100:.1f}%")
                    st.progress(conf_pct)
                else:
                    st.markdown("### 🟢 CURRENT SPEAKER")
                    st.title(curr_spk)
                    st.caption(f"Confidence: {conf_pct * 100:.1f}%")
                    st.progress(conf_pct)
        else:
            with st.container(border=True):
                st.markdown("### ⚫ No Speech Detected")

        st.divider()

        # 9. Split Layout: Timeline | Statistics
        col_left, col_right = st.columns([2, 1])

        with col_left:
            # 7. Collapsible timeline & 3/4. Color-coded Speaker Table
            with st.expander("Recent Activity (Timeline)", expanded=True):
                if not st.session_state["live_feed"]:
                    st.caption("No detections yet -- waiting for audio stream.")
                else:
                    records = []
                    for entry in reversed(st.session_state["live_feed"][-20:]):
                        spk = entry["speaker"]
                        conf_str = f"{entry['confidence'] * 100:.0f}%" if spk != "(no speech)" else "-"

                        if spk == "(no speech)":
                            badge = "⚫ Silence"
                        elif spk == "Unknown Speaker":
                            badge = f"🟡 {spk}"
                        else:
                            badge = f"🟢 {spk}"

                        records.append({
                            "Time": entry["time"],
                            "Speaker": badge,
                            "Confidence": conf_str
                        })

                    df_timeline = pd.DataFrame(records)
                    st.dataframe(df_timeline, width='stretch', hide_index=True)

        with col_right:
            # 5. Detection statistics
            st.subheader("Statistics")
            if st.session_state["live_feed"]:
                counts = {}
                for e in st.session_state["live_feed"]:
                    s = e["speaker"]
                    if s != "(no speech)":
                        counts[s] = counts.get(s, 0) + 1

                if counts:
                    for spk_name, count in counts.items():
                        st.write(f"**{spk_name}** .......... `{count}` detections")
                else:
                    st.caption("No speaker detections registered today.")
            else:
                st.caption("Waiting for data...")

        # 8. Live waveform visualization
        st.divider()
        st.subheader("Live Audio Waveform")
        if st.session_state["latest_raw_chunk"] is not None and len(st.session_state["latest_raw_chunk"]) > 0:
            raw_data = st.session_state["latest_raw_chunk"]
            fig_live = go.Figure()
            fig_live.add_trace(go.Scatter(
                y=raw_data[::50],
                mode='lines',
                line=dict(color='#00CC96', width=1.5),
                hoverinfo='skip'
            ))
            fig_live.update_layout(
                height=150,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(visible=False),
                yaxis=dict(visible=False)
            )
            st.plotly_chart(fig_live, width='stretch')
        else:
            st.caption("────────── waveform offline ──────────")

    render_live_status()

# =========================================================
# TAB 3: Intelligence Search (Search Database)
# =========================================================
with tab_search:
    st.header("🔍 Global Intelligence Search")
    st.write("Search the master database by **Target Name**, **Intercept Name**, or **Reverse Voice Match**.")

    search_mode = st.radio("Search Method", ["Text Search", "Reverse Voice Search"], horizontal=True)

    if search_mode == "Text Search":
        search_query = st.text_input("Enter Search Query", placeholder="e.g., Commander Alpha, or Vietnam_Intercept.wav")

        if search_query:
            with st.spinner("Querying database..."):
                try:
                    search_res = requests.get(f"{API_URL}/search", params={"q": search_query}, timeout=10)
                    if search_res.status_code == 200:
                        data = search_res.json()
                        spk_matches = data.get("speakers", [])
                        file_matches = data.get("files", [])

                        col_spk, col_file = st.columns(2)

                        with col_spk:
                            st.subheader(f"🧑 Target Matches ({len(spk_matches)})")
                            if not spk_matches:
                                st.info("No targets found matching that name.")
                            for spk in spk_matches:
                                with st.container(border=True):
                                    st.markdown(f"### 🟢 {spk['name']}")
                                    st.caption(f"Profile ID: `{spk['id']}` | Voiceprint Samples: {spk['sample_count']}")

                                    st.write("**Detected in Intercepts:**")
                                    if not spk['calls']:
                                        st.write("- (No intercepts yet)")
                                    for c in spk['calls']:
                                        st.write(f"- 📄 `{c['filename']}`")
                                        try:
                                            audio_res = requests.get(f"{API_URL}/audio/{c['id']}", timeout=10)
                                            if audio_res.status_code == 200:
                                                st.audio(audio_res.content, format="audio/wav")
                                            else:
                                                st.caption("⚠️ Audio not available for playback for this intercept.")
                                        except requests.exceptions.RequestException:
                                            st.caption("⚠️ Could not reach backend to fetch audio.")

                        with col_file:
                            st.subheader(f"📄 File Matches ({len(file_matches)})")
                            if not file_matches:
                                st.info("No files found matching that name.")
                            for f in file_matches:
                                with st.container(border=True):
                                    st.markdown(f"### 📄 {f['filename']}")
                                    st.caption(f"Call ID: `{f['id']}`")

                                    st.write("**Speakers Present in File:**")
                                    for s in f['speakers']:
                                        icon = "🟡" if "unknown" in s.lower() else "🟢"
                                        st.write(f"- {icon} {s}")

                                    try:
                                        audio_res = requests.get(f"{API_URL}/audio/{f['id']}", timeout=10)
                                        if audio_res.status_code == 200:
                                            st.audio(audio_res.content, format="audio/wav")
                                        else:
                                            st.caption("⚠️ Audio not available for playback for this file.")
                                    except requests.exceptions.RequestException:
                                        st.caption("⚠️ Could not reach backend to fetch audio.")

                    else:
                        st.error("Failed to query the database.")
                except requests.exceptions.RequestException as e:
                    st.error(f"Network error during search: {e}")

    else:
        st.info("Upload an unidentified audio clip. The system will extract the voiceprint and hunt the database for all historical intercepts featuring this target.")
        voice_query = st.file_uploader("Upload Voice Snippet", type=["wav", "mp3"], key="voice_search_uploader")

        if st.button("🔎 Run Reverse Voice Search", type="primary") and voice_query:
            with st.spinner("Analyzing voiceprint and scanning database..."):
                try:
                    res = requests.post(
                        f"{API_URL}/search/voice",
                        files={"file": ("query.wav", voice_query.getvalue(), "audio/wav")},
                        timeout=30
                    )
                    if res.status_code == 200:
                        data = res.json()
                        if data.get("status") == "success":
                            spk = data["speaker"]
                            st.success(f"**Target Identified:** {spk['name']}")
                            st.caption(f"Match Confidence: {data['confidence']*100:.1f}%")

                            st.divider()
                            st.write("### 📂 Historical Intercepts")
                            if not spk['calls']:
                                st.write("Target has no prior intercept history.")

                            for c in spk['calls']:
                                with st.container(border=True):
                                    st.write(f"📄 `{c['filename']}`")
                                    try:
                                        audio_res = requests.get(f"{API_URL}/audio/{c['id']}", timeout=10)
                                        if audio_res.status_code == 200:
                                            st.audio(audio_res.content, format="audio/wav")
                                        else:
                                            st.caption("⚠️ Audio not available for playback for this intercept.")
                                    except requests.exceptions.RequestException:
                                        st.caption("⚠️ Could not reach backend to fetch audio.")
                        else:
                            st.warning(data.get("message", "No voice match found in the database."))
                    else:
                        st.error(f"Search failed: {res.text}")
                except Exception as e:
                    st.error(f"Network error during voice search: {e}")


# =========================================================
# TAB 4: Speaker Management (View / Enroll / Delete)
# =========================================================
with tab_manage:
    st.header("👥 Speaker Database Management")

    col_enroll, col_list = st.columns([1, 1])

    with col_enroll:
        st.subheader("Enroll New Speaker")

        new_speaker_name = st.text_input(
            "Speaker Name",
            key="enroll_name_input"
        )

        enroll_form_version = st.session_state.setdefault("enroll_form_version", 0)

        st.caption(
            "💡 Use short, clean recordings — 10-60 seconds each, a few "
            "samples per person is ideal. Enrollment builds a voiceprint "
            "from clear speech; it doesn't need (and isn't meant for) long "
            "recordings. To identify speakers within a long recording, use "
            "the Process Audio tab instead."
        )

        enrollment_files = st.file_uploader(
            "Upload audio sample(s) for speaker embedding",
            type=["wav", "mp3"],
            accept_multiple_files=True,
            key=f"enroll_files_input_v{enroll_form_version}"
        )

        enroll_mic_sample = st.audio_input(
            "...or record one more sample via microphone",
            key=f"enroll_mic_input_v{enroll_form_version}"
        )

        all_enrollment_sources = []
        if enrollment_files:
            for f in enrollment_files:
                all_enrollment_sources.append((f, f.name))
        if enroll_mic_sample is not None:
            all_enrollment_sources.append((enroll_mic_sample, f"live_{uuid.uuid4().hex}.wav"))

        if "duplicate_success" in st.session_state:
            st.success(st.session_state.pop("duplicate_success"))

        if "last_enrollment" in st.session_state:
            data = st.session_state.pop("last_enrollment")

            if data["success"]:
                st.success(f"Successfully enrolled **{data['name']}**!")
            else:
                st.error(data["message"])

            st.subheader("📋 Enrollment Quality Report")

            for i, report in enumerate(data["quality_reports"], start=1):
                st.markdown(f"### Sample {i}")
                c1, c2, c3 = st.columns(3)
                c1.metric("Speech", f"{report['speech_seconds']} s")

                snr = report["snr_db"]
                with c2:
                    st.write("**SNR**")
                    if snr is None:
                        st.info("N/A")
                    elif snr > 20:
                        st.success(f"{snr} dB")
                    elif snr >= 10:
                        st.warning(f"{snr} dB")
                    else:
                        st.error(f"{snr} dB")

                c3.metric("Clipping", f"{report['clipping_ratio']} %")

                if report["passed"]:
                    st.success("Passed")
                else:
                    st.error("Failed")
                    for reason in report["reasons"]:
                        st.write(f"• {reason}")

        if "duplicate_enrollment" in st.session_state:
            dup = st.session_state["duplicate_enrollment"]
            st.warning("⚠ Possible duplicate speaker detected")
            st.write(f"**Existing Speaker:** {dup['speaker']}")
            display_similarity = max(0.0, min(1.0, dup['similarity']))
            st.write(f"**Similarity:** {display_similarity * 100:.2f}%")

            c1, c2 = st.columns(2)
            with c1:
                if st.button("➕ Add Samples", key="duplicate_add_samples"):
                    with st.spinner("Updating speaker profile..."):
                        try:
                            payload_files = dup["files_payload"]
                            add_res = requests.post(
                                f"{API_URL}/speakers/{dup['speaker_id']}/add-samples",
                                files=payload_files,
                                timeout=600,
                            )
                            if add_res.status_code == 200:
                                info = add_res.json()
                                st.session_state["duplicate_success"] = (
                                    f"Samples successfully added to {dup['speaker']}. "
                                    f"Total recordings now contributing: {info.get('total_samples')}."
                                )
                                del st.session_state["duplicate_enrollment"]
                                st.rerun()
                            else:
                                st.error(add_res.text)
                        except requests.exceptions.RequestException as e:
                            st.error(f"Could not reach the backend at {API_URL}: {e}")

            with c2:
                if st.button("Cancel", key="duplicate_cancel"):
                    del st.session_state["duplicate_enrollment"]
                    st.rerun()

        if st.button("Register & Enroll", type="primary"):
            if not new_speaker_name.strip():
                st.warning("Please provide a speaker name.")
            elif not all_enrollment_sources:
                st.warning("Please upload or record at least one WAV or MP3 sample.")
            else:
                files_payload = [
                    (
                        "files",
                        (
                            name,
                            f.getvalue(),
                            "audio/mpeg" if name.lower().endswith(".mp3") else "audio/wav",
                        ),
                    )
                    for f, name in all_enrollment_sources
                ]
                with st.spinner("Generating speaker profile..."):
                    try:
                        res = requests.post(
                            f"{API_URL}/enroll",
                            data={"name": new_speaker_name.strip()},
                            files=files_payload,
                            timeout=600,
                        )
                        if res.status_code == 200:
                            resp = res.json()
                            st.session_state["last_enrollment"] = {
                                "success": True,
                                "name": new_speaker_name.strip(),
                                "quality_reports": resp.get("quality_reports", []),
                            }
                            st.session_state["enroll_form_version"] = enroll_form_version + 1
                            st.rerun()
                        elif res.status_code == 409:
                            detail = res.json()["detail"]
                            st.session_state["duplicate_enrollment"] = {
                                "speaker_id": detail["speaker_id"],
                                "speaker": detail["speaker"],
                                "similarity": detail["similarity"],
                                "files_payload": files_payload,
                            }
                            st.rerun()
                        elif res.status_code == 422:
                            try:
                                detail = res.json().get("detail")
                            except json.JSONDecodeError:
                                detail = None

                            if isinstance(detail, dict) and "quality_reports" in detail:
                                st.session_state["last_enrollment"] = {
                                    "success": False,
                                    "name": new_speaker_name.strip(),
                                    "quality_reports": detail["quality_reports"],
                                    "message": detail.get("message", "Enrollment failed the quality gate."),
                                }
                                st.rerun()
                            else:
                                msg = detail if isinstance(detail, str) else res.text
                                st.error(f"Enrollment failed: {msg}")
                        else:
                            st.error(f"Enrollment failed (Status {res.status_code}): {res.text}")
                    except requests.exceptions.RequestException as e:
                        st.error(f"Could not reach the backend at {API_URL}: {e}")

    with col_list:
        st.subheader("Enrolled Speakers")
        try:
            spk_res = requests.get(f"{API_URL}/speakers", timeout=2)
            if spk_res.status_code == 200:
                try:
                    speakers_data = spk_res.json()
                    if speakers_data:
                        for spk in speakers_data:
                            spk_id = spk.get('id')
                            with st.container(border=True):
                                msg_key = f"add_samples_msg_{spk_id}"
                                if msg_key in st.session_state:
                                    st.success(st.session_state.pop(msg_key))

                                s_col1, s_col2 = st.columns([3, 1])
                                with s_col1:
                                    st.write(f"👤 **{spk.get('name')}**")
                                    st.caption(f"ID: `{spk_id}`")
                                with s_col2:
                                    if st.button("Delete", key=f"del_{spk_id}"):
                                        try:
                                            del_res = requests.delete(f"{API_URL}/speakers/{spk_id}", timeout=10)
                                            if del_res.status_code == 200:
                                                st.toast(f"Deleted speaker {spk.get('name')}")
                                                st.rerun()
                                            else:
                                                st.error("Failed to delete speaker.")
                                        except requests.exceptions.RequestException as e:
                                            st.error(f"Error during deletion request: {e}")

                                add_samples_version_key = f"add_samples_version_{spk_id}"
                                add_samples_version = st.session_state.setdefault(add_samples_version_key, 0)

                                with st.expander(f"➕ Add more samples for {spk.get('name')}"):
                                    with st.form(key=f"add_samples_form_{spk_id}_v{add_samples_version}"):
                                        add_sample_files = st.file_uploader(
                                            "Upload additional WAV or MP3 sample(s)",
                                            type=["wav", "mp3"],
                                            accept_multiple_files=True,
                                            key=f"uploader_{spk_id}_v{add_samples_version}"
                                        )
                                        add_sample_mic = st.audio_input(
                                            "...or record a sample via microphone",
                                            key=f"mic_{spk_id}_v{add_samples_version}"
                                        )

                                        submit_add = st.form_submit_button("Add Samples")

                                    if submit_add:
                                        all_add_sources = []
                                        if add_sample_files:
                                            for f in add_sample_files:
                                                all_add_sources.append((f.getvalue(), f.name))
                                        if add_sample_mic is not None:
                                            all_add_sources.append((add_sample_mic.getvalue(), f"live_{uuid.uuid4().hex}.wav"))

                                        if not all_add_sources:
                                            st.warning("Please upload or record at least one WAV or MP3 sample.")
                                        else:
                                            add_files_payload = [
                                                (
                                                    "files",
                                                    (
                                                        name,
                                                        content,
                                                        "audio/mpeg" if name.lower().endswith(".mp3") else "audio/wav",
                                                    ),
                                                )
                                                for content, name in all_add_sources
                                            ]
                                            with st.spinner("Updating speaker profile..."):
                                                try:
                                                    add_res = requests.post(
                                                        f"{API_URL}/speakers/{spk_id}/add-samples",
                                                        files=add_files_payload,
                                                        timeout=600,
                                                    )
                                                    if add_res.status_code == 200:
                                                        info = add_res.json()

                                                        st.session_state[f"add_samples_msg_{spk_id}"] = (
                                                            f"Profile updated: {info.get('samples_added')} "
                                                            f"sample(s) added, {info.get('total_samples')} "
                                                            f"total recordings now contributing."
                                                        )

                                                        st.session_state[add_samples_version_key] = add_samples_version + 1
                                                        st.rerun()
                                                    else:
                                                        st.error(f"Failed to add samples: {add_res.text}")
                                                except requests.exceptions.RequestException as e:
                                                    st.error(f"Network error while adding samples: {e}")
                    else:
                        st.info("No enrolled speakers found in the database.")
                except json.JSONDecodeError:
                    st.error("Invalid response format received for speaker listing.")
            else:
                st.info("Endpoint `/speakers` not responding or not configured yet.")
        except requests.exceptions.RequestException:
            st.warning("Could not reach `/speakers` endpoint to list enrolled profiles.")


# =========================================================
# TAB 5: System Logs & Export Management
# =========================================================
with tab_logs:
    st.header("📋 Session Logs & System Exports")

    st.subheader("Processed Calls History")
    try:
        history_res = requests.get(f"{API_URL}/history", timeout=2)
        if history_res.status_code == 200:
            try:
                history_data = history_res.json()
                if history_data:
                    df_history = pd.DataFrame(history_data)
                    st.dataframe(df_history, width='stretch')
                else:
                    st.info("No prior processing history logged.")
            except json.JSONDecodeError:
                st.error("Failed to parse history data as valid JSON.")
        else:
            st.info("History endpoint `/history` returned no records.")
    except requests.exceptions.RequestException:
        st.warning("Could not connect to `/history` endpoint.")