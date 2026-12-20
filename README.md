# Speaker Identification & Diarization System

An offline, on-premise system that listens to an audio recording and answers four questions:

1. **How many different voices are in it?**
2. **When does each voice speak?** (start/end timestamps)
3. **Who is it?** (matched against speakers you have enrolled)
4. **What was said?** (speech-to-text for each segment)

Voices that do not match an enrolled speaker are labelled `Unknown_1`, `Unknown_2`, and so on. Results are shown in a Streamlit dashboard and are available through a FastAPI backend. It was built with noisy, radio-style audio in mind and runs on CPU without any cloud service.

---

## Dashboard

| Tab | What it does |
|---|---|
| **Process Audio** | Upload a WAV/MP3 (or record from the microphone) and get speakers, timestamps, confidence, transcripts and audio playback per segment. |
| **Live Identification** | Continuously listens to the microphone and identifies the current speaker every 5 seconds. |
| **Intelligence Search** | Search by speaker name or file name, or upload a voice clip to find every recording that contains that voice. |
| **Speaker Management** | Enroll new speakers (with an audio quality report), add samples to an existing speaker, delete speakers. |
| **Logs & Exports** | History of processed calls. |

Features on the Process Audio tab:

- **Speaker summary** with filtered speaker counts (5 s or 3% rule), the raw detected count when it differs, known matches and unknown speakers.
- **Conversation timeline**: one block per segment, coloured by speaker. Hover over a block to see its time range, match confidence and a preview of the words.
- **Share of conversation** (donut chart) and **talk time per label** (bar chart).
- **Audio waveform** shaded in each speaker's colour.
- **Speed metric**: processing time compared with audio length.
- **Review flags**: segments that are very short, borderline matches, overlapping, or without a transcript are marked "Needs review".
- **Keyword watchlist**: type keywords to highlight the segments whose transcript contains them.
- **Naming unknown speakers**: rename a label for one call only, or extract a voiceprint and enroll that speaker permanently.
- **Exports**: full JSON report, plain-text transcript (`.txt`) and subtitles (`.srt`).

---

## How it works

```
Audio file / microphone
        |
        v
Preprocessing  - auto-detects "standard" vs "radio-noisy" audio
        |          standard: spectral noise reduction
        |          radio-noisy: 200-3800 Hz band-pass filter
        v
Voice activity detection (Silero VAD)  - finds the speech, drops silence and static
        |
        v
Diarization  - 0.8 s windows (0.4 s step) -> ECAPA-TDNN voice embeddings
        |        -> similarity graph -> spectral clustering
        |        -> the number of voices is chosen automatically (eigengap)
        v
Identification  - each segment's embedding is compared with the enrolled
        |         speakers stored in FAISS (cosine similarity)
        v
Transcription  - faster-whisper ("small", CPU, int8) per segment
        |
        v
SQLite database  ->  FastAPI  ->  Streamlit dashboard
```

Details:

- The number of speakers is **not fixed**. It is estimated for each recording (up to 8).
- Segments shorter than 0.8 s are too short to identify reliably. They keep their cluster label and show 0% confidence.
- A segment is given an enrolled speaker's name only when its similarity to that profile is at or above the match threshold (`SIMILARITY_THRESHOLD`, default 0.65 in `config.py`).

### How speaker counts work

The dashboard counts **labels**, not voices. The diarizer first separates the recording into voices (`Unknown_1`, `Unknown_2`, ...). Identification then renames the segments that match an enrolled profile to that speaker's name. Segments that do not match, and segments that are too short to match, keep their cluster label. One voice can therefore appear under two labels, so the label count can be higher than the number of voices.

To keep the main count realistic, a short filter is applied when counting:

- **Main count:** `Total Speakers Detected`, `Known Matches` and `Unknown Speakers` include only labels with at least **5 seconds** or **3% of the total speech**.
- **Raw count:** when a short label is left out, the raw count appears underneath the metric (for example `2` with `(3 detected)` below it). The left-out label is tagged `[excluded: short]` in the speaker list.
- **Nothing is hidden:** all raw segments stay visible in the timeline, charts and the JSON export.
- **One count everywhere:** the counts are computed by the backend (`api/main.py`) and shown by the dashboard, so the screen and the downloaded report agree.

This filter only hides very short labels. It is a display rule, not a change to diarization or identification, so it does not tell you the true number of voices. Hover over the "Total Speakers Detected" metric in the dashboard to see the rule that was applied.

---

## Measured results

All figures below come from **synthetic test clips** (generated speech with known speaker turns). They were scored frame by frame with an optimal speaker mapping and no forgiveness collar, so they are stricter than some published numbers.

| Test | Result |
|---|---|
| 2-speaker synthetic clip | correct speaker count, 8.3% diarization error |
| Harder synthetic clip (short turns) | correct speaker count, 15.5% diarization error |
| Same harder clip, NVIDIA Nemotron-3-Diarization (tried as an alternative) | 45.4% diarization error |
| Speed on CPU (2 min 14 s recording, 27 segments) | about 160 s to process, roughly 1.2x the audio length (run times vary slightly) |

---

## Known limitations

- **Real radio audio has not been validated.** There is no ground truth for the field recordings tested, so speaker counts on them are unverified.
- **Overlapping speech is not separated.** When two people talk at the same time, the segment is assigned to one voice.
- **Short segments are unreliable.** Segments under 0.8 s are not identified, and the transcription of short, noisy clips can contain mistakes or repeated phrases.
- **Speed.** Processing runs on CPU and takes longer than the length of the recording. A GPU would make it much faster.
- **Unenrolled speakers have low match confidence by design.** A low score on an `Unknown_N` label means "no enrolled speaker matches", not "the system is unsure of the voice".

---

## Running the system

### Option A: Docker

```bash
docker compose up --build
```

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs

### Option B: Locally

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements-backend.txt
pip install -r requirements-frontend.txt
```

Start the backend from the project folder:

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

In a second terminal, start the dashboard and tell it where the backend is. The dashboard defaults to the Docker address (`http://backend:8000`), so this step is required when running locally:

```bash
export API_URL=http://localhost:8000     # Windows (PowerShell): $env:API_URL="http://localhost:8000"
streamlit run dashboard.py
```

### Running offline

Everything runs on the local machine once the model folders are in place:

- **Speaker embeddings (ECAPA-TDNN):** loaded locally from `models/ecapa/`.
- **Transcription (faster-whisper):** loaded locally from `models/whisper-small/` (CPU, `int8`).
- **Voice activity detection (Silero VAD):** loaded locally from `models/silero-vad/`. If that folder is missing, it falls back to the Torch cache, and then to a simpler energy-based detector, which is less accurate.

To guarantee offline execution with no Hugging Face network calls:

```bash
export HF_HUB_OFFLINE=1
```

---

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend status |
| POST | `/process` | Process an audio file (`file`, `audio_mode`, `transcription_language`) and return a `call_id` |
| GET | `/results/{call_id}` | Segments, transcripts and speaker summary for a call |
| GET | `/audio/{call_id}` | Saved audio for playback |
| GET | `/history` | Processed calls |
| POST | `/enroll` | Enroll a speaker (`name`, `files`); quality-checked |
| GET | `/speakers` | Enrolled speakers |
| DELETE | `/speakers/{speaker_id}` | Remove a speaker |
| POST | `/speakers/{speaker_id}/add-samples` | Add recordings to an existing profile |
| POST | `/identify-chunk` | Fast identification of a short clip (used by the live tab) |
| GET | `/search` | Search speakers and files by name |
| POST | `/search/voice` | Find recordings that contain a given voice |
| POST | `/results/{call_id}/label` | Rename an unknown label for one call |
| POST | `/results/{call_id}/enroll-unknown` | Turn an unknown label into an enrolled speaker |

---

## Configuration

Settings are in `config.py`:

```python
VAD_BACKEND = "silero"
DIARIZER_BACKEND = "clustering"
EMBEDDER_BACKEND = "ecapa"
VECTOR_STORE_BACKEND = "faiss"
SIMILARITY_THRESHOLD = 0.65
SAMPLE_RATE = 16000
```

---

## Project structure

```
speaker_id_system/
├── api/               FastAPI endpoints
├── audio/             Loading, noise handling, audio-mode detection
├── vad/               Voice activity detection (Silero, energy fallback)
├── diarization/       Spectral-clustering diarizer
├── embedding/         ECAPA-TDNN embeddings
├── matching/          Speaker matching and enrollment quality checks
├── database/          SQLite models and FAISS vector store
├── models/            Local model files and the speaker index
├── tests/
├── transcription.py   faster-whisper wrapper
├── pipeline.py        Ties all the steps together
├── dashboard.py       Streamlit dashboard
├── config.py
├── Dockerfile
├── docker-compose.yml
├── requirements-backend.txt
├── requirements-frontend.txt
└── RUN.md
```

---

## Technology

- **Backend:** FastAPI, SQLAlchemy, SQLite
- **Dashboard:** Streamlit, Streamlit-WebRTC, Plotly, Pandas, PyAV
- **Speech and audio:** SpeechBrain (ECAPA-TDNN), Silero VAD, faster-whisper, PyTorch, SciPy
- **Clustering and search:** scikit-learn (spectral clustering), FAISS (cosine similarity)
- **Deployment:** Docker, Docker Compose

---

## Author

Himangshu Borah
Computer Science & Engineering
Assam Science and Technology University / Jorhat Engineering College

## License

This project is intended for educational and research purposes.
