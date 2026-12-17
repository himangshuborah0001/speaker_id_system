# Speaker Identification System

A production-oriented Speaker Identification and Speaker Diarization system built with FastAPI, Streamlit, SpeechBrain ECAPA-TDNN, and FAISS.

The system allows enrollment of known speakers, identification of speakers from uploaded audio, speaker diarization, result visualization, and Docker-based deployment.

---

## Features

- Speaker Enrollment & Quality Analysis
- Speaker Identification & Diarization
- 🔴 Live Continuous Speaker Monitoring (WebRTC Streamer)
- Interactive Timeline & Audio Waveform Visualization
- ECAPA-TDNN Speaker Embeddings
- FAISS Vector Database Search
- FastAPI Backend
- Streamlit Dashboard
- Speaker Management (Enroll / Delete / Add Samples)
- Processing History & Session Logs
- Confidence Scores & Audio Playback
- JSON Export
- Multi-Stage Docker & Docker Compose Support

---

## Project Structure

speaker_id_system/
│
├── api/
├── audio/
├── database/
├── diarization/
├── embedding/
├── matching/
├── models/
├── vad/
│
├── dashboard.py
├── pipeline.py
├── config.py
├── Dockerfile
├── docker-compose.yml
├── requirements-backend.txt
├── requirements-frontend.txt
├── README.md
└── RUN.md


---

## Technology Stack

**Backend**
- FastAPI
- SQLAlchemy
- SQLite

**Frontend**
- Streamlit
- Streamlit-WebRTC
- Plotly
- Pandas
- PyAV

**Machine Learning**
- SpeechBrain
- ECAPA-TDNN
- PyTorch
- Scikit-Learn

**Vector Search**
- FAISS

**Deployment**
- Docker (Multi-Stage Builds)
- Docker Compose

---

## Pipeline

Audio Upload / Live Stream
│
▼
Preprocessing & VAD
│
▼
Speaker Diarization
│
▼
ECAPA-TDNN Embedding Extraction
│
▼
FAISS Similarity Search
│
▼
Decision Engine
│
▼
Results Database
│
▼
Dashboard Visualization


---

## API Endpoints

### Health
```http
GET /health
Enroll Speaker
HTTP
POST /enroll
Parameters: name, files

Add Samples to Enrolled Speaker
HTTP
POST /speakers/{speaker_id}/add-samples
Parameters: files

Process Audio File
HTTP
POST /process
Parameters: file

Identify Audio Chunk
HTTP
POST /identify-chunk
Parameters: file

Get Results
HTTP
GET /results/{call_id}
Get Processing History
HTTP
GET /history
Get & Delete Enrolled Speakers
HTTP
GET /speakers
DELETE /speakers/{speaker_id}
Running Locally
1. Create Virtual Environment
Bash
python -m venv venv
2. Activate Virtual Environment
Windows: venv\Scripts\activate

Linux/macOS: source venv/bin/activate

3. Install Requirements
For running both services locally:

Bash
pip install -r requirements-backend.txt
pip install -r requirements-frontend.txt
4. Start Backend
Bash
uvicorn api.main:app --reload
5. Start Streamlit Dashboard
Bash
streamlit run dashboard.py
Running with Docker
Build & Run Containers
Bash
docker compose up --build
Dashboard: http://localhost:8501

FastAPI API Docs: http://localhost:8000/docs

Configuration
System configuration is managed directly in config.py.

Python
VAD_BACKEND = "energy"
DIARIZER_BACKEND = "clustering"
EMBEDDER_BACKEND = "ecapa"
VECTOR_STORE_BACKEND = "faiss"
Models Used
Speaker Embedding
Model: SpeechBrain ECAPA-TDNN

Embedding Dimension: 192

Vector Search
Engine: FAISS IndexFlatIP

Similarity Metric: Cosine Similarity

Author
Himangshu Borah

Computer Science & Engineering

Assam Science and Technology University / Jorhat Engineering College

License
This project is intended for educational and research purposes.