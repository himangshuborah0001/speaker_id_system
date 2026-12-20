# Speaker Identification System: Run Guide

This guide shows how to start, use and stop the system. There are two ways to run it:

- **Option A: Docker** (one command, starts everything)
- **Option B: Without Docker** (two terminals; this is how it runs in a GitHub Codespace)

---

## Before you start

The model files must be in the `models/` folder (speaker embeddings, transcription and voice detection). See "Running offline" in `README.md`.

Check that these files are in the project root folder:
`requirements-backend.txt`, `requirements-frontend.txt`, `Dockerfile`, `docker-compose.yml`.

---

## Option A: Run with Docker

**Needs:** Docker Desktop installed and running (Docker Compose is included).

1. Open a terminal inside the project folder:

   ```bash
   cd path/to/speaker_id_system
   ```

2. Build and start both services:

   ```bash
   docker compose up --build
   ```

3. Wait until both the backend and the dashboard logs show that they are ready.

   - Backend API: http://localhost:8000 (API docs at http://localhost:8000/docs)
   - Dashboard: http://localhost:8501

4. Stop the system with `Ctrl + C`, or from another terminal:

   ```bash
   docker compose down
   ```

**Next time:** run `docker compose up`. Add `--build` only after you change code, a requirements file, or the Dockerfile.

---

## Option B: Run without Docker

**Needs:** Python 3.10 or newer.

1. Create a virtual environment and install the packages (first time only):

   ```bash
   python -m venv venv
   source venv/bin/activate          # Windows: venv\Scripts\activate

   pip install -r requirements-backend.txt
   pip install -r requirements-frontend.txt
   ```

2. **Terminal 1: start the backend** from the project folder:

   ```bash
   HF_HUB_OFFLINE=1 python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

   Wait for the message `Application startup complete`. The first start takes longer because the models are loading.

3. **Terminal 2: start the dashboard** and tell it where the backend is. The dashboard defaults to the Docker address, so this step is needed here:

   ```bash
   export API_URL=http://localhost:8000     # Windows (PowerShell): $env:API_URL="http://localhost:8000"
   streamlit run dashboard.py
   ```

4. Open the dashboard at http://localhost:8501.
   In a GitHub Codespace, open the **Ports** tab and click the link for port 8501.

5. Stop either service with `Ctrl + C` in its terminal.

---

## Using the dashboard

1. Check the sidebar. It should say **Backend Online**.
2. **Speaker Management:** enroll the speakers you want the system to recognise. Use short, clean recordings of 10 to 60 seconds.
3. **Process Audio:** upload a WAV or MP3 file (or record one), click **Process Audio**, and read the speaker summary, timeline, transcripts and playback.
4. **Naming unknown speakers:** open an `Unknown_N` entry and either rename it for this call only, or enroll it as a permanent speaker.
5. **Live Identification:** allow microphone access in your browser to identify the current speaker every 5 seconds.
6. **Intelligence Search:** search by speaker or file name, or upload a voice clip to find matching recordings.
7. **Logs & Exports:** see the history of processed calls. Downloads (JSON, transcript `.txt`, subtitles `.srt`) are on the Process Audio tab.

Processing runs on CPU and takes roughly 1.2 times the length of the recording, so a 2-minute file takes a little over 2 minutes. Wait for the spinner to finish.

Audio playback and the waveform are available only in the browser tab where you processed the file. If you look up an older Call ID, or refresh the page, you will see the results but not the audio.

---

## Troubleshooting

| Problem | What to check |
|---|---|
| Sidebar shows **Backend Offline** | The backend is not running, or the dashboard is pointing to the wrong address. Open `http://localhost:8000/health`; it should show `{"status":"ok"}`. Without Docker, set `API_URL=http://localhost:8000` before starting the dashboard. |
| First file is very slow | The models load on first use. Later files are faster. |
| Port already in use | Another copy is still running. Stop it, or run `docker compose down`. |
| Microphone does not work | Allow microphone access for the page in your browser. |
| Counts look higher than the number of voices | This can be normal. See "How speaker counts work" in `README.md`. |
| The system tries to reach the internet | Start with `HF_HUB_OFFLINE=1` and check that the folders in `models/` exist. With Docker, add `HF_HUB_OFFLINE: "1"` under `environment:` for the backend in `docker-compose.yml`. |