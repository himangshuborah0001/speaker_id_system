---

### 📄 `RUN.md`

```markdown
# Speaker Identification System — Run Guide

## Prerequisites

- Docker Desktop installed and running
- Docker Compose (included with Docker Desktop)

---

## 1. Project Directory

Ensure you are in the root directory of the project:

```bash
cd path/to/speaker_id_system
Verify that requirements-backend.txt, requirements-frontend.txt, Dockerfile, and docker-compose.yml are present in the root folder.

2. Open Terminal
Open Command Prompt, PowerShell, or your terminal inside the project folder.

3. Build and Start the System
Run the following command to build the multi-stage Docker targets and start the containers:

Bash
docker compose up --build
Wait until both backend and frontend container logs indicate they are ready:

Backend API: http://localhost:8000

Dashboard UI: http://localhost:8501

4. Access the Dashboard
Open your web browser and navigate to:

Plaintext
http://localhost:8501
From here you can process audio files, monitor live audio streams, and manage enrolled speakers.

5. Stop the System
To stop the running system, press Ctrl + C in your terminal window, or run:

Bash
docker compose down
6. Restarting Later
For subsequent runs without code changes, simply execute:

Bash
docker compose up
7. Rebuilding
Only run --build when you modify code, update package files (requirements-backend.txt / requirements-frontend.txt), or change the Dockerfile:

Bash
docker compose up --build