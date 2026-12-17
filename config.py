"""
Central configuration for the Speaker Identification System.
Change values here instead of modifying multiple files.
"""

class Config:
    # -----------------------------
    # Model Configuration
    # -----------------------------
    MODEL_VERSION = "v2"

    VAD_BACKEND = "silero"
    DIARIZER_BACKEND = "clustering"
    EMBEDDER_BACKEND = "ecapa"
    VECTOR_STORE_BACKEND = "faiss"

    # -----------------------------
    # Matching
    # -----------------------------
    SIMILARITY_THRESHOLD = 0.65

    # -----------------------------
    # Audio
    # -----------------------------
    SAMPLE_RATE = 16000

    # -----------------------------
    # API
    # -----------------------------
    API_TITLE = "Speaker Identification API"

    # -----------------------------
    # Logging
    # -----------------------------
    LOG_LEVEL = "INFO"

    # -----------------------------
    # Development / Production
    # -----------------------------
    DEBUG = True