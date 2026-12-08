# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA = os.getenv("DATASETURL")

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "saved_models"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS_FILE = BASE_DIR / "weights.json"

MODEL_PATHS = {
    "sender": SAVE_DIR / "sender_model.keras",
    "subject": SAVE_DIR / "subject_model.keras",
    "body": SAVE_DIR / "body_model.keras",
    "urls": SAVE_DIR / "urls_model.keras",
    "ensemble": SAVE_DIR / "phishing_ensemble.keras",
    "singular": SAVE_DIR / "singulartest_model.keras",
}

DEFAULT_MODEL_WEIGHTS = {
        "sender": 0.20,
        "subject": 0.25,
        "body": 0.55,
        "urls": 0.00,
}