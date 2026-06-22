"""Central path configuration. Override the base directory with the THESIS_DATA_DIR env var
(defaults to ./data, relative to the repo root) instead of hardcoding a Google Drive path."""
import os

BASE_DIR = os.environ.get("THESIS_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))

RAW_DATA_PATH = os.path.join(BASE_DIR, "raw")
TRAIN_RAW_PATH = os.path.join(RAW_DATA_PATH, "train", "algebra")
TEST_RAW_PATH = os.path.join(RAW_DATA_PATH, "test", "algebra")

PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "processed")
CLEANED_DATA_PATH = os.path.join(BASE_DIR, "cleaned")

MODELS_PATH = os.path.join(BASE_DIR, "models")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings")
GRAPHS_PATH = os.path.join(BASE_DIR, "..", "reports", "comparison_graphs")
FAISS_INDEX_PATH = os.path.join(MODELS_PATH, "faiss_index.bin")

TRAIN_CSV = os.path.join(PROCESSED_DATA_PATH, "train_algebra.csv")
TEST_CSV = os.path.join(PROCESSED_DATA_PATH, "test_algebra.csv")

LEVEL_MAP = {"Level 1": 1, "Level 2": 2, "Level 3": 3, "Level 4": 4, "Level 5": 5}


def ensure_dirs():
    for path in [RAW_DATA_PATH, TRAIN_RAW_PATH, TEST_RAW_PATH, PROCESSED_DATA_PATH,
                 CLEANED_DATA_PATH, MODELS_PATH, EMBEDDINGS_PATH, GRAPHS_PATH]:
        os.makedirs(path, exist_ok=True)
