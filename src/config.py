"""Central configuration: paths, image size, class names and training defaults."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))

DATA_DIR = ROOT_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
UPLOAD_DIR = DATA_DIR / "uploads"          # new labelled images waiting for retraining
ARCHIVE_DIR = DATA_DIR / "archive"         # uploads already consumed by a retrain
SAMPLES_DIR = DATA_DIR / "samples"         # small committed set used for demos
INCOMING_DIR = DATA_DIR / "incoming"       # unseen patients kept aside to simulate new field data
RAW_DIR = DATA_DIR / "raw"                 # downloaded APTOS parquet file

MODELS_DIR = ROOT_DIR / "models"
MODEL_NAME = "retina_cnn"
MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.h5"
REGISTRY_PATH = MODELS_DIR / "model_registry.json"

REPORTS_DIR = ROOT_DIR / "reports"
STATS_PATH = REPORTS_DIR / "dataset_stats.json"
DB_PATH = Path(os.environ.get("DB_PATH", REPORTS_DIR / "pipeline.db"))

# APTOS 2019 Blindness Detection, 224x224 mirror (MIT licence, no login needed)
DATASET_URL = "https://huggingface.co/datasets/bumbledeep/aptos/resolve/main/data/train-00000-of-00001.parquet"

# Index 0 = negative class, index 1 = positive class. The model outputs P(DR).
# DR = any diabetic retinopathy (APTOS grade 1-4): the person should be referred to an eye specialist.
CLASS_NAMES = ["No_DR", "DR"]
IMG_SIZE = 160
CHANNELS = 3
SEED = 42

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3

# Retraining
RETRAIN_LEARNING_RATE = 2e-5   # 5x below the fine-tuning stage
RETRAIN_EPOCHS = 5
REPLAY_SAMPLES_PER_CLASS = 400    # old training images mixed in to avoid catastrophic forgetting
AUTO_RETRAIN_THRESHOLD = int(os.environ.get("AUTO_RETRAIN_THRESHOLD", 250))  # uploads that trigger retraining
PROMOTION_TOLERANCE = 0.01        # new model must not be worse than this on the test set

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
