from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

HORIZONS = list(range(9, 120, 10))
WINDOWS = [5, 15, 30, 60, 180, 360, 720, 1380]
FEE = 0.001
SEED = 42
