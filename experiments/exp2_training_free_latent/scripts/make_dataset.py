from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exp2.data import generate

if __name__ == "__main__":
    generate(ROOT / "data")
