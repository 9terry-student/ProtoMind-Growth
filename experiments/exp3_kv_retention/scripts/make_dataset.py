import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp3.data import generate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    manifest = generate(parser.parse_args().root)
    for split, stats in manifest["splits"].items():
        print(split, stats["count"], stats["flag_rates"], "L2-L4 distractor:", stats["distractor_L2_L4"])
