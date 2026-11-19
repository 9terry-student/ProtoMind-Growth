"""Generate the compatibility master plan from the canonical research constitution."""

import argparse
from pathlib import Path


DOCS = Path(__file__).resolve().parents[1] / "docs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check without changing either document")
    args = parser.parse_args()
    source = (DOCS / "RESEARCH_CONSTITUTION.md").read_bytes()
    mirror = DOCS / "PROTOMIND_LONG_TERM_MASTER_PLAN.md"
    if not args.check:
        mirror.write_bytes(source)
    elif not mirror.is_file() or mirror.read_bytes() != source:
        print("Master plan drift. Regenerate with python -B tools/sync_research_constitution.py")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
