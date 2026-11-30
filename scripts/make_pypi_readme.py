"""Write ``README.pypi.md``: the README the PyPI page shows.

GitHub shows ``README.md``; ``pyproject.toml`` points the package ``readme`` at this generated
copy, the same text and images, without the section links at the top. PyPI's heading anchors
are not the ones GitHub uses, so in-page links (``](#tuning)``) point at the README on GitHub
instead. Run it after editing ``README.md``; ``--check`` exits 1 when the committed copy is stale.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = "https://raw.githubusercontent.com/RajChaudhary01/EASI/main/"
# README.md uses relative image paths (they render on GitHub);
# PyPI needs absolute URLs
IMAGE = re.compile(r"\]\((docs/[^)\s]+\.(?:svg|jpg|png|webp|gif))\)")
NAV = re.compile(r"<!-- nav:start -->\n.*?<!-- nav:end -->\n\n", re.DOTALL)
REPO = "https://github.com/RajChaudhary01/EASI"
SECTION = re.compile(r"\]\((#[^)\s]+)\)")
SOURCE = ROOT / "README.md"
TARGET = ROOT / "README.pypi.md"


def build() -> str:
    text = NAV.sub("", SOURCE.read_text(encoding="utf-8"))
    text = IMAGE.sub(lambda m: f"]({RAW}{m.group(1)})", text)
    return SECTION.sub(lambda m: f"]({REPO}{m.group(1)})", text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 1 if README.pypi.md is stale")
    args = parser.parse_args()
    text = build()
    if args.check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET.name} is stale: run scripts/make_pypi_readme.py")
            return 1
        return 0
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
