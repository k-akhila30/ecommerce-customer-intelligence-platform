"""Download the UCI Online Retail II dataset into data/raw/ (not committed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_intelligence.data import download_dataset  # noqa: E402

if __name__ == "__main__":
    print(download_dataset())
