"""Locate the project root regardless of where the package is installed."""
from pathlib import Path


def project_root() -> Path:
    """Walk up from this file until a directory containing the data folder is found."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        for candidate in ("data/raw", "data_raw"):
            if (parent / candidate).is_dir():
                return parent
    return here.parents[1]


ROOT = project_root()
RAW_DIR = ROOT / "data" / "raw" if (ROOT / "data" / "raw").is_dir() else ROOT / "data_raw"
RESULTS = ROOT / "results"
