"""Locate the verified, locally assembled engine."""
from pathlib import Path
import hashlib
import os

HERE = Path(__file__).resolve().parent
APP = Path(os.environ["REHOP_ENGINE"]).resolve(strict=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)
