"""Download and extract the NASA C-MAPSS turbofan engine degradation dataset.

Source: NASA Prognostics Center of Excellence data repository
(A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation", PHM 2008).
"""

from __future__ import annotations

import hashlib
import logging
import zipfile
from pathlib import Path

import requests

from smart_maintenance.config import get_settings

logger = logging.getLogger(__name__)

CMAPSS_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
CMAPSS_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def sha256sum(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def expected_files() -> list[str]:
    return [f"{split}_{s}.txt" for s in SUBSETS for split in ("train", "test", "RUL")]


def is_downloaded(raw_dir: Path) -> bool:
    return all((raw_dir / name).exists() for name in expected_files())


def download_archive(dest: Path, url: str = CMAPSS_URL, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    return dest


def verify_archive(path: Path, expected_sha256: str = CMAPSS_SHA256) -> None:
    actual = sha256sum(path)
    if actual != expected_sha256:
        raise ValueError(f"Checksum mismatch for {path.name}: {actual} != {expected_sha256}")


def extract_archive(archive: Path, raw_dir: Path) -> list[Path]:
    """Extract only the text data files, flattening any folder structure."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(expected_files()) | {"readme.txt"}
    written: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = Path(member.filename).name
            if name in wanted:
                target = raw_dir / name
                target.write_bytes(zf.read(member))
                written.append(target)
    return written


def fetch_cmapss(raw_dir: Path | None = None, archive: Path | None = None, force: bool = False):
    """Ensure the C-MAPSS text files exist in ``raw_dir``; return the directory."""
    raw_dir = raw_dir or get_settings().raw_dir
    if is_downloaded(raw_dir) and not force:
        logger.info("C-MAPSS already present in %s", raw_dir)
        return raw_dir
    archive = archive or raw_dir / "CMAPSSData.zip"
    if not archive.exists() or force:
        download_archive(archive)
    verify_archive(archive)
    extract_archive(archive, raw_dir)
    missing = [n for n in expected_files() if not (raw_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"Archive did not contain: {missing}")
    return raw_dir
