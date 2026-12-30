import zipfile

import pytest

from smart_maintenance.data import download


def _make_archive(path, names):
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            zf.writestr(f"CMAPSSData/{name}", "1 1 0.0\n")


def test_expected_files_cover_all_subsets():
    files = download.expected_files()
    assert len(files) == 12
    assert "train_FD001.txt" in files and "RUL_FD004.txt" in files


def test_verify_archive_rejects_bad_checksum(tmp_path):
    archive = tmp_path / "a.zip"
    archive.write_bytes(b"not the dataset")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download.verify_archive(archive)


def test_extract_flattens_and_filters(tmp_path):
    archive = tmp_path / "a.zip"
    _make_archive(archive, [*download.expected_files(), "Damage Propagation Modeling.pdf"])
    written = download.extract_archive(archive, tmp_path / "raw")
    names = {p.name for p in written}
    assert names == set(download.expected_files())
    assert download.is_downloaded(tmp_path / "raw")


def test_fetch_uses_local_archive(tmp_path, monkeypatch):
    archive = tmp_path / "a.zip"
    _make_archive(archive, download.expected_files())
    monkeypatch.setattr(download, "verify_archive", lambda p: None)
    raw = download.fetch_cmapss(raw_dir=tmp_path / "raw", archive=archive)
    assert download.is_downloaded(raw)
