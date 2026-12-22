"""Network-free checks for the bounded public pilot downloader."""

import hashlib
import json

import pytest
import requests

from scripts.acquire_dataset import Downloader, ROOT, candidates


def test_reviewed_media_are_pinned_and_unique():
    cfg = json.loads((ROOT / "configs/dataset_sources.json").read_text(encoding="utf8"))
    sources = list(candidates(cfg))
    urls = [url for url, _ in sources if url]
    assert len(urls) == len(set(urls))
    assert set(urls) == set(cfg["sha256"])
    assert all(len(bytes.fromhex(h)) == 32 for h in cfg["sha256"].values())
    assert all(row["recording_group"] and row["source_url"] and row["license"] for _, row in sources)


def test_retry_cache_and_transfer_limits(tmp_path, monkeypatch):
    (tmp_path / "pilot/media").mkdir(parents=True)
    url = "https://raw.githubusercontent.com/example.wav"
    pins = {url: hashlib.sha256(b"abc").hexdigest()}
    downloader = Downloader(tmp_path, 3, 3, pins)
    calls = []

    class Response:
        headers = {}
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, size):
            yield b"abc"

    def fetch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise requests.Timeout()
        return Response()

    monkeypatch.setattr("requests.get", fetch)
    monkeypatch.setattr("scripts.acquire_dataset.time.sleep", lambda _: None)
    row, result = downloader.fetch((url, {}))
    assert result == "downloaded" and row["sha256"] == pins[url]
    assert downloader.fetch((url, {}))[1] == "cached"
    assert len(calls) == 2
    assert downloader.fetch((url + "2", {}))[0] is None
    (tmp_path / row["relative_path"]).write_bytes(b"xyz")
    assert downloader.fetch((url, {}))[0] is None
    with pytest.raises(ValueError):
        downloader.fetch(("https://example.invalid/file", {}))
