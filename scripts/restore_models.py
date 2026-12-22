"""Verify staged official archives and restore only expected members, without network access."""

import hashlib
import re
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/phase2b"
INVENTORY = ROOT / "docs/MODEL_INVENTORY.md"


def verify(file, expected):
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {file.name}")


def install(target, data, sha):
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected bytes for {target.name}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
    verify(target, sha)
    print("Verified", target.name)


def main():
    inventory = INVENTORY.read_text(encoding="utf8")
    hashes = dict(re.findall(r"^\| `([^`]+)`[^\n]*?\| `([a-f0-9]{64})`", inventory, re.M))
    hashes["yolo11n.pt"] = re.search(r"SHA-256:\*\* `([a-f0-9]{64})`", inventory)[1]
    if len(hashes) != 12:
        raise ValueError("Expected 12 model inventory entries")
    models = ROOT / "models"
    for key, target in [
        ("yolo", models / "yolo11n.pt"),
        ("map", models / "yamnet/yamnet_class_map.csv"),
        ("md", models / "speciesnet/https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt"),
    ]:
        install(target, (STAGE / key).read_bytes(), hashes.pop(target.name))
    for key, folder, checksum in [
        ("sn", "speciesnet", "d15d070113a03d548ebd1531fd7ca88268bdb0ba00323cfa904902a2f167b6ae"),
        ("yam", "yamnet", "be65f33dc14caf40e2044c71ebb2633d04deb059b6916eaa06a408e1070b018c"),
    ]:
        verify(STAGE / key, checksum)
        with tarfile.open(STAGE / key) as archive:
            for member in archive:
                name = "yamnet.tflite" if member.name == "1.tflite" else Path(member.name).name
                if member.isfile() and name in hashes:
                    install(models / folder / name, archive.extractfile(member).read(), hashes.pop(name))
    archive_path = STAGE / "birdzip"
    verify(archive_path, "31377e128d86fe7b65fa91b206b8804bad1cd934e624bbe6e7c1788170c95e57")
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if name in hashes:
                install(models / "birdnet" / name, archive.read(member), hashes.pop(name))
    if hashes:
        raise ValueError(f"Missing files: {sorted(hashes)}")


if __name__ == "__main__":
    main()
