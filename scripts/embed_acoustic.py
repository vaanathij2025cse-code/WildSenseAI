"""Infer a single masked Mel embedding against the prepared reference library."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
import torch
from backend.engines.representations import reload_model, waveform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = root / "outputs/discovery_v2"
    model = reload_model(base / "masked-mel-v1.pt")
    z = model.vector(waveform(args.recording))
    import hashlib
    with args.recording.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    items = json.loads((base / "catalog.json").read_bytes())
    with np.load(base / "features.npz", allow_pickle=False) as features:
        hits = sorted([(float(z @ features["ssl_"+k]), k) for k, v in items.items()
                       if v["kind"] == "audio" and v["split"] == "reference" and v["digest"] != digest],
                      reverse=True)
    print(json.dumps(dict(dimensions=len(z), top_three=hits[:3], embedding=z.tolist())))


if __name__ == "__main__":
    main()
