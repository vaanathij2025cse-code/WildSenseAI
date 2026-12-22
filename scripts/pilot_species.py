"""Optional local SpeciesNet cache for non-reference image queries."""
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", YOLO_OFFLINE="true",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
from backend.engines.speciesnet_worker import _load_model, _predict_one


def main():
    base = root / "outputs/discovery_v2"
    catalog = json.loads((base / "catalog.json").read_text())
    model = None
    for key, item in catalog.items():
        if item["kind"] != "image" or item["split"] == "reference":
            continue
        target = base / (item["digest"]+".json")
        if target.is_file():
            continue
        if model is None:
            model, _ = _load_model(root / "models/speciesnet", "cpu")
        path = (root / "datasets" / item["path"]).resolve()
        path.relative_to((root / "datasets/pilot/media").resolve())
        pred = _predict_one(model, {"filepath": str(path)})["result"]["predictions"][0]
        pred.pop("filepath", None)
        target.write_text(json.dumps(pred))
        print(key[:8], pred.get("prediction"), flush=True)


if __name__ == "__main__":
    main()
