from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes.pilot import router
from backend.engines.discovery_experiments import mix, recognize
from backend.engines.representations import train, split_audio, unit, reload_model, visual


def test_reference_only_training_roundtrip(tmp_path):
    torch.set_num_threads(1)
    rows = [SimpleNamespace(sample_id=str(i), sha256=str(i), recording_group=str(i//2),
                            modality="audio", split="reference" if i<10 else "test")
            for i in range(12)]
    x = np.sin(np.arange(16000, dtype=np.float32)*.15)
    def read(s):
        assert s.split == "reference"
        return x
    a,b = split_audio(rows)
    assert not {s.recording_group for s in a} & {s.recording_group for s in b}
    path = tmp_path/"mel.pt"
    model, score = train(rows, read, path, 1)
    assert score["validation_recordings"] == 2
    assert model.vector(x).shape == (128,)
    assert model.vector(x) @ reload_model(path).vector(x) == pytest.approx(1)
    with pytest.raises(ValueError):
        model.vector(x*0)
    with pytest.raises(ValueError):
        unit(x*0)
    with pytest.raises(FileNotFoundError):
        reload_model(tmp_path/"missing.pt")
    rows[-1].sha256 = rows[0].sha256
    with pytest.raises(ValueError):
        split_audio(rows)


def test_quality_controls(tmp_path):
    p = tmp_path/"bad.jpg"
    p.write_bytes(b"broken")
    with pytest.raises(OSError):
        visual(None,p)
    x = np.full(100, .1)
    assert mix(x,x,20).mean() == pytest.approx(.11)
    with pytest.raises(ValueError):
        mix(x,x*0,10)
    item = dict(kind="image", detection=dict(confidence=.05,label="zebra"))
    hits = [dict(label="impala",score=.2)]
    assert recognize(item,hits,["impala"],.65)[0] == "insufficient_evidence"
    item.update(species=dict(score=.95,detection=.8,conflict=False,taxon="plains zebra"))
    assert recognize(item,hits,["impala"],.65)[0] == "potentially_unfamiliar_biology"


def test_prepared_lab():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    if not client.get("/representation-status").json()["ready"]:
        pytest.skip("Private discovery pilot not prepared")
    training = client.get("/evaluation").json()["training"]
    assert not set(training["training_ids"]) & set(training["validation_ids"])
    assert len(client.get("/robustness").json()["summary"]) == 6
    for kind, name in [("audio","acoustic"), ("image","visual")]:
        catalog = client.get("/clusters",params={"kind":kind}).json()
        points = catalog["points"]
        assert len(set(p["id"] for p in points)) == len(points)
        assert sum(g["size"] for g in catalog["groups"]) == len(points)
        if kind=="audio":
            ref = {p["id"] for p in points if p["split"]=="reference"}
            assert set(training["training_ids"]+training["validation_ids"]) == ref
        key = points[0]["id"]
        out = client.post("/"+name+"-similarity",json={"sample_id":key}).json()
        assert len(out["nearest"]) == 3
        assert all(h["id"] in catalog["references"] and h["id"] != key for h in out["nearest"])
        assert client.get("/pilot-media/"+key).status_code == 200
        if kind=="audio":
            assert len(out["mel"])==64 and len(out["masked"])==3
    assert client.get("/pilot-media/nope").status_code == 404


def test_method_bridge_requires_shared_ecological_context():
    from backend.engines.research_index import ResearchIndex
    from backend.schemas.research import Example
    ex = Example(record_id="eco-1234567890abcdef", category="occupancy", priority="medium",
                 tags=["effort"], actions=["field", "bias"])
    index = ResearchIndex.build([(ex, "survey occupancy monitoring effort")])
    assert not index.search("survey", "potential_local_loss", 3, .12)
    assert not index.search("survey occupancy monitoring effort", "known_species", 3, .12)
    assert not index.search("SITE-113 SP07", "potential_local_loss", 3, .12)
    hits = index.search("survey occupancy monitoring effort", "potential_local_loss", 3, .12,
                        {"effort"}, allow_field=False)
    assert len(hits)==1 and len(hits[0].methods)==1 and "occupancy" in hits[0].methods[0]
