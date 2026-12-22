"""Read-only upload boundary and real pilot checks."""
from hashlib import sha256
from io import BytesIO

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from backend.api.routes.pilot import router, pilot
from backend.core.config import get_settings
from backend.services.upload_discovery import decode, nearest
from fastapi import HTTPException


def test_malformed_and_undersize_images():
    for kind, name in [("audio","test.wav"), ("image","test.jpg"), ("audio","test.exe")]:
        with pytest.raises(HTTPException) as exc:
            decode(b"bad",name,kind)
        assert exc.value.status_code == 422
    buf = BytesIO()
    Image.new("RGB",(12,10)).save(buf,"PNG")
    with pytest.raises(HTTPException):
        decode(buf.getvalue(),"tiny.png","image")


def test_digest_exclusion_and_separate_space():
    catalog = {"same":{"digest":"query"},"other":{"digest":"different"}}
    matches = nearest(np.ones(1),{"same":"A","other":"B"},{"ssl_other":np.ones(1)},
                      catalog,"query","ssl_")
    assert matches == [dict(id="other",label="B",score=1.)]


def test_audio_duration_limit():
    buf=BytesIO()
    sf.write(buf,np.zeros(16000*31),16000,format="WAV")
    data,truncated=decode(buf.getvalue(),"long.wav","audio")
    assert len(data)==480000 and truncated


def test_local_upload_search_and_index_integrity():
    app=FastAPI()
    app.include_router(router)
    client=TestClient(app)
    if not client.get("/representation-status").json()["ready"]:
        pytest.skip("Local reference pilot required")
    path=pilot(get_settings())/"features.npz"
    before=sha256(path.read_bytes()).digest()
    files=client.get("/demo").json()
    for item in files[:2]:
        data=client.get("/pilot-media/"+item["id"]).content
        result=client.post("/query/"+item["kind"],files={"file":("new"+item["extension"],data)})
        assert result.status_code==200
        out=result.json()
        assert len(out["nearest"])==3
        assert all(h["id"]!=item["id"] for h in out["nearest"])
        if item["kind"]=="audio":
            assert len(out["masked"])==3 and len(out["mel"])==64 and out["events"]
        else:
            assert out["dimensions"]==256 and out["detection"]["box"]
    blank=BytesIO()
    sf.write(blank,np.zeros(16000),16000,format="WAV")
    silence=client.post("/query/audio",files={"file":("blank.wav",blank.getvalue())}).json()
    assert not silence["nearest"] and silence["warnings"]
    assert sha256(path.read_bytes()).digest()==before


def test_size_guard_and_missing_detector(monkeypatch, tmp_path):
    from backend.services.upload_discovery import detector, LIMITS
    with pytest.raises(FileNotFoundError):
        detector(tmp_path/"absent.pt")
    monkeypatch.setitem(LIMITS, "image", 0)
    app=FastAPI()
    app.include_router(router)
    assert TestClient(app).post("/query/image",files={"file":("large.png",b"x")}).status_code==413


def test_video_from_reference_frames(tmp_path):
    """Synthetic clip for checking transport and tracking, not an independent sighting."""
    import cv2
    from backend.api.routes.pilot import demo, source
    from backend.services.vision_service import VisionService
    settings=get_settings()
    if not (pilot(settings)/"catalog.json").exists() or not settings.yolo_model_path.is_file():
        pytest.skip("Local pilot and detection model required")
    sample=next(x for x in demo(settings) if x["kind"]=="image")
    _, path=source(settings,sample["id"])
    frame=cv2.resize(cv2.imread(str(path)),(640,480))
    clip=tmp_path/"frames.mp4"
    writer=cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*"mp4v"),5,(640,480))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(frame)
    writer.release()
    config=settings.model_copy(update={"video_frame_stride":1,"outputs_dir":tmp_path})
    out=VisionService(settings=config).analyze_video_file(clip,output_dir=tmp_path/"analysis")
    assert out.frames_processed==3
