"""Local representation models. Keep the three embedding spaces independent."""
import time
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit

RATE = 16000
SEED = 602


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x)
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError("Missing or invalid signal")
    return x / n


def waveform(path):
    x, _ = librosa.load(path, sr=RATE, mono=True, duration=30)
    if len(x) < 512 or not np.isfinite(x).all():
        raise ValueError("Invalid audio")
    return x


def mel(x):
    power = librosa.feature.melspectrogram(y=x, sr=RATE, n_fft=512, hop_length=160, n_mels=64)
    return np.clip((librosa.power_to_db(power, ref=1., top_db=None) + 80) / 120, 0, 1)


def patches(x):
    m = mel(x)
    m = np.pad(m, ((0, 0), (0, max(0, 64-m.shape[1]))))
    return torch.tensor(np.stack([m[:, i:i+64] for i in range(0, m.shape[1]-63, 32)]),
                        dtype=torch.float32).unsqueeze(1)


class MaskedMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 8, 4, 2, 1), nn.ReLU(),
                                     nn.Conv2d(8, 16, 4, 2, 1), nn.ReLU(),
                                     nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose2d(8, 1, 4, 2, 1), nn.Sigmoid())

    @torch.no_grad()
    def vector(self, x):
        if np.max(np.abs(x)) < 1e-6:
            raise ValueError("Silence")
        return unit(nn.functional.adaptive_avg_pool2d(self.encoder(patches(x)), 2).mean(0).flatten().numpy())


def corrupt(x):
    noisy = x + .02 * torch.randn_like(x) + .025 * torch.randn(len(x), 1, 1, 1)
    for row in noisy:
        a, b = torch.randint(0, 53, (2,))
        row[:, a:a+8] = 0
        row[:, :, b:b+12] = 0
    return noisy.clamp(0, 1)


def split_audio(rows):
    refs = [s for s in rows if s.split == "reference" and s.modality == "audio"]
    other = [s for s in rows if s.split != "reference" and s.modality == "audio"]
    groups = [s.recording_group or s.sha256 for s in refs]
    if (set(groups).intersection(s.recording_group or s.sha256 for s in other)
            or len({s.sha256 for s in refs+other}) != len(refs+other)):
        raise ValueError("Recording overlap")
    a, b = next(GroupShuffleSplit(1, test_size=.2, random_state=SEED).split(refs, groups=groups))
    return [refs[i] for i in a], [refs[i] for i in b]


def reload_model(path: Path):
    return _load_checkpoint(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _load_checkpoint(path, stamp):
    model = MaskedMel()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def train(rows, read, path, epochs):
    torch.manual_seed(SEED)
    a, b = split_audio(rows)
    x, y = [torch.cat([patches(read(s)) for s in group]) for group in (a, b)]
    model = MaskedMel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    valid = corrupt(y)
    history = []
    start = time.perf_counter()
    for _ in range(epochs):
        total = 0.
        for batch in x[torch.randperm(len(x))].split(24):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model.decoder(model.encoder(corrupt(batch))), batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        with torch.no_grad():
            error = nn.functional.mse_loss(model.decoder(model.encoder(valid)), y).item()
        history.append(dict(train=total/len(x), validation=error))
    duration = time.perf_counter()-start
    torch.save(model.state_dict(), path)
    loaded = reload_model(path)
    torch.testing.assert_close(model.encoder(y), loaded.encoder(y))
    return loaded, dict(training_recordings=len(a), validation_recordings=len(b),
                        training_patches=len(x), validation_patches=len(y), seed=SEED,
                        epochs=epochs, cpu_seconds=duration, dimensions=128, mse=history,
                        training_ids=[s.sample_id for s in a], validation_ids=[s.sample_id for s in b])


def visual(model, path):
    from PIL import Image
    with Image.open(path) as f:
        img = f.convert("RGB")
    opts = dict(device="cpu", imgsz=416, verbose=False)
    result = model.predict(img, **opts)[0]
    animals = [box for box in result.boxes if 14 <= int(box.cls.item()) <= 23]
    details = dict(label=None, confidence=None, box=None)
    if animals:
        box = max(animals, key=lambda b: b.conf.item())
        xy = [int(v) for v in box.xyxy[0].tolist()]
        if min(xy[2]-xy[0], xy[3]-xy[1]) >= 16:
            img = img.crop(xy)
            details.update(label=result.names[int(box.cls.item())], confidence=box.conf.item(), box=xy)
    feature = model.embed(img, embed=[9], **opts)[0]
    return unit(feature.detach().cpu().numpy().flatten()), details
