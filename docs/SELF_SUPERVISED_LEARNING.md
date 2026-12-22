# Masked acoustic reconstruction

From the repository root with the private pilot and local weights restored, run

```powershell
.\.venv\Scripts\python.exe scripts\prepare_discovery_intelligence.py --threads 2 --epochs 12
.\.venv\Scripts\python.exe scripts\prepare_discovery_intelligence.py --reuse
```

The second command reloads the checkpoint and cached pilot features and runs inference on the controlled mixtures. Both commands need the installed SpeciesNet worker environment. Keep outputs/discovery_v2 private. Rebuild without --reuse after changes to weights or preprocessing.

The pilot audio partition has 20 reference recordings. GroupShuffleSplit with seed 602 holds out four complete source groups before feature extraction. Neither calibration nor test contributes training targets. Source hashes must be distinct. The model uses no labels. Mono audio at 16 kHz is capped at 30 seconds. The 512-point Fourier transform advances 160 samples. We scale 64 Mel bands from -80 to +40 dB into [0,1]. Patches span 64 frames and advance 32. The learning target is the clean patch. The input adds Gaussian perturbations and a per-patch offset, masking eight frequency bands and twelve time steps. Three stride-two convolution blocks and three transposed convolutions learn reconstruction with Adam and mean squared error. Validation uses a fixed mask realization.

The [training history](../evaluation/results/discovery_training.json) records 16 training recordings, 255 patches, 4 validation recordings and 62 validation patches. Epoch 12 MSE was 0.005464 training and 0.003829 validation. CPU optimization and validation took 2.81 s with two Torch threads, excluding audio processing and startup. The checkpoint round trip checks encoder tensors. Pooling the last 32 channels to 2 by 2 and averaging across patches produces a normalized 128-dimensional vector.

Overlapping patches are correlated. The small validation sample and reconstruction objective cannot demonstrate species discrimination. High cosine stability can conceal poor separation. See [noise controls](ROBUSTNESS_EVALUATION.md).

For standalone CPU inference after preparation, the following selects a local recording, emits the 128 values and retrieves three references while excluding a byte-identical recording.

```powershell
$clip = (Get-ChildItem datasets/pilot/media -Filter *.wav | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe scripts/embed_acoustic.py $clip
```
