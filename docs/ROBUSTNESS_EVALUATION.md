# Reference audio controls

[Individual trials](../evaluation/results/discovery_robustness.json) compare three biological sources with one recording each of rain, wind and sea waves. Noise repeats or truncates to the input length. RMS scaling sets the requested SNR before joint peak limiting. The 27 mixtures are synthetic augmentations of six reference recordings. No source or mixture crosses a frozen partition. The binary cosine nearest-neighbor pool excludes all six source files. The encoder may have seen some sources during representation training. This is a development stress test.

| SNR | YAMNet mean clean cosine | Changed decisions | Masked Mel cosine | Changed decisions |
|---|---:|---:|---:|---:|
| 20 dB | .9904 | 0/9 | .9983 | 1/9 |
| 10 dB | .9545 | 1/9 | .9909 | 3/9 |
| 0 dB | .8241 | 3/9 | .9712 | 8/9 |

Both representations chose biology for 3/3 clean and 3/3 reduced-quality signals (amplitude steps of 1/32). Noise-only biological false positives were 0/3 for YAMNet and 1/3 for Masked Mel. Silence abstained before inference. Mean novelty shift at 0 dB was -0.0186 and -0.00565 respectively, using one minus maximum reference cosine. The small shifts despite decision flips illustrate why similarity alone cannot establish biological stability. Additional devices, habitats, callers and independent sessions are needed.
