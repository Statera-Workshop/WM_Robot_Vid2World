# WM_Robot_Vid2World

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `prediction.world_dynamics` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | LIBERO-Spatial demonstrations at 64 x 64 |
| Verdict | **pass** - converged, better than the present frame repeated |
| Metric | val PSNR of 8 future frames (dB) = **27.0418** (reference: chance / trivial baseline = 22.6854) |
| Training loss, first 10 % → last 10 % | 0.27494 → 0.02374 |
| Compute | 0.209 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

Vid2World (Huang et al. 2025): video diffusion model made causal, own noise level per frame, frame-wise action guidance, autoregressive roll-out; present frame repeated 22.69 dB, tokenizer alone 40.05 dB; 14.4 M parameters, 20000 steps, batch 32, 41391 train windows, 320 val windows; peak VRAM 5.4 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/rob4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/rob4.py --model vid2world
python - <<'EOF'
import json; print(json.load(open("runs/rob4_vid2world/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
