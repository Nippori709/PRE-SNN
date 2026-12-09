# PRE-SNN

Reference implementation accompanying **How Much Signal Is Enough? Adaptive Observation and Inference for RF Fingerprinting**.

PRE-SNN performs progressive specific emitter identification (SEI) from growing RF prefixes. Stage I trains a spiking network with late-ramp timestep supervision, Soft-Halting, and decision-head gradient routing. Stage II refines early predictions using innovation-adaptive temporal smoothing (IATS) during training while keeping the feature backbone fixed. A risk-calibrated stopping rule bounds harmful early exits, and Cache-Aware Delta Execution (CADE) reuses historical convolutional preactivations.

## Repository contents

- `presnn/`: neural network, losses, training utilities, progressive inference and risk calibration.
- `scripts/train_stage1.py`: Stage I training of the backbone.
- `scripts/train_stage2.py`: IATS head refinement using a frozen backbone.
- `scripts/export_scores.py` and `scripts/calibrate_stopping.py`: obtain incremental predictions and calibrate harmful early-exit risk.
- `cpp/cade.cpp`: bit-packed CADE and its matched activation-sparse arithmetic reference.
- `scripts/build_cade.py` and `scripts/evaluate_cade.py`: build and exercise adaptive CPU streaming execution.
- `tests/`: no-dataset functional and numerical checks.
- `configs/`, `splits/` and `data/manifest.json`: final configurations, fixed split indices and waveform-block manifest.

## Setup

Use Python 3.9+ and a compatible CPU or CUDA PyTorch installation:

```bash
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
```

The waveform `.npy` blocks are not redistributed. See [`data/README.md`](data/README.md) for the dataset directory layout.

## Train

```bash
python -m scripts.train_stage1 --protocol id --seed 42
python -m scripts.train_stage2 id 42
```

For `id`, `cd`, `cr`, and `crd`, repeat with the desired training seed. The Stage I checkpoint is written to `checkpoints/<protocol>/seed_<seed>/stage1.pt`; Stage II writes `stage2.pt` in the same directory. IATS uses future *training-time* score changes to form its supervision; future RF blocks are not used online.

## Calibrate harmful early-exit risk

```bash
python -m scripts.export_scores --protocol id --seed 42 --split test --strict-online --output runs/id_scores.npz
python -m scripts.calibrate_stopping --scores runs/id_scores.npz --risk-budget 0.01 --miscoverage 0.05 --output runs/id_calibration.json
```

The calibration loss is **harmful early exit**: a stopped decision is incorrect but the full-horizon prediction would be correct. A predetermined threshold grid is tested with one-sided Clopper--Pearson bounds and a Bonferroni adjustment. Among certified thresholds, choose minimum mean simulated inference operations. The 2.0 threshold always runs the full horizon and is an exact zero-risk fallback.

By default, the command deterministically divides the supplied scores into disjoint calibration/evaluation subsets. Supply `--calibration-indices` and `--evaluation-indices` for externally specified subsets. Reported results use disjoint calibration/audit subdivisions of previously collected WiSig samples.

## Cache-aware delta execution

```bash
python -m scripts.build_cade
python -m pytest -q tests/test_cade.py tests/test_streaming_cade.py
python -m scripts.evaluate_cade --protocol id --seed 42 --confidence 0.95
```

The compact native kernel caches prior pooled activations and deep convolution preactivations, encoding signed changes using bit masks and updating only affected outputs. GroupNorm, LIF and pooling remain active during neural updates. The paired activation-sparse reference is included solely for an equivalent arithmetic comparison.

The PyTorch model offers a dense-prefix reference path. The native CADE stream uses only newly arrived RF blocks and skips later updates for packets that have stopped. The paper reports operation counts, not hardware energy or GPU timing.

## License and data

See `LICENSE` and [`data/README.md`](data/README.md). Third-party waveform data and pretrained checkpoints are not included. 
