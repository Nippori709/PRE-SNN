# RF dataset preparation

This repository intentionally omits third-party raw WiSig/ManySig waveform data. Obtain the dataset from its authorized distributor, and prepare the expected normalized I/Q blocks using `scripts/prepare_data.py`.

`manifest.json` describes the 256-sample packet blocks expected by the loader. Place the `.npy` block files under `data/blocks/` so that every manifest relative path resolves. The fixed `splits/{id,cd,cr,crd}/split.npz` indices are included to reproduce the four published receiver/day protocols.

Use `normalize=True` for Stage I/Stage II main training; use `normalize=False` for strict-online risk analysis, so a complete packet is never used to determine an earlier prefix's normalization.

For the original waveform pickle format, use the packaged converter, setting the equalized view and block limit consistently with the supplied manifest:

```bash
python -m scripts.prepare_data --input /path/to/ManySig.pkl --output data --equalized 1 --max-per-block 1000 --force
```

Run commands from the repository root. Dataset redistribution and access rights remain with the dataset provider.
