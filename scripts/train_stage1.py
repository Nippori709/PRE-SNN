"""Train the PRE-SNN progressive-evidence backbone (Stage I)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from presnn.data import ManySigDataset, load_or_create_split, make_loaders
from presnn.engine import Trainer
from presnn.models import build_model
from presnn.utils import set_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = ('id', 'cd', 'cr', 'crd')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=PROTOCOLS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/manifest.json')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    cfg = json.loads((ROOT/'configs'/f'{args.protocol}.json').read_text())
    cfg['experiment']['seed'] = args.seed
    cfg['experiment']['device'] = args.device
    cfg['data']['manifest'] = str(args.manifest.expanduser().resolve())
    set_seed(args.seed, bool(cfg['experiment'].get('deterministic', False)))
    dataset = ManySigDataset(args.manifest, normalize=cfg['data'].get('normalize', True))
    run_dir = ROOT/'runs'/args.protocol/f'seed_{args.seed}'/'stage1'
    run_dir.mkdir(parents=True, exist_ok=True)
    split = load_or_create_split(dataset, cfg['split'], run_dir, int(cfg['split']['seed']))
    loaders = make_loaders(dataset, split, cfg['data'])
    model = build_model(len(dataset.meta['tx_ids']), cfg['model']).to(args.device)
    trainer = Trainer(model, cfg['training'], torch.device(args.device), run_dir)
    best = trainer.fit(loaders['train'], loaders['val'])
    target = ROOT/'checkpoints'/args.protocol/f'seed_{args.seed}'/'stage1.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    (run_dir/'config.json').write_text(json.dumps(cfg,indent=2))
    print('Stage I checkpoint:', target)


if __name__ == '__main__':
    main()
