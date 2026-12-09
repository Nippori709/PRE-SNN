"""Evaluate adaptive streaming PRE-SNN with packed CPU CADE convolution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from presnn.cade import PackedCADE, progressive_cade_inference
from presnn.data import ManySigDataset
from presnn.models import build_model

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',choices=['id','cd','cr','crd'],required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--split',choices=['val','test'],default='test')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/manifest.json')
    parser.add_argument('--library',type=Path,default=ROOT/'build/libcade.so')
    parser.add_argument('--confidence',type=float,required=True)
    parser.add_argument('--max-packets',type=int)
    parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    cfg=json.loads((ROOT/'configs'/f'{args.protocol}.json').read_text())
    dataset=ManySigDataset(args.manifest,normalize=False)
    with np.load(ROOT/'splits'/args.protocol/'split.npz') as split:
        indices=split[args.split].copy()
    if args.max_packets is not None:
        if args.max_packets<1:parser.error('--max-packets must be positive')
        indices=indices[:args.max_packets]
    loader=DataLoader(Subset(dataset,indices.tolist()),batch_size=args.batch_size,num_workers=0)
    model=build_model(len(dataset.meta['tx_ids']),cfg['model'])
    ck_path=args.checkpoint or ROOT/'checkpoints'/args.protocol/f'seed_{args.seed}'/'stage2.pt'
    ck=torch.load(ck_path,map_location='cpu',weights_only=False)
    model.load_state_dict(ck.get('state_dict',ck.get('model',ck)))
    model.eval()
    native=PackedCADE(args.library)
    count=correct=steps_sum=0
    with torch.inference_mode():
        for batch in loader:
            output=progressive_cade_inference(model,batch['x'],native,args.confidence)
            predicted=output['logits'].argmax(-1)
            count+=len(predicted)
            correct+=int((predicted==batch['y']).sum())
            steps_sum+=int(output['exit_steps'].sum())
    if not count:raise ValueError('Empty evaluation split')
    print(json.dumps({'protocol':args.protocol,'packets':count,
                      'accuracy':correct/count,'mean_observation_steps':steps_sum/count,
                      'rf_sample_reduction':1-(steps_sum/count)/model.steps},indent=2))


if __name__=='__main__':main()
