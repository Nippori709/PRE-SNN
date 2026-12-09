"""Export progressive RF logits and spiking activity for risk calibration."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from presnn.data import ManySigDataset
from presnn.models import build_model

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',choices=['id','cd','cr','crd'],required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--split',choices=['val','test'],required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/manifest.json')
    parser.add_argument('--strict-online',action='store_true',help='Do not apply full-packet RMS normalization')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-packets',type=int,help='Optional subset size for execution verification')
    args=parser.parse_args()
    cfg=__import__('json').loads((ROOT/'configs'/f'{args.protocol}.json').read_text())
    dataset=ManySigDataset(args.manifest,normalize=not args.strict_online)
    with np.load(ROOT/'splits'/args.protocol/'split.npz') as x:
        ids=x[args.split].copy()
    if args.max_packets is not None:
        if args.max_packets <= 0:parser.error("--max-packets must be positive")
        ids=ids[:args.max_packets]
    model=build_model(len(dataset.meta['tx_ids']),cfg['model']).to(args.device)
    checkpoint=args.checkpoint or ROOT/'checkpoints'/args.protocol/f'seed_{args.seed}'/'stage2.pt'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(ck.get('state_dict',ck.get('model',ck)))
    model.eval()
    zs,rs,ys=[],[],[]
    with torch.inference_mode():
        for batch in DataLoader(Subset(dataset,ids.tolist()),batch_size=args.batch_size,num_workers=0):
            logits,aux=model(batch['x'].to(args.device))
            zs.append(logits.cpu().numpy().astype(np.float32))
            rs.append(aux['rates'].cpu().numpy().astype(np.float32))
            ys.append(batch['y'].numpy())
    profile=model.operation_profile()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,
        logits=np.concatenate(zs),rates=np.concatenate(rs),labels=np.concatenate(ys),
        input_macs=np.asarray(profile['input_macs']),
        event_macs=np.asarray(profile['event_macs']),
        dataset_indices=ids)
    print(args.output)


if __name__=='__main__':
    main()
