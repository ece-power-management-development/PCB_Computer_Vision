#!/usr/bin/env python3
"""Command-line entry point for PCB inspection."""
import argparse
import sys
import torch
from src.pipeline import train,evaluate,predict
from src.demo import run_demo
from src.dataset_utils import split_entries
from src.real_demo import audit_data, gallery, run_real


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--threads',type=int,default=4,help='PyTorch CPU thread limit (before subcommand)'); sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',required=True); t.add_argument('--out',required=True); t.add_argument('--model',choices=['baseline','regularized','unet'],default='regularized'); t.add_argument('--epochs',type=int,default=20); t.add_argument('--batch',type=int,default=8); t.add_argument('--size',type=int,default=224); t.add_argument('--seed',type=int,default=42); t.add_argument('--val-fraction',type=float,default=.2); t.add_argument('--device',default='auto'); t.add_argument('--workers',type=int,default=0); t.add_argument('--pretrained',action='store_true'); t.add_argument('--patience',type=int,default=5); t.add_argument('--threshold',type=float,default=.5); t.add_argument('--lr',type=float)
    e=sub.add_parser('evaluate'); e.add_argument('--data',required=True); e.add_argument('--checkpoint',required=True); e.add_argument('--out',required=True); e.add_argument('--device',default='auto'); e.add_argument('--workers',type=int,default=0); e.add_argument('--batch',type=int,default=8)
    r=sub.add_parser('predict'); r.add_argument('--image',required=True); r.add_argument('--checkpoint',required=True); r.add_argument('--out',required=True); r.add_argument('--device',default='auto'); r.add_argument('--min-area',type=int,default=4)
    d=sub.add_parser('demo'); d.add_argument('--out',default='runs/demo'); d.add_argument('--device',default='cpu')
    c=sub.add_parser('check-data'); c.add_argument('--data',required=True); c.add_argument('--seed',type=int,default=42); c.add_argument('--val-fraction',type=float,default=.2)
    g=sub.add_parser('gallery'); g.add_argument('--data',default='DeepPCB'); g.add_argument('--checkpoint',required=True); g.add_argument('--out',required=True); g.add_argument('--device',default='auto'); g.add_argument('--count',type=int,default=4)
    q=sub.add_parser('real-demo'); q.add_argument('--data',default='DeepPCB'); q.add_argument('--out',default='runs/real_demo'); q.add_argument('--epochs',type=int,default=1); q.add_argument('--size',type=int,default=64); q.add_argument('--batch',type=int,default=16); q.add_argument('--device',default='auto'); q.add_argument('--pretrained',action='store_true')
    a=p.parse_args(); torch.set_num_threads(max(1,a.threads))
    try:
        if a.cmd=='train': train(a.data,a.out,a.model,a.epochs,a.batch,a.size,a.seed,a.val_fraction,a.device,a.workers,a.pretrained,a.patience,a.threshold,a.lr)
        elif a.cmd=='evaluate': evaluate(a.data,a.checkpoint,a.out,a.device,a.workers,a.batch)
        elif a.cmd=='predict':
            if a.min_area<1: raise ValueError('min-area must be >=1')
            predict(a.image,a.checkpoint,a.out,a.device,a.min_area)
        elif a.cmd=='demo': run_demo(a.out,a.device)
        elif a.cmd=='real-demo': run_real(a.data,a.out,a.epochs,a.size,a.batch,a.device,a.pretrained)
        elif a.cmd=='gallery': gallery(a.data,a.checkpoint,a.out,a.device,a.count)
        elif a.cmd=='check-data':
            from src.dataset_utils import load_pcb_sample,parse_annotation,boxes_to_mask
            from PIL import Image
            tr,va,te=split_entries(a.data,a.seed,a.val_fraction)
            for row in tr+va+te:
                path,_,ann=load_pcb_sample(row,a.data)
                with Image.open(path) as img: img.load(); boxes_to_mask(parse_annotation(ann),img.size,64)
            print(f'Data valid: {len(tr)} train / {len(va)} validation / {len(te)} test')
    except (ValueError,FileNotFoundError,OSError,RuntimeError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr); return 1
    return 0


if __name__=='__main__': sys.exit(main())
