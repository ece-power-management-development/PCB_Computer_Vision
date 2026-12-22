"""DeepPCB data utilities. Annotations: x1 y1 x2 y2 class_id (1-6)."""
from pathlib import Path
import math
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

DEFECT_CLASSES = dict(enumerate(('open','short','mousebite','spur','copper','pin-hole'), 1))
DEFECT_COLORS = dict(enumerate(((255,50,50),(50,255,50),(50,150,255),(255,220,50),(255,50,255),(50,255,255)), 1))
CLASSES = list(DEFECT_CLASSES.values())
MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]


def parse_annotation(anno_file):
    path = Path(anno_file)
    defects = []
    for n, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            x1,y1,x2,y2,c = map(int, line.split())
            if c not in DEFECT_CLASSES or x2 <= x1 or y2 <= y1:
                raise ValueError('invalid class or box')
        except ValueError as exc:
            raise ValueError(f'{path}:{n}: expected valid x1 y1 x2 y2 class_id: {line}') from exc
        defects.append(dict(x1=x1,y1=y1,x2=x2,y2=y2,type=c))
    return defects


def data_dir(dataset_path):
    root = Path(dataset_path).expanduser().resolve()
    return root / 'PCBData' if (root / 'PCBData').is_dir() else root


def load_pcb_sample(test_entry, dataset_path):
    root = data_dir(dataset_path)
    parts = test_entry.split()
    if len(parts) != 2:
        raise ValueError(f'Expected image and annotation paths: {test_entry!r}')
    rel = Path(parts[0].replace('\\','/'))
    stem = rel.stem.removesuffix('_test').removesuffix('_temp')
    folder = root / rel.parent
    return folder / (stem+'_test'+rel.suffix), folder / (stem+'_temp'+rel.suffix), root / parts[1].replace('\\','/')


def read_entries(root, name):
    path = data_dir(root) / name
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Download/extract DeepPCB or run the demo.')
    rows = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'Empty split: {path}')
    seen = set()
    for row in rows:
        image, _, annotation = load_pcb_sample(row,root)
        if image.resolve() in seen:
            raise ValueError(f'Duplicate image in {path}: {image}')
        seen.add(image.resolve())
        if not image.is_file() or not annotation.is_file():
            raise FileNotFoundError(f'Missing test image or annotation: {image}, {annotation}')
    return rows


def split_entries(root, seed=42, val_fraction=.2):
    if not 0 < val_fraction < 1:
        raise ValueError('val_fraction must be between 0 and 1')
    rows, test = read_entries(root,'trainval.txt'), read_entries(root,'test.txt')
    def key(r): return load_pcb_sample(r,root)[0].resolve()
    if {key(r) for r in rows} & {key(r) for r in test}:
        raise ValueError('Trainval and test image paths overlap')
    groups = {}
    for r in rows:
        group = Path(r.split()[0].replace('\\','/')).parts[0]
        groups.setdefault(group,[]).append(r)
    if len(groups) < 2:
        raise ValueError('Need at least two training groups for disjoint validation')
    names = sorted(groups); random.Random(seed).shuffle(names)
    n = max(1,min(len(names)-1,round(len(names)*val_fraction)))
    val = [r for g in names[:n] for r in groups[g]]
    train = [r for g in names[n:] for r in groups[g]]
    return train,val,test


def boxes_to_mask(defects, original_size, size):
    w,h = original_size
    mask = np.zeros((6,size,size), dtype=np.float32)
    labels = np.zeros(6, dtype=np.float32)
    for d in defects:
        a,b = max(0,d['x1']),max(0,d['y1'])
        c,e = min(w,d['x2']),min(h,d['y2'])
        if c<=a or e<=b:
            raise ValueError(f'Box outside image: {d}, size={original_size}')
        i = d['type']-1
        labels[i] = 1
        mask[i, math.floor(b*size/h):math.ceil(e*size/h), math.floor(a*size/w):math.ceil(c*size/w)] = 1
    return torch.from_numpy(labels),torch.from_numpy(mask)


def image_tensor(image,size):
    return TF.normalize(TF.to_tensor(image.convert('RGB').resize((size,size),Image.Resampling.BILINEAR)),MEAN,STD)


class PCBDataset(Dataset):
    def __init__(self, root, entries, size=224, augment=False):
        self.root,self.entries,self.size,self.augment = root,entries,size,augment
    def __len__(self): return len(self.entries)
    def __getitem__(self,i):
        path,_,ann = load_pcb_sample(self.entries[i],self.root)
        with Image.open(path) as img:
            image=img.convert('RGB')
        labels,mask=boxes_to_mask(parse_annotation(ann),image.size,self.size)
        x=image_tensor(image,self.size)
        if self.augment:
            for axis in (-1,-2):
                if torch.rand(()) < .5:
                    x,mask=x.flip(axis),mask.flip(axis)
        return x,labels,mask
