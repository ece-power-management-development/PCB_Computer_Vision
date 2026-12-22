"""Generate deterministic toy PCB pairs; not a substitute for DeepPCB."""
from pathlib import Path
import random
from PIL import Image, ImageDraw
from .pipeline import train,evaluate,predict
from .dataset_utils import load_pcb_sample


def make_demo(root):
    root=Path(root); base=root/'PCBData'; base.mkdir(parents=True,exist_ok=True)
    (root/'SYNTHETIC_DATA.txt').write_text('Artificial rectangles and traces. Not real PCB data.\n')
    rng=random.Random(42); splits={'trainval':[],'test':[]}
    for g in range(4):
        group=f'group{g:03d}'; images=base/group/'images'; ann=base/group/'annotations'; images.mkdir(parents=True,exist_ok=True); ann.mkdir(parents=True,exist_ok=True)
        for i in range(4):
            name=f'{g:03d}{i:03d}'; template=Image.new('RGB',(96,96),(35,55,42)); d=ImageDraw.Draw(template)
            for k in range(8,96,12): d.line((0,k,96,k),fill=(175,145,65),width=3)
            image=template.copy(); d=ImageDraw.Draw(image); boxes=[]
            for c in ([] if i==0 else [(i+g)%6+1,(i+g+2)%6+1]):
                x=rng.randrange(5,77); y=rng.randrange(5,77); w=rng.randrange(6,14); h=rng.randrange(6,14)
                d.rectangle((x,y,x+w-1,y+h-1),fill=(40+c*30,220-c*20,60+c*15)); boxes.append(f'{x} {y} {x+w} {y+h} {c}')
            image.save(images/f'{name}_test.jpg'); template.save(images/f'{name}_temp.jpg'); (ann/f'{name}.txt').write_text('\n'.join(boxes))
            splits['test' if g==3 else 'trainval'].append(f'{group}/images/{name}.jpg {group}/annotations/{name}.txt')
    for name,rows in splits.items(): (base/f'{name}.txt').write_text('\n'.join(rows)+'\n')
    return root


def run_demo(out,device='cpu'):
    out=Path(out); root=make_demo(out/'synthetic_data'); image,_,_=load_pcb_sample((root/'PCBData/test.txt').read_text().splitlines()[1],root)
    for kind in ('regularized','unet'):
        run=out/kind; ck=train(root,run,kind,epochs=1,batch=2,size=64,device_name=device)
        evaluate(root,ck,run/'test_metrics.json',device_name=device,batch=2)
        predict(image,ck,run/'prediction',device_name=device)
    print('DEMO PASSED: synthetic data only; metrics are not real PCB performance.',flush=True)
