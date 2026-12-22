"""Train and visualize real DeepPCB data; short defaults are a smoke experiment."""
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw
from .dataset_utils import split_entries, load_pcb_sample, parse_annotation, DEFECT_COLORS, CLASSES
from .pipeline import train, evaluate, predict, write_json


def audit_data(root, out=None):
    groups = dict(zip(('train','validation','test'),split_entries(root)))
    result = {}
    for split, rows in groups.items():
        counts=Counter(); sizes=Counter(); empty=0; distinct=0
        for row in rows:
            image, template, ann=load_pcb_sample(row,root)
            with Image.open(image) as im, Image.open(template) as ref:
                im.load(); ref.load(); sizes[str(im.size)]+=1
                if im.size!=ref.size: raise ValueError(f'Unaligned pair: {image}')
                defects=parse_annotation(ann)
                for d in defects:
                    if not (0<=d['x1']<d['x2']<=im.width and 0<=d['y1']<d['y2']<=im.height):
                        raise ValueError(f'Out of bounds annotation: {ann}')
            counts.update(CLASSES[d['type']-1] for d in defects)
            empty+=not defects; distinct+=len({d['type'] for d in defects})
        result[split]={'pairs':len(rows),'boxes':sum(counts.values()),'class_box_counts':dict(counts),'empty_images':empty,'distinct_classes_per_image':distinct/len(rows),'image_sizes':dict(sizes),'groups':sorted({r.split()[0].split('/')[0] for r in rows})}
    if out: write_json(out,result)
    return result


def gallery(root, checkpoint, out, device='auto', count=4):
    """Save fixed official-test examples with reference, annotations and predictions."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rows=split_entries(root)[2]
    if not 1<=count<=len(rows): raise ValueError('Invalid gallery count')
    picks=[rows[i*len(rows)//count] for i in range(count)]
    for i,row in enumerate(picks,1):
        image,template,ann=load_pcb_sample(row,root); dest=out/f'{i:02d}_{image.stem}'; dest.mkdir(exist_ok=True)
        report=predict(image,checkpoint,dest,device_name=device)
        with Image.open(image) as f: raw=f.convert('RGB')
        with Image.open(template) as f: ref=f.convert('RGB')
        gt=raw.copy(); draw=ImageDraw.Draw(gt)
        for d in parse_annotation(ann):
            color=DEFECT_COLORS[d['type']]; draw.rectangle((d['x1'],d['y1'],d['x2']-1,d['y2']-1),outline=color,width=3); draw.text((d['x1'],max(0,d['y1']-12)),CLASSES[d['type']-1],fill=color)
        raw.save(dest/'input.png'); ref.save(dest/'template.png'); gt.save(dest/'ground_truth.png')
        panels=[('Test image',raw),('Clean template',ref),('Annotated boxes',gt)]
        if (dest/'overlay.png').exists():
            with Image.open(dest/'overlay.png') as f: panels.append(('Predicted regions',f.convert('RGB')))
        w=320; canvas=Image.new('RGB',(w*len(panels),w+30),'white'); text=ImageDraw.Draw(canvas)
        for j,(label,pic) in enumerate(panels):
            text.text((j*w+8,8),label,fill='black'); canvas.paste(pic.resize((w,w)),(j*w,30))
        canvas.save(dest/'comparison.png')
    print(f'Gallery saved: {out.resolve()}')


def run_real(root,out,epochs=1,size=64,batch=16,device='auto',pretrained=False):
    out=Path(out); audit_data(root,out/'dataset_audit.json')
    for kind in ('baseline','regularized','unet'):
        run=out/kind; ck=train(root,run,kind,epochs=epochs,batch=batch,size=size,device_name=device,pretrained=pretrained)
        evaluate(root,ck,run/'test_metrics.json',device_name=device,batch=batch)
        gallery(root,ck,run/'gallery',device,count=4)
