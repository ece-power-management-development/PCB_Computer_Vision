"""Training, evaluation, checkpointing, and single-image inspection."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image,ImageDraw
import cv2
from .dataset_utils import CLASSES, DEFECT_COLORS, PCBDataset, split_entries, read_entries, image_tensor
from .models import build_model,loss_for


def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def device_for(name):
    if name=='auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    return torch.device(name)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def loader(root,rows,size,batch,workers=0,train=False,seed=42):
    return DataLoader(PCBDataset(root,rows,size,train),batch_size=batch,shuffle=train,num_workers=workers,generator=torch.Generator().manual_seed(seed))


def ratio(a,b):
    return torch.where(b>0,a.double()/b.clamp_min(1),0.)


@torch.inference_mode()
def score(model,data,kind,device,threshold=.5):
    model.eval(); tp=torch.zeros(6,dtype=torch.int64); fp=tp.clone(); fn=tp.clone(); tn=tp.clone()
    loss=0.; total=0; exact=0; sample=torch.zeros(3,dtype=torch.float64); allpos=torch.zeros(3,dtype=torch.float64)
    for x,y,m in data:
        target=(m if kind=='unet' else y).to(device); logits=model(x.to(device)); n=len(x)
        loss+=loss_for(kind,logits,target).item()*n; total+=n
        pred=(logits.sigmoid()>=threshold).cpu(); true=target.bool().cpu()
        dims=(0,2,3) if kind=='unet' else (0,)
        tp+=(pred&true).sum(dims); fp+=(pred&~true).sum(dims); fn+=(~pred&true).sum(dims); tn+=(~pred&~true).sum(dims)
        if kind!='unet':
            t=(pred&true).sum(1); p=pred.sum(1); g=true.sum(1)
            sample+=torch.stack([ratio(t,p).sum(),ratio(t,g).sum(),ratio(2*t,p+g).sum()])
            allpos+=torch.stack([(g.double()/6).sum(),(g>0).double().sum(),ratio(2*g,6+g).sum()])
            exact+=(pred==true).all(1).sum().item()
    if not total: raise ValueError('Empty evaluation set')
    precision,recall,f1,iou=ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn),ratio(tp,tp+fp+fn)
    out={'images':total,'loss':loss/total,'threshold':threshold,'macro_precision':precision.mean().item(),'macro_recall':recall.mean().item(),'macro_f1':f1.mean().item(),'per_class':{c:{'precision':precision[i].item(),'recall':recall[i].item(),'f1':f1[i].item(),'iou':iou[i].item(),'tp':tp[i].item(),'fp':fp[i].item(),'fn':fn[i].item(),'tn':tn[i].item()} for i,c in enumerate(CLASSES)}}
    if kind=='unet': out.update(macro_dice=f1.mean().item(),macro_iou=iou.mean().item())
    else:
        p,r,f=(sample/total).tolist(); ap,ar,af=(allpos/total).tolist()
        out.update(sample_precision=p,sample_recall=r,sample_f1=f,exact_match=exact/total,hamming_loss=(fp+fn).sum().item()/(total*6),always_positive={'sample_precision':ap,'sample_recall':ar,'sample_f1':af})
    return out


def train(root,out,kind='regularized',epochs=20,batch=8,size=224,seed=42,val_fraction=.2,device_name='auto',workers=0,pretrained=False,patience=5,threshold=.5,lr=None):
    if epochs<1 or batch<2 or size<64 or size%32 or patience<1 or workers<0 or not 0<threshold<1 or (lr is not None and lr<=0):
        raise ValueError('Require epochs>=1, batch>=2, size>=64 divisible by 32, patience>=1, workers>=0, 0<threshold<1, lr>0')
    root=Path(root).resolve(); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    seed_all(seed); device=device_for(device_name)
    train_rows,val_rows,test_rows=split_entries(root,seed,val_fraction)
    write_json(out/'splits.json',{'train':train_rows,'validation':val_rows,'test':test_rows,'seed':seed})
    tr=loader(root,train_rows,size,batch,workers,True,seed); va=loader(root,val_rows,size,batch,workers)
    model=build_model(kind,pretrained).to(device)
    lr=lr if lr is not None else (1e-4 if kind=='unet' else 1e-3)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=0 if kind=='baseline' else 1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=3)
    config={'model':kind,'size':size,'threshold':threshold,'seed':seed,'val_fraction':val_fraction,'batch':batch,'lr':lr,'pretrained':pretrained,'epochs':epochs,'patience':patience,'classes':CLASSES,'dataset':str(root),'device':str(device),'torch':str(torch.__version__),'parameters':sum(p.numel() for p in model.parameters()),'synthetic':(root/'SYNTHETIC_DATA.txt').is_file()}
    write_json(out/'config.json',config); history=[]; best=-1.; stale=0
    print(f'{kind}: {len(train_rows)} train / {len(val_rows)} validation / {len(test_rows)} held-out test; {device}',flush=True)
    for epoch in range(1,epochs+1):
        model.train(); running=0.; n=0
        for x,y,m in tr:
            x=x.to(device); target=(m if kind=='unet' else y).to(device)
            opt.zero_grad(set_to_none=True); loss=loss_for(kind,model(x),target); loss.backward(); opt.step()
            running+=loss.item()*len(x); n+=len(x)
        val=score(model,va,kind,device,threshold); metric=val['macro_dice' if kind=='unet' else 'sample_f1']; scheduler.step(val['loss'])
        history.append({'epoch':epoch,'train_loss':running/n,'validation':val,'lr':opt.param_groups[0]['lr']}); write_json(out/'history.json',history)
        print(f'epoch {epoch}: train loss={running/n:.4f}, val loss={val["loss"]:.4f}, val score={metric:.4f}',flush=True)
        if metric>best:
            best=metric; stale=0
            torch.save({'format_version':1,'config':config,'state_dict':model.state_dict(),'best_epoch':epoch,'validation':val},out/'best.pt')
        else:
            stale+=1
            if stale>=patience: break
    print(f'Checkpoint: {out / "best.pt"}',flush=True)
    return out/'best.pt'


def restore(checkpoint,device):
    ck=torch.load(checkpoint,map_location=device,weights_only=True)
    if ck.get('format_version')!=1: raise ValueError('Expected checkpoint created by this package (format_version=1)')
    cfg=ck['config']; model=build_model(cfg['model']).to(device); model.load_state_dict(ck['state_dict']); model.eval()
    return model,cfg,ck


def evaluate(root,checkpoint,out,device_name='auto',workers=0,batch=8):
    device=device_for(device_name); model,cfg,ck=restore(checkpoint,device)
    rows=read_entries(root,'test.txt'); tr,va,expected=split_entries(root,cfg['seed'],cfg['val_fraction'])
    manifest=Path(checkpoint).parent/'splits.json'
    if manifest.exists() and json.loads(manifest.read_text())!={'train':tr,'validation':va,'test':expected,'seed':cfg['seed']}:
        raise ValueError('Dataset split differs from checkpoint manifest')
    result=score(model,loader(root,rows,cfg['size'],batch,workers),cfg['model'],device,cfg['threshold'])
    result.update(model=cfg['model'],split='official test.txt',best_epoch=ck['best_epoch'],synthetic=cfg.get('synthetic',False) or (Path(root)/'SYNTHETIC_DATA.txt').is_file())
    write_json(out,result); print(json.dumps(result,indent=2),flush=True); return result


DESCRIPTIONS={'open':'Possible broken conductive path','short':'Possible unintended conductive connection','mousebite':'Possible missing edge material','spur':'Possible excess protruding conductor','copper':'Possible excess copper','pin-hole':'Possible small hole in conductor'}


@torch.inference_mode()
def predict(image_path,checkpoint,out,device_name='auto',min_area=4):
    device=device_for(device_name); model,cfg,_=restore(checkpoint,device); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    with Image.open(image_path) as f: image=f.convert('RGB')
    image.save(out/'input.png')
    p=model(image_tensor(image,cfg['size']).unsqueeze(0).to(device)).sigmoid()[0].cpu().numpy(); threshold=cfg['threshold']; findings=[]
    if cfg['model']=='unet':
        overlay=np.array(image).copy(); draw_boxes=[]; w,h=image.size
        for i,c in enumerate(CLASSES):
            mask=(p[i]>=threshold).astype(np.uint8); n,labels,stats,_=cv2.connectedComponentsWithStats(mask, connectivity=8)
            for j in range(1,n):
                x,y,bw,bh,area=map(int,stats[j]);
                if area<min_area: continue
                score_value=float(p[i][labels==j].mean()); box=[int(x*w/cfg['size']),int(y*h/cfg['size']),min(w,int(np.ceil((x+bw)*w/cfg['size']))),min(h,int(np.ceil((y+bh)*h/cfg['size'])))]
                findings.append({'class':c,'mean_region_score':score_value,'box_xyxy':box,'description':DESCRIPTIONS[c]}); draw_boxes.append((box,c,DEFECT_COLORS[i+1]))
                region=cv2.resize((labels==j).astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
                overlay[region]=(overlay[region]*.55+np.array(DEFECT_COLORS[i+1])*.45).astype(np.uint8)
        vis=Image.fromarray(overlay); draw=ImageDraw.Draw(vis)
        for box,c,col in draw_boxes: draw.rectangle((box[0],box[1],box[2]-1,box[3]-1),outline=col,width=2); draw.text((box[0],max(0,box[1]-12)),c,fill=col)
        vis.save(out/'overlay.png'); np.savez_compressed(out/'probabilities.npz',probabilities=p)
        scores=None
    else:
        scores={c:float(p[i]) for i,c in enumerate(CLASSES)}
        findings=[{'class':c,'score':v,'description':DESCRIPTIONS[c]} for c,v in scores.items() if v>=threshold]
        image.save(out/'input.png')
    result={'image':str(image_path),'model':cfg['model'],'threshold':threshold,'synthetic_checkpoint':cfg.get('synthetic',False),'status':'REVIEW_REQUIRED' if findings else 'NO_DETECTIONS_NOT_CERTIFIED','class_scores':scores,'findings':findings,'recommendation':'Qualified inspector must verify findings; do not use this output alone to release boards.'}
    if cfg['model']=='unet': result['minimum_region_area_model_pixels']=min_area
    write_json(out/'report.json',result)
    lines=['PCB INSPECTION REPORT',f'Model: {cfg["model"]}',f'Status: {result["status"]}',f'Threshold: {threshold}',f'Synthetic checkpoint: {result["synthetic_checkpoint"]}',f'Findings: {len(findings)}']
    for f in findings: lines.append(f'- {f["class"]}: {f["description"]}; score={f.get("score",f.get("mean_region_score")):.3f}'+(f'; box={f["box_xyxy"]}' if 'box_xyxy' in f else ''))
    lines.append(result['recommendation']); (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print(f'Report: {out / "report.json"}',flush=True); return result
