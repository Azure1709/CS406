import time, platform, sys
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from rsna.common import write_json,read_json,checkpoint_path,digest
from rsna.metrics import best_threshold,evaluate


def environment():
    import ultralytics
    return dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),ultralytics=ultralytics.__version__,cuda=torch.version.cuda,gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

def xyxy(b):
    x,y,w,h=b; return [x-w/2,y-h/2,x+w/2,y+h/2]

def sync(device):
    if torch.cuda.is_available() and str(device)!='cpu': torch.cuda.synchronize(torch.device(f'cuda:{device}' if str(device).isdigit() else device))

def score_candidate(checkpoint, prepared, steps, cfg, device, work):
    from rsna.materialize import materialized
    model=YOLO(str(checkpoint))
    with materialized(prepared,'val',steps,work) as base:
        # val=model.val(data=str(base/'data.yaml'),split='val',imgsz=cfg['imgsz'],batch=cfg['batch'],workers=cfg['workers'],device=device,conf=cfg['conf'],iou=cfg['iou'],max_det=cfg['max_det'],half=False,rect=False,plots=False,project=str(work),name='search_eval',exist_ok=True,verbose=False)
        val=model.val(data=str(base/'data.yaml'),split='val',imgsz=cfg['imgsz'],batch=cfg['batch'],workers=0,device=device,conf=cfg['conf'],iou=cfg['iou'],max_det=cfg['max_det'],half=False,rect=False,plots=False,project=str(work),name='search_eval',exist_ok=True,verbose=False)
        return {'map50':float(val.box.map50),'map75':float(val.box.map75),'map50_95':float(val.box.map)}


def run_eval(run,prepared,split,device,threshold=None,output_dir=None):
    from rsna.materialize import materialized
    info=read_json(Path(run)/'run.json')
    with materialized(prepared,split,info['preprocess'],Path(run)/'_scratch') as base:
        return _run_eval(run,prepared,base,split,device,threshold,output_dir)


def _run_eval(run,prepared,base,split,device,threshold=None,output_dir=None):
    run=Path(run); prepared=Path(prepared); info=read_json(run/'run.json'); m=read_json(prepared/'manifest.json')
    cfg=info['train']; pre=info['preprocess']; dst=Path(output_dir) if output_dir else run/split; dst.mkdir(parents=True,exist_ok=True)
    checkpoint=checkpoint_path(run)
    if digest(checkpoint)!=info['checkpoint_sha256']: raise RuntimeError('Shared checkpoint changed')
    model=YOLO(str(checkpoint))
    if model.task!='detect' or len(model.names)!=1: raise ValueError('Need a single-class lung-opacity detection checkpoint, not COCO weights')
    params=sum(p.numel() for p in model.model.parameters())
    flops=float(get_flops(model.model,imgsz=cfg['imgsz']))
    # val=model.val(data=str(base/'data.yaml'),split=split,imgsz=cfg['imgsz'],batch=cfg['batch'],workers=cfg['workers'],device=device,conf=cfg['conf'],iou=cfg['iou'],max_det=cfg['max_det'],half=False,rect=False,plots=True,project=str(dst),name='ultralytics',exist_ok=True,verbose=False)
    val=model.val(data=str(base/'data.yaml'),split=split,imgsz=cfg['imgsz'],batch=cfg['batch'],workers=0,device=device,conf=cfg['conf'],iou=cfg['iou'],max_det=cfg['max_det'],half=False,rect=False,plots=True,project=str(dst),name='ultralytics',exist_ok=True,verbose=False)
    ap={'map50':float(val.box.map50),'map75':float(val.box.map75),'map50_95':float(val.box.map)}
    selected={r['id']:r for r in m['records'] if r['split']==split}; preds={}
    files=[str(selected[i].get('source',base/'images'/split/f'{i}.png')) for i in sorted(selected)]
    # Predict from an explicit list via chunks, so every image including negatives is returned.
    kwargs=dict(imgsz=cfg['imgsz'],device=device,conf=cfg['conf'],iou=cfg['iou'],max_det=cfg['max_det'],half=False,rect=False,verbose=False)
    batch=max(1,cfg['batch'])
    for start in range(0,len(files),batch):
        for result in model.predict(files[start:start+batch],batch=batch,stream=True,**kwargs):
            ident=Path(result.path).stem
            if ident in preds: raise RuntimeError(f'Duplicate prediction: {ident}')
            boxes=result.boxes.xyxyn.detach().cpu().numpy(); scores=result.boxes.conf.detach().cpu().numpy()
            preds[ident]=[[*map(float,b),float(s)] for b,s in zip(boxes,scores)]
    if set(preds)!=set(selected): raise RuntimeError('Prediction coverage mismatch')
    records=[dict(id=i,group_id=r['split_group'],gt=[xyxy(b) for b in r['boxes']],pred=preds[i]) for i,r in selected.items()]
    if split=='val': threshold=best_threshold(records)
    elif threshold is None: raise ValueError('Test requires locked validation threshold')
    metrics,errors=evaluate(records,threshold); fixed,_=evaluate(records,.25)
    # End-to-end: includes deterministic preprocessing + prediction/NMS, excludes file I/O.
    from rsna.preprocess import transform,read_gray
    raw=[read_gray(selected[i].get('source',prepared/'raw'/'images'/split/f'{i}.png')) for i in sorted(selected)[:min(50,len(selected))]]
    timings=[]; inf=[]; prep=[]
    for j,a in enumerate([raw[0]]*5+raw):
        sync(device); t=time.perf_counter(); x=cv2.cvtColor(transform(a,pre),cv2.COLOR_GRAY2BGR)
        tprep=(time.perf_counter()-t)*1000; r=model.predict(x,**kwargs)[0]; sync(device); elapsed=(time.perf_counter()-t)*1000
        if j>=5: timings.append(elapsed); prep.append(tprep); inf.append(float(r.speed['inference']))
    result={**ap,**metrics,'fixed025':fixed,'parameters':params,'gflops':flops if flops>0 else None,'checkpoint_mb':checkpoint.stat().st_size/1e6,'preprocessing_ms_median':float(np.median(prep)),'inference_ms_median':float(np.median(inf)),'fps':float(1000/np.mean(timings)),'end_to_end_ms_median':float(np.median(timings)),'end_to_end_ms_p95':float(np.percentile(timings,95)),'latency_samples':len(timings)}
    write_json(dst/'predictions.json',records); write_json(dst/'errors.json',errors); write_json(dst/'metrics.json',result)
    print(split,ap,metrics,flush=True)
    return result
