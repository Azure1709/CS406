"""Export reproducibly sampled test examples with original/processed images and boxes."""
import argparse,random
from pathlib import Path
import cv2,numpy as np
from rsna.common import read_json,write_json
from rsna.preprocess import read_gray,transform

def draw(a,gt,pred,conf):
    a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR); h,w=a.shape[:2]
    for box,color,tag in [(b,(0,180,0),'GT') for b in gt]+[(b[:4],(0,80,255),f'{b[4]:.2f}') for b in pred if b[4]>=conf]:
        x,y,X,Y=[int(v*s) for v,s in zip(box,(w,h,w,h))]; cv2.rectangle(a,(x,y),(X,Y),color,2); cv2.putText(a,tag,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    return a

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--prepared',type=Path,default=Path('data/prepared'));p.add_argument('--baseline',type=Path);p.add_argument('--count',type=int,default=10);a=p.parse_args(); run=a.run
    info=read_json(run/'run.json'); metrics=read_json(run/'test/metrics.json'); errors=read_json(run/'test/errors.json'); records={r['id']:r for r in read_json(run/'test/predictions.json')}; out=run/'failure_cases';out.mkdir(exist_ok=True); rng=random.Random(42)
    groups={'TP':[r for r in errors if r['tp'] and not r['fp'] and not r['fn']], 'FP':[r for r in errors if r['fp']], 'FN':[r for r in errors if r['fn']], 'localization':[r for r in errors if r['localization_error']], 'duplicate':[r for r in errors if r['duplicate_detection']]}
    if a.baseline:
        base={r['id']:r for r in read_json(a.baseline/'test/errors.json')}; correct=lambda r:not (r['fp'] or r['fn']);groups['baseline_only_correct']=[r for r in errors if correct(base[r['id']]) and not correct(r)];groups['variant_only_correct']=[r for r in errors if not correct(base[r['id']]) and correct(r)]
    manifest={}
    for name,rs in groups.items():
        folder=out/name;folder.mkdir(exist_ok=True); chosen=rng.sample(rs,min(a.count,len(rs)));manifest[name]={'total':len(rs),'sampled':chosen}
        for e in chosen:
            ident=e['id'];r=records[ident]; images=[]
            for method in ('raw',info['preprocess']):
                img=transform(read_gray(a.prepared/'raw'/'images/test'/f'{ident}.png'),method); images.append(draw(img,r['gt'],r['pred'],metrics['confidence']))
            cv2.imwrite(str(folder/f'{ident}.png'),np.concatenate(images,axis=1))
    write_json(out/'index.json',manifest)
    # Lesion recall stratified by normalized area tertiles defined only on training labels.
    data=read_json(a.prepared/'manifest.json');areas=[b[2]*b[3] for r in data['records'] if r['split']=='train' for b in r['boxes']];cuts=np.quantile(areas,[1/3,2/3]); counts=np.zeros((3,2),int)
    for e in errors:
        gt=records[e['id']]['gt'];matched={m['gt_index'] for m in e['matches'] if m['gt_index'] is not None}
        for j,b in enumerate(gt):
            k=int(np.searchsorted(cuts,(b[2]-b[0])*(b[3]-b[1]),side='right'));counts[k,0]+=1;counts[k,1]+=j in matched
    write_json(out/'size_analysis.json',dict(train_tertile_cuts=cuts.tolist(),groups=[dict(total=int(n),detected=int(t),recall=float(t/n) if n else None) for n,t in counts]))
    print(out)
if __name__=='__main__': main()
