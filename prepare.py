"""Prepare a shared split and lossless PNG versions. Fail closed on missing annotations."""
import argparse, csv, hashlib, math, shutil
from pathlib import Path
from collections import defaultdict, Counter
import cv2, numpy as np
from sklearn.model_selection import train_test_split
from rsna.preprocess import read_gray,transform,METHODS
from rsna.common import write_json,write_yaml

EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.dcm'}

def yolo_labels(p):
    boxes=[]
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        fields=line.split()
        if len(fields)!=5 or float(fields[0])!=0: raise ValueError(f'Expected single-class YOLO boxes: {p}: {line}')
        boxes.append(tuple(map(float, fields[1:])))
    return boxes

def validate_boxes(boxes, ident):
    for x,y,w,h in boxes:
        if not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=0 or min(x-w/2,y-h/2)<-1e-5 or max(x+w/2,y+h/2)>1+1e-5:
            raise ValueError(f'Invalid normalized box {ident}: {(x,y,w,h)}')
    return sorted(set(boxes))

def phash(a):
    x=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    d=cv2.dct(x)[:8,:8].flatten()[1:]; bits=d>np.median(d)
    return ''.join('1' if b else '0' for b in bits)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',required=True,type=Path); p.add_argument('--out',default='data/prepared',type=Path)
    src=p.add_mutually_exclusive_group(required=True); src.add_argument('--rsna-csv',type=Path); src.add_argument('--yolo-labels',type=Path)
    p.add_argument('--annotation-size',type=float,default=None,help='Square source size for RSNA CSV, e.g. 1024 for resized PNGs; only if resize, not crop.')
    p.add_argument('--groups',type=Path,help='CSV image_id,group_id (verified patient or source group)')
    p.add_argument('--allow-image-split',action='store_true',help='Explicitly acknowledge unknown patient grouping')
    p.add_argument('--missing-label-is-negative',action='store_true',help='Only if dataset documentation explicitly guarantees this')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--overwrite',action='store_true')
    a=p.parse_args(); root=a.images.resolve(); out=a.out.resolve()
    if not root.is_dir(): p.error('images directory not found')
    if out==root or root in out.parents or out in root.parents: p.error('Output and input must be disjoint directories')
    if not a.groups and not a.allow_image_split: p.error('Provide verified groups or explicitly acknowledge --allow-image-split')
    if out.exists() and not a.overwrite: p.error('Output exists; use a new path or --overwrite')
    if a.overwrite and out.exists() and not (out/'manifest.json').is_file(): p.error('Refusing to overwrite directory without manifest.json')
    imgs=sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in EXT)
    if not imgs: p.error('No images')
    ids=[x.stem for x in imgs]
    if len(ids)!=len(set(ids)): p.error('Duplicate image stems; provide unique original image IDs, not augmented copies')
    groups={}
    if a.groups:
        with a.groups.open(newline='',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                ident,g=r['image_id'].strip(),r['group_id'].strip()
                if not ident or not g or (ident in groups and groups[ident]!=g): raise ValueError('Invalid group mapping')
                groups[ident]=g
        if set(ids)-groups.keys(): raise ValueError('Group mapping missing image IDs')
    else: groups={i:i for i in ids}
    raw=defaultdict(list)
    if a.rsna_csv:
        with a.rsna_csv.open(newline='',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f): raw[r['patientId']].append(r)
    label_index=defaultdict(list)
    if a.yolo_labels:
        for x in a.yolo_labels.rglob('*.txt'): label_index[x.stem].append(x)
    records=[]; hashes={}; near=defaultdict(list); parent={g:g for g in groups.values()}
    def find(g):
        while parent[g]!=g: parent[g]=parent[parent[g]]; g=parent[g]
        return g
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y: parent[max(x,y)]=min(x,y)
    for img in imgs:
        ident=img.stem; gray=read_gray(img); h,w=gray.shape
        if a.rsna_csv:
            rows=raw.get(ident)
            if not rows: raise ValueError(f'No CSV annotation: {ident}')
            targets={int(r['Target']) for r in rows}
            if targets not in ({0},{1}): raise ValueError(f'Invalid target rows: {ident}')
            boxes=[]
            if targets=={1}:
                W,H=(a.annotation_size,a.annotation_size) if a.annotation_size else (w,h)
                if min(W,H)<=0: raise ValueError('Invalid annotation size')
                for r in rows:
                    x,y,bw,bh=[float(r[k]) for k in ('x','y','width','height')]
                    boxes.append(((x+bw/2)/W,(y+bh/2)/H,bw/W,bh/H))
        else:
            matches=label_index.get(ident,[])
            if len(matches)>1: raise ValueError(f'Ambiguous labels: {ident}')
            if not matches and not a.missing_label_is_negative: raise ValueError(f'Missing label: {ident}; empty file required for negative')
            boxes=yolo_labels(matches[0]) if matches else []
        boxes=validate_boxes(boxes,ident)
        sha=hashlib.sha256(f'{h}x{w}:'.encode()+gray.tobytes()).hexdigest(); ph=phash(gray)
        g=groups[ident]
        if sha in hashes:
            prev=hashes[sha]
            if prev['boxes']!=[list(b) for b in boxes]: raise ValueError(f'Identical pixels, conflicting annotations: {ident}, {prev["id"]}')
            union(g,prev['group_id'])
        r=dict(id=ident,source=str(img),width=w,height=h,boxes=[list(b) for b in boxes],group_id=g,sha256=sha,phash=ph)
        hashes[sha]=r; records.append(r); near[ph].append(r)
    # Group equal perceptual hashes conservatively. This does not detect all near duplicates.
    for recs in near.values():
        for r in recs[1:]: union(recs[0]['group_id'],r['group_id'])
    # Remove exact duplicates after group union, retain deterministic first.
    seen=set(); unique=[]
    for r in records:
        if r['sha256'] in seen: continue
        seen.add(r['sha256']); r['split_group']=find(r['group_id']); unique.append(r)
    by_group=defaultdict(list)
    for r in unique: by_group[r['split_group']].append(r)
    keys=sorted(by_group); flags=[int(any(r['boxes'] for r in by_group[k])) for k in keys]
    try:
        tr,tmp=train_test_split(keys,test_size=.30,random_state=a.seed,stratify=flags)
        va,te=train_test_split(tmp,test_size=.5,random_state=a.seed,stratify=[int(any(r['boxes'] for r in by_group[k])) for k in tmp])
    except ValueError as e: raise ValueError('Insufficient group counts for stratified 70/15/15 split') from e
    stats={}; split_for={k:s for s,ks in [('train',tr),('val',va),('test',te)] for k in ks}
    for r in unique: r['split']=split_for[r['split_group']]
    for s in ('train','val','test'):
        rr=[r for r in unique if r['split']==s]; pos=sum(bool(r['boxes']) for r in rr)
        if pos==0 or pos==len(rr): raise ValueError(f'{s} must have both positive and negative images')
        stats[s]=dict(images=len(rr),positive=pos,negative=len(rr)-pos,boxes=sum(len(r['boxes']) for r in rr),groups=len({r['split_group'] for r in rr}))
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    for method in METHODS:
        base=out/method
        for s in stats:
            (base/'images'/s).mkdir(parents=True); (base/'labels'/s).mkdir(parents=True)
        write_yaml(base/'data.yaml',dict(path=str(base),train='images/train',val='images/val',test='images/test',names={0:'lung_opacity'}))
    for i,r in enumerate(unique,1):
        gray=read_gray(r['source']); ident=r['id']; s=r['split']
        text=''.join('0 '+' '.join(f'{v:.9f}' for v in b)+'\n' for b in r['boxes'])
        for method in METHODS:
            if s=='train' and method!='raw': continue
            base=out/method
            if not cv2.imwrite(str(base/'images'/s/f'{ident}.png'),transform(gray,method),[cv2.IMWRITE_PNG_COMPRESSION,1]): raise IOError(ident)
            (base/'labels'/s/f'{ident}.txt').write_text(text)
        if i%500==0: print(f'Prepared {i}/{len(unique)}',flush=True)
    write_json(out/'manifest.json',dict(seed=a.seed,group_mapping_provided=bool(a.groups),source_images=len(records),exact_duplicates_removed=len(records)-len(unique),stats=stats,resolutions=dict(Counter(f'{r["width"]}x{r["height"]}' for r in unique)),records=unique))
    print(stats); print('Verify image provenance and box alignment before training.')
if __name__=='__main__': main()
