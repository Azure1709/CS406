import numpy as np

def iou(box, gt):
    gt=np.asarray(gt,dtype=float).reshape(-1,4); b=np.asarray(box,dtype=float)
    inter=np.maximum(0,np.minimum(b[2:],gt[:,2:])-np.maximum(b[:2],gt[:,:2])).prod(1)
    union=np.maximum(0,b[2:]-b[:2]).prod()+np.maximum(0,gt[:,2:]-gt[:,:2]).prod(1)-inter
    return inter/np.maximum(union,1e-12)

def match(pred,gt,t=.5):
    """Confidence-ranked greedy one-to-one matching. pred = xyxy, score."""
    used=set(); matches=[]
    for row in sorted(pred,key=lambda x:-x[4]):
        overlaps=iou(row[:4],gt); available=[j for j in range(len(gt)) if j not in used and overlaps[j]>=t]
        j=max(available,key=lambda k:overlaps[k]) if available else None
        if j is not None: used.add(j)
        matches.append((row,j,float(overlaps[j]) if j is not None else 0.))
    return matches, used

def prf(tp,fp,fn):
    p=tp/max(1,tp+fp); r=tp/max(1,tp+fn); f=2*p*r/(p+r) if p+r else 0.
    return dict(precision=p,recall=r,f1=f,tp=tp,fp=fp,fn=fn)

def best_threshold(records):
    n=sum(len(r['gt']) for r in records); scored=[]
    for r in records:
        m,_=match(r['pred'],r['gt']); scored.extend((float(x[4]),int(j is not None)) for x,j,_ in m)
    scored.sort(reverse=True); tp=fp=0; best=(-1.,1.); i=0
    while i<len(scored):
        s=scored[i][0]
        while i<len(scored) and scored[i][0]==s:
            tp+=scored[i][1]; fp+=1-scored[i][1]; i+=1
        f=prf(tp,fp,n-tp)['f1']
        if f>best[0]: best=(f,s)
    return best[1] if best[0]>0 else 1.

def evaluate(records,conf):
    tp=fp=fn=0; score=[]; neg=neg_alert=0; rows=[]
    for r in records:
        gt=r['gt']; pred=[p for p in r['pred'] if p[4]>=conf]; m,used=match(pred,gt)
        a=len(used); b=len(pred)-a; c=len(gt)-a; tp+=a;fp+=b;fn+=c
        if not gt: neg+=1;neg_alert+=bool(pred)
        if gt or pred:
            s=[]
            for t in np.arange(40,76,5)/100:
                _,u=match(pred,gt,t); k=len(u); s.append(k/(len(gt)+len(pred)-k))
            score.append(float(np.mean(s)))
        localization=any(j is None and (iou(x[:4],gt)>=.1).any() and (iou(x[:4],gt)<.5).all() for x,j,_ in m)
        duplicate=any(j is None and (iou(x[:4],gt)>=.5).any() for x,j,_ in m)
        rows.append(dict(id=r['id'],tp=a,fp=b,fn=c,localization_error=localization,duplicate_detection=duplicate,matches=[dict(pred=x,gt_index=j,iou=v) for x,j,v in m]))
    return {**prf(tp,fp,fn),'confidence':conf,'rsna_score':float(np.mean(score)) if score else 0.,'negative_alert_rate':neg_alert/max(neg,1),'fp_per_image':fp/max(1,len(records))},rows
