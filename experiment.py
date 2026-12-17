"""Frozen-checkpoint comparison. No training unless explicitly invoking train-baseline."""
import argparse, shutil, math
from pathlib import Path
import yaml
from rsna.common import VARIANTS,write_json,read_json,digest,checkpoint_path


def validate_checkpoint(path):
    from ultralytics import YOLO,__version__
    if __version__!='8.3.161': raise RuntimeError('Install ultralytics==8.3.161')
    model=YOLO(str(path))
    if model.task!='detect' or len(model.names)!=1:
        raise ValueError('Use a trained single-class lung-opacity detector; stock COCO weights do not detect pneumonia.')
    names=list(model.names.values()) if isinstance(model.names,dict) else list(model.names)
    print('Checkpoint class:',names,'-- verify class 0 means lung opacity.',flush=True)
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['train-baseline','val','test','all','summarize'])
    p.add_argument('--prepared',type=Path,default=Path('data/prepared'))
    p.add_argument('--runs',type=Path,default=Path('runs/m06'))
    p.add_argument('--config',type=Path,default=Path('config.yaml'))
    p.add_argument('--checkpoint',type=Path,help='Existing domain-specific checkpoint; no optimization is performed')
    p.add_argument('--checkpoint-provenance',help='Describe checkpoint training data and why validation/test images are unseen')
    p.add_argument('--profile',choices=['quick','full'],default='full',help='Validation search budget; quick for smoke tests')
    p.add_argument('--methods',nargs='+',choices=list(VARIANTS),default=list(VARIANTS))
    p.add_argument('--device',default='0');p.add_argument('--seed',type=int,default=42)
    for k in ('epochs','batch','imgsz','workers'):p.add_argument('--'+k,type=int)
    a=p.parse_args();prepared=a.prepared.resolve();root=a.runs.resolve();root.mkdir(parents=True,exist_ok=True)
    if a.phase=='summarize':
        from rsna.report import summarize
        summarize(root);return
    cfg=yaml.safe_load(a.config.read_text()); train=cfg['train']
    for k in ('epochs','batch','imgsz','workers'):
        if getattr(a,k) is not None:train[k]=getattr(a,k)
    if a.device!='cpu' and not a.device.isdigit():p.error('Use a single GPU index or cpu')
    if min(train[k] for k in ('epochs','batch','imgsz'))<=0 or train['imgsz']%32 or train['workers']<0:p.error('Invalid training/evaluation size')
    ds_hash=digest(prepared/'manifest.json');ck=root/'shared'/'best.pt'; meta=root/'shared'/'checkpoint.json'; prot=root/'protocol.json'
    methods=[m for m in VARIANTS if m in a.methods]
    if a.phase!='train-baseline' and ('M0' not in methods or ('M6' in methods and not set('M2 M3 M4 M5'.split())<=set(methods))):p.error('Include M0; M6 additionally requires M2/M3/M4/M5')
    if a.phase=='train-baseline':
        if a.checkpoint or ck.exists() or meta.exists() or prot.exists() or (root/'baseline_training').exists():p.error('Baseline already exists or run directory is not fresh. Use a new --runs.')
        from ultralytics import YOLO,__version__
        if __version__!='8.3.161':raise RuntimeError('Install pinned ultralytics==8.3.161')
        model=YOLO(cfg['weights'])
        model.train(**dict(train,data=str(prepared/'raw'/'data.yaml'),device=a.device,seed=a.seed,project=str(root),name='baseline_training',exist_ok=False))
        source=Path(model.trainer.best)
        if not source.is_file():raise RuntimeError('Baseline training did not produce best.pt')
        validate_checkpoint(source);ck.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,ck)
        write_json(meta,dict(origin='trained_baseline_once',dataset_hash=ds_hash,seed=a.seed,training=train,sha256=digest(ck),provenance='Raw train split; model selection on raw validation split.'))
        print('Baseline checkpoint:',ck);return
    if a.checkpoint:
        if not a.checkpoint.is_file():p.error('Existing checkpoint file not found')
        if ck.exists():
            if digest(a.checkpoint)!=digest(ck):p.error('Different checkpoint; use a new --runs directory')
            if not meta.exists():p.error('Missing checkpoint metadata; use a new --runs directory')
            if a.checkpoint_provenance and a.checkpoint_provenance!=read_json(meta)['provenance']:p.error('Checkpoint provenance changed')
        else:
            if not a.checkpoint_provenance or not a.checkpoint_provenance.strip():p.error('Provide --checkpoint-provenance; external checkpoint must not have seen validation/test data')
            validate_checkpoint(a.checkpoint);ck.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.checkpoint,ck)
            write_json(meta,dict(origin='external',source=str(a.checkpoint.resolve()),dataset_hash=ds_hash,sha256=digest(ck),provenance=a.checkpoint_provenance))
    if not ck.is_file() or not meta.is_file():p.error('Supply --checkpoint and --checkpoint-provenance, or explicitly run train-baseline once')
    cm=read_json(meta);sha=digest(ck)
    if sha!=cm['sha256'] or ds_hash!=cm['dataset_hash']:raise RuntimeError('Checkpoint or dataset changed; use a new --runs directory')
    # Lock all inference settings; no training hyperparameters affect frozen inference.
    ev={k:train[k] for k in ('imgsz','batch','workers','conf','iou','max_det')}
    if not 0<ev['conf']<=.25 or not 0<ev['iou']<=1 or ev['max_det']<=0:raise ValueError('Invalid evaluation settings')
    from rsna.search import grids, COMBINATIONS, combinations
    grid=grids(a.profile)
    protocol=dict(version=2,dataset_hash=ds_hash,checkpoint_sha256=sha,eval=ev,device=a.device,methods=methods,profile=a.profile,grid=grid,combination_order=[list(x) for x in COMBINATIONS])
    if prot.exists() and read_json(prot)!=protocol:raise RuntimeError('Protocol changed; use a new --runs directory')
    write_json(prot,protocol)
    from rsna.evaluation import run_eval,environment,score_candidate
    lock=root/'selection.json'
    def info_for(m,steps):
        return dict(method=m,preprocess=steps,train=ev,checkpoint='../shared/best.pt',checkpoint_sha256=sha,dataset_hash=ds_hash,origin=cm['origin'],environment=environment())
    def run(m,steps,split,threshold=None):
        path=root/m;path.mkdir(exist_ok=True);info=info_for(m,steps);f=path/'run.json'
        if f.exists():
            old=read_json(f)
            if {k:v for k,v in old.items() if k!='environment'}!={k:v for k,v in info.items() if k!='environment'}:raise RuntimeError('Run metadata changed')
        else:write_json(f,info)
        if digest(checkpoint_path(path))!=sha:raise RuntimeError('Shared checkpoint changed')
        if (path/split/'metrics.json').is_file():
            print('SKIP',m,split);return read_json(path/split/'metrics.json')
        print(f'=== {m} {steps} {split} ===',flush=True)
        return run_eval(path,prepared,split,a.device,threshold)
    def search(m,candidates):
        rows=[]
        for i,(components,steps) in enumerate(candidates):
            ident=f'{m}_{i+1:03d}';path=root/'search'/f'{ident}.json'
            print(f'Validation search {ident} ({i+1}/{len(candidates)}): {steps}',flush=True)
            expected=dict(candidate=ident,method=m,components=components,preprocess=steps,checkpoint_sha256=sha)
            if path.exists():
                row=read_json(path)
                if any(row.get(k)!=v for k,v in expected.items()):raise RuntimeError('Cached candidate mismatch')
            else:
                if digest(ck)!=sha:raise RuntimeError('Shared checkpoint changed')
                metrics=score_candidate(ck,prepared,steps,ev,a.device,root/'_scratch')
                row={**expected,**metrics};write_json(path,row)
            if not math.isfinite(row['map50_95']):raise ValueError('Non-finite validation score')
            rows.append(row)
        return max(rows,key=lambda x:x['map50_95']) # first registered wins ties
    if a.phase in ('val','all'):
        winners={};rows={};chosen={}
        for m in methods:
            if m=='M6':
                cand=combinations(winners)
            else:
                cand=[([m],steps) for steps in grid[m]]
            # Single-candidate methods need no duplicate AP-only search pass.
            if len(cand)==1:
                components,steps=cand[0];value=run(m,steps,'val');
                chosen[m]=dict(candidate=f'{m}_001',method=m,components=components,preprocess=steps,checkpoint_sha256=sha,**{k:value[k] for k in ('map50','map75','map50_95')})
                write_json(root/'search'/f'{m}_001.json',chosen[m]);rows[m]=value
            else:
                chosen[m]=search(m,cand);steps=chosen[m]['preprocess'];rows[m]=run(m,steps,'val')
            winners[m]=steps
        best=max(methods,key=lambda m:rows[m]['map50_95'])
        selection=dict(methods=methods,best_method=best,checkpoint_sha256=sha,chosen=chosen,confidence={m:rows[m]['confidence'] for m in methods})
        if lock.exists() and read_json(lock)!=selection:raise RuntimeError('Validation selection changed')
        write_json(lock,selection);print('Validation winner:',best,flush=True)
    if a.phase in ('test','all'):
        sel=read_json(lock)
        if sel['methods']!=methods or sel['checkpoint_sha256']!=sha:raise RuntimeError('Selection mismatch')
        for m in methods:
            if read_json(root/m/'val/metrics.json')['confidence']!=sel['confidence'][m]:raise RuntimeError('Validation threshold changed')
            if read_json(root/m/'run.json')['preprocess']!=sel['chosen'][m]['preprocess']:raise RuntimeError('Locked preprocessing changed')
        for m in methods:run(m,sel['chosen'][m]['preprocess'],'test',sel['confidence'][m])
    from rsna.report import summarize
    summarize(root)

if __name__=='__main__':main()
