import numpy as np,pytest
from rsna.preprocess import transform
from rsna.search import grids,combinations
from rsna.metrics import match,evaluate,best_threshold,iou
from prepare import validate_boxes

def test_transforms():
    a=np.arange(143,dtype=np.uint8).reshape(11,13)
    for steps in grids('quick').values():
        for method in steps:
            b=transform(a,method);assert b.shape==a.shape and b.dtype==np.uint8
    assert np.array_equal(transform(a,'raw'),a)
    assert np.all(transform(a,{'name':'gamma','gamma':.7})>=a)
    assert np.all(transform(a,{'name':'gamma','gamma':1.3})<=a)
    assert np.array_equal(transform(a,{'name':'homomorphic','low':1.,'high':1.,'cutoff':.06}),a)
    assert np.array_equal(transform(a,{'name':'wavelet','gain':1.}),a)
    assert np.all(transform(np.zeros_like(a),{'name':'homomorphic','low':.6,'high':1.5,'cutoff':.03})==0)


def test_full_wavelets():
    pytest.importorskip('pywt')
    a=np.random.default_rng(9).integers(0,256,(129,131),dtype=np.uint8)
    for steps in grids('full')['M4']:
        b=transform(a,steps);assert b.shape==a.shape and b.dtype==np.uint8


def test_grids():
    g=grids('full');assert sum(map(len,g.values()))==56
    pairs=combinations({m:x[0] for m,x in g.items()});assert len(pairs)==5
    for ids,steps in pairs:assert steps==g[ids[0]][0]+g[ids[1]][0]


def test_materialized(tmp_path):
    import cv2
    from rsna.materialize import materialized
    from rsna.common import write_json,read_json
    root=tmp_path/'ds';raw=root/'raw';a=np.arange(143,dtype=np.uint8).reshape(11,13)
    (raw/'images/val').mkdir(parents=True);(raw/'labels/val').mkdir(parents=True)
    cv2.imwrite(str(raw/'images/val/a.png'),a);(raw/'labels/val/a.txt').write_text('0 .5 .5 .2 .2\n')
    write_json(root/'manifest.json',{'records':[{'id':'a','split':'val'}]})
    steps=[dict(name='gamma',gamma=.7),dict(name='he')]
    with materialized(root,'val',steps,tmp_path/'work') as base:
        assert (base/'labels/val/a.txt').read_text()==(raw/'labels/val/a.txt').read_text()
        assert np.array_equal(cv2.imread(str(base/'images/val/a.png'),0),transform(a,steps))
    assert not base.exists()

def test_invalid_labels():
    with pytest.raises(ValueError):validate_boxes([(0,0,1,1)],'bad')
    assert len(validate_boxes([(.5,.5,.2,.2)]*2,'ok'))==1

def test_metrics():
    b=[.1,.1,.5,.5];assert iou(b,[b])[0]==1
    r=[dict(id='pos',gt=[b],pred=[b+[.9],b+[.7]]),dict(id='neg',gt=[],pred=[[.1,.1,.2,.2,.8]]),dict(id='tn',gt=[],pred=[])]
    assert best_threshold(r)==.9
    x,_=evaluate(r,.5);assert (x['tp'],x['fp'],x['fn'])==(1,2,0);assert x['rsna_score']==.25
    x,_=evaluate(r,.9);assert x['f1']==1 and x['rsna_score']==1
    x,_=evaluate([dict(id='miss',gt=[b],pred=[])],.5);assert x['fn']==1 and x['rsna_score']==0



def test_frozen_orchestration(tmp_path,monkeypatch):
    import sys,types
    import experiment
    from rsna.common import write_json,read_json,digest,checkpoint_path,VARIANTS
    dataset=tmp_path/'prepared';write_json(dataset/'manifest.json',{'records':[]})
    source=tmp_path/'external.pt';source.write_bytes(b'mock checkpoint; not a model')
    root=tmp_path/'runs';calls=[]
    monkeypatch.setattr(experiment,'validate_checkpoint',lambda path:None)
    fake=types.ModuleType('rsna.evaluation');fake.environment=lambda:{}
    def run_eval(run,prepared,split,device,threshold):
        info=read_json(run/'run.json');m=info['method'];sha=digest(checkpoint_path(run))
        assert sha==digest(source)
        calls.append((m,split,sha,threshold))
        ap=.3 if m=='M6' else .2 if m=='M2' else .1
        value=dict(map50_95=ap,map50=ap,map75=ap,confidence=.4,fixed025=dict(precision=.5,recall=.5,f1=.5,rsna_score=.1))
        if split=='test':assert threshold==.4
        write_json(run/split/'metrics.json',value);return value
    def score_candidate(checkpoint,prepared,steps,cfg,device,work):
        assert digest(checkpoint)==digest(source)
        calls.append(('search','val',digest(source),None))
        ap=.3 if len(steps)==2 and steps[0]['name']=='homomorphic' and steps[1]['name']=='clahe' else .1
        if steps[0].get('gamma')==1.3:ap=.2
        return dict(map50_95=ap,map50=ap,map75=ap)
    fake.score_candidate=score_candidate
    fake.run_eval=run_eval;monkeypatch.setitem(sys.modules,'rsna.evaluation',fake)
    args=['experiment.py','all','--prepared',str(dataset),'--runs',str(root),'--checkpoint',str(source),'--checkpoint-provenance','mock only','--device','cpu','--profile','quick']
    monkeypatch.setattr(sys,'argv',args);experiment.main()
    assert len(calls)==2*len(VARIANTS)+7
    assert all(x[1]=='val' for x in calls[:-len(VARIANTS)])
    sel=read_json(root/'selection.json');assert sel['best_method']=='M6'
    assert sel['chosen']['M3']['preprocess'][0]['gamma']==1.3
    assert sel['chosen']['M6']['components']==['M5','M2']
    assert (root/'summary/test_ablation.csv').is_file()
    assert (root/'summary/validation_search.csv').is_file()
    assert len(list(root.rglob('*.pt')))==1
    assert (root/'summary/test_summary.csv').is_file()
    experiment.main();assert len(calls)==2*len(VARIANTS)+7
    source.write_bytes(b'different')
    with pytest.raises(SystemExit):experiment.main()
