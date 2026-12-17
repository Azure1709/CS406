from pathlib import Path
import csv,json
from rsna.common import read_json
KEYS=['map50_95','map50','map75','precision','recall','f1','rsna_score','negative_alert_rate','fp_per_image','parameters','gflops','preprocessing_ms_median','inference_ms_median','end_to_end_ms_median','end_to_end_ms_p95','fps','checkpoint_mb','confidence']

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(root):
    root=Path(root);out=root/'summary';out.mkdir(exist_ok=True)
    protocol=read_json(root/'protocol.json');selection=read_json(root/'selection.json') if (root/'selection.json').is_file() else None
    search=[]
    for p in sorted((root/'search').glob('*.json')):
        r=read_json(p)
        search.append(dict(candidate=r['candidate'],method=r['method'],components='+'.join(r['components']),preprocessing=json.dumps(r['preprocess']),map50=r['map50'],map75=r['map75'],map50_95=r['map50_95'],selected=bool(selection and r['candidate']==selection['chosen'][r['method']]['candidate'])))
    write_csv(out/'validation_search.csv',search)
    for split in ('val','test'):
        rows=[]
        for m in protocol['methods']:
            p=root/m/split/'metrics.json'
            if not p.is_file():continue
            v=read_json(p);info=read_json(root/m/'run.json')
            if info['checkpoint_sha256']!=protocol['checkpoint_sha256']:raise RuntimeError('Mismatched checkpoint')
            rows.append(dict(method=m,preprocessing=json.dumps(info['preprocess']),checkpoint_sha256=info['checkpoint_sha256'],**{k:v.get(k) for k in KEYS},**{k+'_fixed025':v['fixed025'][k] for k in ('precision','recall','f1','rsna_score')}))
        if not rows:continue
        baseline=next((r for r in rows if r['method']=='M0'),None)
        for row in rows:
            row['delta_map50_95_pp']=100*(row['map50_95']-baseline['map50_95']) if baseline else None
        write_csv(out/f'{split}_summary.csv',rows)
        write_csv(out/f'{split}_latency.csv',[{k:r[k] for k in ('method','preprocessing_ms_median','inference_ms_median','end_to_end_ms_median','end_to_end_ms_p95','fps')} for r in rows])
        if selection and 'M6' in selection['chosen']:
            a,b=selection['chosen']['M6']['components'];by={r['method']:r for r in rows}
            if all(m in by for m in ('M0',a,b,'M6')):
                write_csv(out/f'{split}_ablation.csv',[dict(method=m,component_a=m in (a,'M6'),component_b=m in (b,'M6'),component_a_id=a,component_b_id=b,map50=by[m]['map50'],map75=by[m]['map75'],map50_95=by[m]['map50_95'],delta_map50_95_pp=by[m]['delta_map50_95_pp']) for m in ('M0',a,b,'M6')])
    print('Summary:',out)
