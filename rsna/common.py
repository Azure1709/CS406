from pathlib import Path
import json, hashlib, yaml

def write_json(p, obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp'); temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8'); temp.replace(p)

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_yaml(p,obj): Path(p).write_text(yaml.safe_dump(obj,sort_keys=False),encoding='utf-8')
from rsna.search import VARIANTS

def checkpoint_path(run):
    run=Path(run)
    info=read_json(run/'run.json')
    return (run/info['checkpoint']).resolve()
