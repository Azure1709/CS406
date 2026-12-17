import argparse
from pathlib import Path
from collections import Counter
import cv2,random
from rsna.common import read_json
from rsna.preprocess import METHODS
from failures import draw

def xyxy(b):
    x,y,w,h=b;return [x-w/2,y-h/2,x+w/2,y+h/2]
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--root',type=Path);g.add_argument('--prepared',type=Path);p.add_argument('--out',type=Path,default=Path('data/preview'));a=p.parse_args()
    if a.root:
        if not a.root.is_dir():raise FileNotFoundError(a.root)
        counts=Counter();dirs=Counter(); examples=[]
        for f in a.root.rglob('*'):
            if f.is_file():
                counts[f.suffix.lower()]+=1;dirs[str(f.parent.relative_to(a.root))]+=1
                if f.suffix.lower() in ('.csv','.yaml','.json'):examples.append(str(f))
        print('Extensions:',counts);print('Directories:',dirs.most_common(40));print('Metadata candidates:',examples[:50]);return
    m=read_json(a.prepared/'manifest.json');print(m['stats']);print('Resolutions',m['resolutions']);print('Verified group mapping supplied:',m['group_mapping_provided']);a.out.mkdir(parents=True,exist_ok=True);rng=random.Random(42)
    for positive in (True,False):
        rr=[r for r in m['records'] if r['split']=='train' and bool(r['boxes'])==positive]
        for r in rng.sample(rr,min(5,len(rr))):
            for method in METHODS:
                from rsna.preprocess import transform,read_gray
                img=transform(read_gray(a.prepared/'raw'/'images/train'/f'{r["id"]}.png'),method);out=draw(img,[xyxy(b) for b in r['boxes']],[],.25);cv2.imwrite(str(a.out/f'{r["id"]}_{method}.png'),out)
if __name__=='__main__':main()
