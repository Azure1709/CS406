"""Synthetic dataset for an end-to-end pilot; never use synthetic metrics in report."""
from pathlib import Path
import argparse,cv2,numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('data/synthetic'));a=p.parse_args(); root=a.out
    if root.exists():raise FileExistsError(root)
    (root/'images').mkdir(parents=True);(root/'labels').mkdir();rng=np.random.default_rng(123)
    for i in range(80):
        img=rng.integers(0,150,size=(128,128),dtype=np.uint8);label=''
        if i%2==0:cv2.rectangle(img,(35,40),(75,88),220,-1);label='0 0.4296875 0.5 0.3125 0.375\n'
        cv2.imwrite(str(root/'images'/f'{i:03}.png'),img);(root/'labels'/f'{i:03}.txt').write_text(label)
    print('Synthetic only:',root)
if __name__=='__main__':main()
