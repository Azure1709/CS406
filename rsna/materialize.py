"""Temporary lossless images, with unchanged labels, for one evaluation split."""
from contextlib import contextmanager
from pathlib import Path
import tempfile, shutil
import cv2
from rsna.common import read_json,write_yaml
from rsna.preprocess import read_gray,transform

@contextmanager
def materialized(prepared,split,steps,work):
    prepared=Path(prepared).resolve(); raw=prepared/'raw'; work=Path(work)
    work.mkdir(parents=True,exist_ok=True)
    if steps==[{'name':'raw'}]:
        yield raw
        return
    with tempfile.TemporaryDirectory(prefix='candidate_',dir=work) as folder:
        base=Path(folder).resolve(); images=base/'images'/split; labels=base/'labels'/split
        images.mkdir(parents=True);labels.mkdir(parents=True)
        rows=[r for r in read_json(prepared/'manifest.json')['records'] if r['split']==split]
        if not rows: raise ValueError(f'Empty split {split}')
        total=len(rows)
        print(f'Preprocessing {len(steps)} step(s) for {split}: 0/{total}',flush=True)
        for index,r in enumerate(rows,1):
            ident=r['id']; dest=images/f'{ident}.png'
            source=Path(r.get('source',raw/'images'/split/f'{ident}.png'))
            x=transform(read_gray(source),steps)
            if not cv2.imwrite(str(dest),x,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError(dest)
            label_source=r.get('label_source',raw/'labels'/split/f'{ident}.txt')
            shutil.copyfile(label_source,labels/f'{ident}.txt')
            if index%250==0 or index==total:
                print(f'Preprocessing {len(steps)} step(s) for {split}: {index}/{total}',flush=True)
        # External labeled evaluation manifests point directly to their source
        # images and have no prepared raw/{train,val,test} trees. Ultralytics
        # validates every YAML split path even when only one split is requested.
        external=any('source' in r for r in rows)
        paths={s:str(images if external or s==split else raw/'images'/s) for s in ('train','val','test')}
        write_yaml(base/'data.yaml',dict(path=str(base),**paths,names={0:'lung_opacity'}))
        yield base
