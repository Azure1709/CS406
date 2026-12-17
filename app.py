import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from rsna.common import read_json,checkpoint_path,digest
from infer import predict_image

st.set_page_config(page_title='CS406 - Lung Opacity',layout='wide')
st.title('Phát hiện vùng mờ phổi trên ảnh X-quang với YOLO')
st.warning('Demo hoc tap, khong dung de chan doan. Khong tai len anh co thong tin dinh danh.')
root=Path(st.sidebar.text_input('Runs directory','runs/m06')); paths=sorted(p.parent for p in root.glob('M*/run.json') if (p.parent/'val/metrics.json').is_file())
if not paths: st.info('Can huan luyen model truoc.');st.stop()
@st.cache_resource
def load(path,sha):
    if digest(path)!=sha: raise RuntimeError('Checkpoint changed')
    return YOLO(path)
chosen=st.multiselect('Model (chon toi da 2)',[str(p) for p in paths],default=[str(paths[0])],max_selections=2)
device=st.sidebar.text_input('Device','cpu');file=st.file_uploader('X-ray PNG/JPEG',type=['png','jpg','jpeg'])
if file and chosen:
    gray=cv2.imdecode(np.frombuffer(file.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE)
    if gray is None: st.error('File anh khong hop le');st.stop()
    for col,name in zip(st.columns(len(chosen)),chosen):
        with col:
            run=Path(name); info=read_json(run/'run.json'); threshold=read_json(run/'val/metrics.json')['confidence']; st.subheader(f'{info["method"]} / {info["preprocess"]}'); conf=st.slider('Confidence',0.001,1.,float(max(.001,threshold)),.001,key=name)
            model=load(str(checkpoint_path(run)),info['checkpoint_sha256']); start=time.perf_counter(); processed,out,n=predict_image(model,gray,info,conf,device); elapsed=(time.perf_counter()-start)*1000
            st.image(processed,caption='Sau preprocessing',use_container_width=True);st.image(cv2.cvtColor(out,cv2.COLOR_BGR2RGB),caption='Vung nghi ngo',use_container_width=True); st.write(f'{n} vung vuot nguong; {elapsed:.1f} ms (UI timing)')
            if n==0:st.write('Khong phat hien vung nghi ngo theo nguong hien tai.')
