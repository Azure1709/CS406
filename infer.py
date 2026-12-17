import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
from rsna.preprocess import read_gray,transform
from rsna.common import read_json,checkpoint_path,digest

def predict_image(model,gray,info,conf,device):
    cfg=info['train']; img=transform(gray,info['preprocess']); r=model.predict(cv2.cvtColor(img,cv2.COLOR_GRAY2BGR),imgsz=cfg['imgsz'],conf=conf,iou=cfg['iou'],max_det=cfg['max_det'],device=device,rect=False,half=False,verbose=False)[0]
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for b,s in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
        x,y,X,Y=map(int,b);cv2.rectangle(out,(x,y),(X,Y),(0,90,255),2);cv2.putText(out,f'Opacity {s:.2f}',(x,max(15,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,90,255),1,cv2.LINE_AA)
    return img,out,len(r.boxes)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('prediction.png'));p.add_argument('--conf',type=float);p.add_argument('--device',default='0');a=p.parse_args();info=read_json(a.run/'run.json');conf=a.conf if a.conf is not None else read_json(a.run/'val/metrics.json')['confidence'];checkpoint=checkpoint_path(a.run);assert digest(checkpoint)==info['checkpoint_sha256'];model=YOLO(str(checkpoint));_,out,n=predict_image(model,read_gray(a.image),info,conf,a.device);a.out.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(a.out),out);print(f'{n} candidate regions. Educational use only.')
if __name__=='__main__':main()
