import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
from rsna.preprocess import read_gray,transform
from rsna.common import read_json,checkpoint_path,digest

def predict_image(model,gray,info,conf,device):
    cfg=info['train']; img=transform(gray,info['preprocess']); r=model.predict(cv2.cvtColor(img,cv2.COLOR_GRAY2BGR),imgsz=cfg['imgsz'],conf=conf,iou=cfg['iou'],max_det=cfg['max_det'],device=device,rect=False,half=False,verbose=False)[0]
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    # Keep confidence labels legible when the viewer scales two films side by side.
    scale = max(0.45, max(gray.shape) / 930)
    stroke = max(1, round(3 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    orange = (43, 143, 255)
    for box, score in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        x, y, right, bottom = map(int, box)
        cv2.rectangle(out, (x, y), (right, bottom), orange, stroke, cv2.LINE_AA)
        label = f'{score:.0%}'
        (w, h), baseline = cv2.getTextSize(label, font, scale, stroke)
        pad = 2 * stroke
        left = max(0, min(x, out.shape[1] - w - 2 * pad))
        top = max(0, y - h - baseline - 2 * pad)
        cv2.rectangle(out, (left, top), (left + w + 2 * pad, top + h + baseline + 2 * pad), orange, -1)
        cv2.putText(out, label, (left + pad, top + h + pad), font, scale, (30, 23, 12), stroke, cv2.LINE_AA)
    return img,out,len(r.boxes)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('prediction.png'));p.add_argument('--conf',type=float);p.add_argument('--device',default='0');a=p.parse_args();info=read_json(a.run/'run.json');conf=a.conf if a.conf is not None else read_json(a.run/'val/metrics.json')['confidence'];checkpoint=checkpoint_path(a.run);assert digest(checkpoint)==info['checkpoint_sha256'];model=YOLO(str(checkpoint));_,out,n=predict_image(model,read_gray(a.image),info,conf,a.device);a.out.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(a.out),out);print(f'{n} candidate regions. Educational use only.')
if __name__=='__main__':main()
