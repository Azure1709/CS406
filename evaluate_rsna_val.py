"""Evaluate M0-M6 variants on the labeled RSNA_val YOLO dataset."""
import argparse
import csv
import os
from pathlib import Path
import yaml

# Must be set before importing rsna.evaluation, which imports Ultralytics.
os.environ['YOLO_CONFIG_DIR'] = str(Path(__file__).resolve().parent / '.ultralytics')

from rsna.common import digest, read_json, write_json, write_yaml
from rsna.evaluation import run_eval
from rsna.search import COMBINATIONS


def read_labels(path):
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != '0':
            raise ValueError(f'Expected class-0 YOLO box in {path}: {line!r}')
        x, y, w, h = map(float, fields[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f'Invalid normalized box in {path}: {line!r}')
        if x-w/2 < -1e-6 or y-h/2 < -1e-6 or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6:
            raise ValueError(f'Box extends beyond image in {path}: {line!r}')
        boxes.append([x, y, w, h])
    return boxes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('../RSNA_val/RSNA_val'))
    p.add_argument('--runs', type=Path, default=Path('runs/m06'))
    p.add_argument('--out', type=Path, default=Path('runs/m06/RSNA_val_results'))
    p.add_argument('--checkpoint', type=Path, help='Evaluate this checkpoint directly with fixed preprocessing settings; no selection.json required')
    p.add_argument('--config', type=Path, default=Path('config.yaml'))
    p.add_argument('--confidence', type=float, default=0.25, help='Fixed confidence threshold in direct-checkpoint mode')
    p.add_argument('--example-image', type=Path, help='Export one annotated example per method for this image ID or image path')
    p.add_argument('--export-only', action='store_true', help='Export images from saved predictions without running evaluation')
    p.add_argument('--device', default='0')
    a = p.parse_args()

    dataset = a.dataset.resolve()
    image_dir = dataset / 'images' / 'val'
    label_dir = dataset / 'labels' / 'val'
    if not image_dir.is_dir() or not label_dir.is_dir():
        p.error(f'Expected images/val and labels/val under {dataset}')
    images = sorted(x for x in image_dir.iterdir() if x.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    labels = {x.stem: x for x in label_dir.glob('*.txt')}
    if not images:
        p.error(f'No supported images found in {image_dir}')
    if {x.stem for x in images} != set(labels):
        raise ValueError('Image and label IDs do not match exactly; refusing partial evaluation')

    out = a.out.resolve()
    example_id = None
    if a.example_image:
        example_id = a.example_image.stem
        if example_id not in {x.stem for x in images}:
            p.error(f'Example image ID not found in dataset: {example_id}')
    if a.export_only:
        if not example_id:
            p.error('--export-only requires --example-image')
        import cv2
        from rsna.preprocess import read_gray, transform
        from ultralytics import YOLO
        methods = sorted(x for x in out.iterdir() if x.is_dir() and (x/'predictions.json').is_file())
        if not methods:
            p.error(f'No saved predictions found under {out}; run evaluation first')
        source_path = next(x for x in images if x.stem == example_id)
        example_dir = out / 'examples'
        example_dir.mkdir(parents=True, exist_ok=True)
        for method_dir in methods:
            run_info = read_json(out/'_runs'/method_dir.name/'run.json')
            gray = transform(read_gray(source_path), run_info['preprocess'])
            base_canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            gt_canvas = base_canvas.copy()
            pred_canvas = base_canvas.copy()
            h, w = gray.shape
            label_path = label_dir / f'{example_id}.txt'
            for line in label_path.read_text(encoding='utf-8').splitlines():
                cls, cx, cy, bw, bh = map(float, line.split())
                p1=(round((cx-bw/2)*w),round((cy-bh/2)*h)); p2=(round((cx+bw/2)*w),round((cy+bh/2)*h))
                cv2.rectangle(gt_canvas,p1,p2,(0,255,0),2)
                cv2.putText(gt_canvas,f'GT class {int(cls)}',(p1[0],max(18,p1[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            model = YOLO(run_info['checkpoint'])
            pred_result = model.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), imgsz=run_info['train']['imgsz'], device=a.device, conf=0.15, iou=run_info['train']['iou'], max_det=run_info['train']['max_det'], half=False, verbose=False)[0]
            for box in pred_result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].detach().cpu().tolist()
                conf = float(box.conf[0].detach().cpu())
                p1=(round(x1),round(y1)); p2=(round(x2),round(y2))
                cv2.rectangle(pred_canvas,p1,p2,(0,0,255),2)
                cv2.putText(pred_canvas,f'Prediction {conf:.2f}',(p1[0],max(18,p1[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
            cv2.imwrite(str(example_dir/f'{method_dir.name}_{example_id}_original.jpg'),base_canvas)
            cv2.imwrite(str(example_dir/f'{method_dir.name}_{example_id}_groundtruth.jpg'),gt_canvas)
            cv2.imwrite(str(example_dir/f'{method_dir.name}_{example_id}_prediction.jpg'),pred_canvas)
        print(f'Exported {len(methods)*2} images to {example_dir}; evaluation was skipped.')
        return
    prepared = out / '_prepared'
    raw = prepared / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for image in images:
        records.append(dict(
            id=image.stem,
            source=str(image.resolve()),
            label_source=str(labels[image.stem].resolve()),
            split='test',
            split_group=image.stem,
            boxes=read_labels(labels[image.stem]),
        ))

    # Ultralytics derives labels beside these image paths for the raw M0 pass.
    write_yaml(raw / 'data.yaml', dict(
        path=str(dataset), train='images/val', val='images/val', test='images/val',
        names={0: 'lung_opacity'},
    ))
    write_json(prepared / 'manifest.json', dict(
        source=str(dataset), stats={'test': {'images': len(records), 'positive': sum(bool(r['boxes']) for r in records), 'negative': sum(not r['boxes'] for r in records)}},
        records=records,
    ))

    if a.checkpoint:
        checkpoint = a.checkpoint.resolve()
        if not checkpoint.is_file():
            p.error(f'Checkpoint not found: {checkpoint}')
        if not 0 < a.confidence <= 1:
            p.error('--confidence must be in (0, 1]')
        cfg = yaml.safe_load(a.config.read_text(encoding='utf-8'))['train']
        eval_cfg = {k: cfg[k] for k in ('imgsz', 'batch', 'workers', 'conf', 'iou', 'max_det')}
        defaults = {
            'M0': [dict(name='raw')],
            'M1': [dict(name='he')],
            'M2': [dict(name='clahe', clip=2., tile=8)],
            'M3': [dict(name='gamma', gamma=.7)],
            'M4': [dict(name='wavelet', family='haar', level=1, gain=1.2)],
            'M5': [dict(name='homomorphic', low=.8, high=1.2, cutoff=.06, c=1.)],
        }
        variants = [(m, defaults[m]) for m in defaults]
        for index, pair in enumerate(COMBINATIONS, 1):
            name = f'M6_{index}_{pair[0]}_{pair[1]}'
            variants.append((name, defaults[pair[0]] + defaults[pair[1]]))
        ck_sha = digest(checkpoint)
        print(f'Checkpoint: {checkpoint}\nSHA256: {ck_sha}\nFixed confidence: {a.confidence}')
        print('Using fixed defaults; this mode does not tune parameters on RSNA_val.')
        rows = []
        for method, steps in variants:
            run = out / '_runs' / method
            run.mkdir(parents=True, exist_ok=True)
            run_info = dict(
                method=method, preprocess=steps, train=eval_cfg,
                checkpoint=str(checkpoint), checkpoint_sha256=ck_sha,
            )
            info_path = run / 'run.json'
            result_dir = out / method
            metrics_path = result_dir / 'metrics.json'
            predictions_path = result_dir / 'predictions.json'
            errors_path = result_dir / 'errors.json'
            completed = False
            if info_path.is_file() and read_json(info_path) == run_info and all(
                path.is_file() for path in (metrics_path, predictions_path, errors_path)
            ):
                prior = {r['id']: r for r in read_json(predictions_path)}
                expected = {r['id']: [[b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2] for b in r['boxes']] for r in records}
                completed = set(prior) == set(expected) and all(prior[k]['gt'] == expected[k] for k in expected)
            if completed:
                print(f'SKIP completed {method}; resuming with next method', flush=True)
                result = read_json(metrics_path)
            else:
                write_json(info_path, run_info)
                result = run_eval(run, prepared, 'test', a.device, a.confidence, result_dir)
            rows.append(dict(method=method, preprocessing=str(steps), confidence=a.confidence, **{k: result.get(k) for k in (
                'map50_95', 'map50', 'map75', 'precision', 'recall', 'f1', 'rsna_score',
                'negative_alert_rate', 'fp_per_image', 'tp', 'fp', 'fn',
                'preprocessing_ms_median', 'inference_ms_median', 'end_to_end_ms_median',
            )}))
            if example_id:
                import cv2
                from rsna.preprocess import read_gray, transform
                from ultralytics import YOLO
                from rsna.common import write_json
                preview_model = YOLO(str(checkpoint))
                source_path = next(x for x in images if x.stem == example_id)
                gray = transform(read_gray(source_path), steps)
                pred = preview_model.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), imgsz=cfg['imgsz'], device=a.device, conf=a.confidence, iou=eval_cfg['iou'], max_det=eval_cfg['max_det'], half=False, verbose=False)[0]
                rendered = pred.plot()
                example_dir = out / 'examples'
                example_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(example_dir / f'{method}_{example_id}.jpg'), rendered)
    else:
        selection = read_json(a.runs / 'selection.json')
        rows = []
        for method in selection['methods']:
            run = a.runs / method
            threshold = selection['confidence'][method]
            result = run_eval(run, prepared, 'test', a.device, threshold, out / method)
            rows.append(dict(method=method, confidence=threshold, **{k: result.get(k) for k in (
                'map50_95', 'map50', 'map75', 'precision', 'recall', 'f1', 'rsna_score',
                'negative_alert_rate', 'fp_per_image', 'tp', 'fp', 'fn',
                'preprocessing_ms_median', 'inference_ms_median', 'end_to_end_ms_median',
            )}))

    summary = out / 'summary.csv'
    with summary.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Evaluated {len(images)} images; summary: {summary}')


if __name__ == '__main__':
    main()
