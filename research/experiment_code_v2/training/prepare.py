"""Validate the frozen COVID-QU-Ex archive and build deterministic disk caches.

No random split is drawn. Official Test takes precedence over Val and Train
when byte-identical decoded image pixels occur in multiple partitions.
All decisions, paths, raw pixel hashes and resulting counts are persisted.
"""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('Normal', 'Non-COVID', 'COVID-19')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(root=ROOT):
    archive = root/'data/raw/covidqu-v7.zip'
    expected = '2a91b372cdd104d05d472f79dc446dc9bb7e3ccc26f513cf971f64cabc151333'
    actual = sha(archive)
    if actual != expected:
        raise ValueError(f'Unexpected archive version: {actual}')
    out = root/'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    records, exclusions = [], []
    cv2.setNumThreads(1)
    with zipfile.ZipFile(archive) as z:
        # A shared priority across both tasks prevents a Test image of one
        # component from influencing validation/selection of another component.
        global_parts = {}
        global_hashes = {}
        priority = {'Test': 0, 'Val': 1, 'Train': 2}
        all_images = sorted(n for n in z.namelist() if '/images/' in n and n.endswith('.png')
                            and n.startswith(('Lung Segmentation Data/', 'Infection Segmentation Data/')))
        for n in all_images:
            image = np.asarray(Image.open(io.BytesIO(z.read(n))).convert('L'))
            h = hashlib.sha256(image.tobytes()).hexdigest()
            split = n.split('/')[-4]
            global_hashes[n] = h
            previous = global_parts.get(h)
            if previous is None or priority[split] < priority[previous['split']]:
                global_parts[h] = dict(split=split, file=n)
        for task, group, mask_name in [('lungs', 'Lung', 'lung masks'), ('lesions', 'Infection', 'infection masks')]:
            items = [n for n in z.namelist() if n.startswith(group+' Segmentation Data/') and '/images/' in n and n.endswith('.png')]
            items.sort(key=lambda n: ({'Test': 0, 'Val': 1, 'Train': 2}[n.split('/')[-4]], n))
            xs, ys, seg, seen = [], [], [], {}
            task_records = []
            for n in items:
                raw = z.read(n)
                image = np.asarray(Image.open(io.BytesIO(raw)).convert('L'))
                if image.shape != (256, 256):
                    raise ValueError(f'Unexpected image shape: {n} {image.shape}')
                pixsha = hashlib.sha256(image.tobytes()).hexdigest()
                split, cls = n.split('/')[-4], n.split('/')[-3]
                if global_parts[pixsha]['split'] != split:
                    exclusions.append(dict(task=task, file=n, kept=global_parts[pixsha]['file'], reason='global_partition_priority'))
                    continue
                if pixsha in seen:
                    previous = seen[pixsha]
                    if previous['class_name'] != cls:
                        raise ValueError(f'Conflicting duplicate labels: {n}')
                    exclusions.append(dict(task=task, file=n, kept=previous['file'], reason='identical_decoded_pixels'))
                    continue
                mask_path = n.replace('/images/', '/'+mask_name+'/')
                mask = np.asarray(Image.open(io.BytesIO(z.read(mask_path))).convert('L')) >= 128
                if mask.shape != (256, 256):
                    raise ValueError(mask_path)
                index = len(xs)
                xs.append(image)
                seg.append(mask.astype(np.uint8))
                ys.append(CLASSES.index(cls))
                row = dict(task=task, index=index, split=split, class_name=cls,
                           class_id=CLASSES.index(cls), file=n, mask=mask_path,
                           pixels_sha256=pixsha, image_sha256=hashlib.sha256(raw).hexdigest())
                seen[pixsha] = row
                task_records.append(row)
                if index % 5000 == 0:
                    print(task, index, flush=True)
            x = np.stack(xs)
            np.save(out/(task+'_images.npy'), x)
            np.save(out/(task+'_masks.npy'), np.stack(seg))
            np.save(out/(task+'_labels.npy'), np.asarray(ys, dtype=np.int64))
            if task == 'lungs':
                # Exactly the same CLAHE, Pillow interpolation and zero masking as inference.
                cache = np.empty((len(x), 240, 240), np.uint8)
                clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))
                for i, image in enumerate(x):
                    cache[i] = np.asarray(Image.fromarray(clahe.apply(image)).resize((240, 240), Image.Resampling.BILINEAR))
                np.save(out/'classifier_images.npy', cache)
            for split in ['Train', 'Val', 'Test']:
                np.save(out/f'{task}_{split.lower()}_indices.npy', np.asarray([r['index'] for r in task_records if r['split'] == split], dtype=np.int64))
            records.extend(task_records)
            print(task, dict(Counter(r['split'] for r in task_records)), flush=True)
    with (out/'manifest.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)
    with (out/'excluded_duplicates.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'file', 'kept', 'reason']); w.writeheader(); w.writerows(exclusions)
    info = dict(archive_sha256=actual, class_order=CLASSES,
                split_policy='official partitions; exact decoded-pixel deduplication across both tasks; Test > Val > Train',
                patient_grouping='not available in published archive',
                counts={task: {split: dict(Counter(r['class_name'] for r in records if r['task'] == task and r['split'] == split))
                               for split in ['Train', 'Val', 'Test']} for task in ['lungs', 'lesions']},
                excluded_duplicates=len(exclusions),
                caches={p.name: sha(p) for p in out.glob('*.npy')})
    (out/'metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), 'utf8')
    print(json.dumps(info['counts'], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=ROOT)
    prepare(p.parse_args().root.resolve())
