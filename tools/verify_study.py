"""Independently recompute published metrics and validate run artifacts."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def close(a, b, label):
    if not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
        raise AssertionError((label, a, b))


def main():
    completed = json.loads((ROOT/'experiments/study_complete.json').read_text('utf8'))
    meta = json.loads((ROOT/'data/processed/metadata.json').read_text('utf8'))
    metadata_versions = {sha(ROOT/'data/processed/metadata.json'): meta}
    for path in (ROOT/'reports/data_versions').glob('*metadata.json'):
        metadata_versions[sha(path)] = json.loads(path.read_text('utf8'))
    for name, value in meta['caches'].items():
        assert sha(ROOT/'data/processed'/name) == value, name
    source_dirs = [ROOT/'training']+list((ROOT/'research').glob('experiment_code_*/training'))
    all_source_hashes = {sha(p) for top in source_dirs for p in top.glob('*.py')}
    all_source_hashes.add(sha(ROOT/'lungscope/inference/network.py'))
    manifest = list(csv.DictReader((ROOT/'data/processed/manifest.csv').open(encoding='utf8')))
    seen = {}
    for row in manifest:
        h = row['pixels_sha256']
        if h in seen:
            assert seen[h] == row['split'], 'Cross-task partition leakage'
        seen[h] = row['split']
    areas = {}
    for task in ['lungs', 'lesions']:
        a = np.load(ROOT/f'data/processed/{task}_masks.npy', mmap_mode='r')
        areas[task] = a.sum((1, 2))
    labels = np.load(ROOT/'data/processed/lungs_labels.npy')
    report = dict(cache_hashes_verified=len(meta['caches']), cross_task_partitions_disjoint=True, runs={})
    names = completed['runs']+['original_classification', 'original_lungs', 'original_lesions']
    for name in names:
        out = ROOT/'experiments'/name
        if (out/'completed.json').exists():
            c = json.loads((out/'completed.json').read_text('utf8'))
            config = json.loads((out/'run.json').read_text('utf8'))
            assert config['dataset_metadata_sha256'] in metadata_versions
            data_version = metadata_versions[config['dataset_metadata_sha256']]
            data_task = 'lungs' if config['task'] == 'classification' else config['task']
            assert config['train_samples'] == sum(meta['counts'][data_task]['Train'].values())
            assert config['validation_samples'] == sum(meta['counts'][data_task]['Val'].values())
            for key, value in data_version['caches'].items():
                if key.startswith(('lungs_', 'classifier_')) and data_task == 'lungs':
                    assert value == meta['caches'][key], 'Previously trained lung data changed'
            for suffix in ['best', 'last']:
                assert sha(out/(suffix+'.pt')) == c[suffix+'_sha256']
            for p, h in config['code_sha256'].items():
                assert h in all_source_hashes, (name, p, h)
            history = json.loads((out/'history.json').read_text('utf8'))
            assert len(history) == config['epochs']
            best = max(history, key=lambda x:x['validation'][config['selection_metric']])
            assert best['epoch'] == c['best_epoch']
            close(best['validation'][config['selection_metric']], c['best_metric'], name)
        for split in ['Val', 'Test']:
            result = json.loads((out/(split.lower()+'_metrics.json')).read_text('utf8'))
            rows = list(csv.DictReader((out/(split.lower()+'_predictions.csv')).open(encoding='utf8')))
            task = result['task']; source = 'lungs' if task == 'classification' else task
            indices = np.load(ROOT/f'data/processed/{source}_{split.lower()}_indices.npy')
            assert [int(r['index']) for r in rows] == indices.tolist()
            assert len(rows) == result['n']
            if task == 'classification':
                matrix = np.zeros((3, 3), dtype=int)
                for row in rows:
                    idx = int(row['index']); ref = int(row['reference']); pred = int(row['prediction'])
                    assert labels[idx] == ref and 0 <= pred < 3
                    matrix[ref, pred] += 1
                    assert abs(sum(float(row[k]) for k in ['probability_normal', 'probability_non_covid', 'probability_covid'])-1.) < 1e-6
                assert matrix.tolist() == result['matrix']
                close(np.trace(matrix)/matrix.sum(), result['accuracy'], name)
                f1 = []
                for k in range(3):
                    denominator = matrix[k].sum()+matrix[:, k].sum()
                    f1.append(2*matrix[k, k]/denominator if denominator else 0.)
                close(sum(f1)/3, result['macro_f1'], name)
            else:
                dices, ious, positives, positive_ious, empty_areas = [], [], [], [], []
                for row in rows:
                    idx = int(row['index']); a = float(row['predicted_area']); b = float(row['reference_area']); inter = float(row['intersection'])
                    assert b == areas[task][idx]
                    assert 0 <= inter <= min(a, b) <= 256*256
                    d = 2*inter/(a+b) if a+b else 1.
                    i = inter/(a+b-inter) if a+b-inter else 1.
                    close(d, float(row['dice']), name); close(i, float(row['iou']), name)
                    dices.append(d); ious.append(i)
                    if b:
                        positives.append(d); positive_ious.append(i)
                    else:
                        empty_areas.append(a)
                close(np.mean(dices), result['dice'], name)
                close(np.mean(ious), result['iou'], name)
                close(np.mean(positives), result['positive_dice'], name)
                close(np.mean(positive_ious), result['positive_iou'], name)
                if empty_areas:
                    close(np.mean(empty_areas), result['empty_reference_mean_predicted_pixels'], name)
        report['runs'][name] = dict(metrics_recomputed=True, counts_and_labels_verified=True, checkpoints_verified=(out/'completed.json').exists())
    selected = ROOT/'experiments/selection.json'
    report['selection_saved_before_test'] = all(selected.stat().st_mtime <= (ROOT/'experiments'/name/'test_metrics.json').stat().st_mtime for name in names)
    assert report['selection_saved_before_test']
    report['status'] = 'passed'
    (ROOT/'reports/study_verification.json').write_text(json.dumps(report, indent=2), 'utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
