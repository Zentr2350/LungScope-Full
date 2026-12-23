"""Run exported application models on the complete fixed Test partition."""
import json
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.train import seed_everything, evaluate, file_sha
from training.data import loader
from training.metrics import segmentation_loss
from lungscope.inference.engine import Engine
import torch


def run(device):
    seed_everything(42)
    engine = Engine(device); engine.load()
    active = json.loads((ROOT/'models/active.json').read_text('utf8'))['models']
    out = ROOT/'reports/deployed'
    out.mkdir(parents=True, exist_ok=True)
    result = dict(device=device, tasks={})
    for task, model in [('classification', engine.classifier), ('lungs', engine.lung_model), ('lesions', engine.lesion_model)]:
        criterion = torch.nn.CrossEntropyLoss() if task == 'classification' else segmentation_loss
        m = evaluate(model, loader(ROOT/'data/processed', task, 'Test', 32, 42), task, engine.device, criterion,
                     out/(task+'_predictions.csv'))
        reference = json.loads((ROOT/'experiments'/active[task]['run']/'test_metrics.json').read_text('utf8'))
        keys = ['accuracy', 'macro_f1'] if task == 'classification' else ['dice', 'iou', 'positive_dice', 'positive_iou']
        differences = {k: m[k]-reference[k] for k in keys}
        if max(abs(x) for x in differences.values()) > .0001:
            raise AssertionError(f'Exported model metrics differ materially: {task} {differences}')
        m.update(task=task, split='Test', checkpoint_sha256=active[task]['sha256'], model=active[task])
        (out/(task+'_metrics.json')).write_text(json.dumps(m, indent=2, ensure_ascii=False), 'utf8')
        result['tasks'][task] = dict(n=m['n'], difference_from_checkpoint=differences, active_sha256=active[task]['sha256'])
        print(task, m, flush=True)
    result['status'] = 'passed'
    (ROOT/'reports/deployment_check.json').write_text(json.dumps(result, indent=2), 'utf8')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    run(p.parse_args().device)
