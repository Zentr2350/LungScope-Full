"""Evaluate frozen checkpoints on one explicit split, producing per-image results."""
import argparse
import json
from pathlib import Path
import torch
from .models import create_model
from .train import ROOT, seed_everything, file_sha, evaluate
from .data import loader
from .metrics import segmentation_loss


def load_run(name, device):
    out = ROOT/'experiments'/name
    config = json.loads((out/'run.json').read_text('utf8'))
    c = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    model = create_model(config['model'])
    model.load_state_dict(c['model'], strict=True)
    return model.to(device).eval(), config['task'], config, file_sha(out/'best.pt')


def load_original(task, device):
    name = {'classification': 'checkpoint_248.pt', 'lungs': 'checkpointUnet_39.pt', 'lesions': 'checkpointUnetCovid_49.pt'}[task]
    path = ROOT/'models/original'/name
    if task == 'classification':
        m = create_model('custom_resnet34')
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'], strict=True)
    else:
        with path.open('rb') as f:
            m = torch.jit.load(f, map_location='cpu')
    return m.to(device).eval(), task, dict(model='original_'+task, initialization='provided checkpoint; original split indices unavailable'), file_sha(path)


def run(name, split='Val', device='cuda', original_task=None):
    seed_everything(42)
    dev = torch.device(device)
    model, task, config, sha = load_original(original_task, dev) if original_task else load_run(name, dev)
    out = ROOT/'experiments'/name
    out.mkdir(parents=True, exist_ok=True)
    criterion = torch.nn.CrossEntropyLoss() if task == 'classification' else segmentation_loss
    result = evaluate(model, loader(ROOT/'data/processed', task, split, 32, 42), task, dev, criterion,
                      out/(split.lower()+'_predictions.csv'))
    result.update(split=split, task=task, checkpoint_sha256=sha, config=config,
                  note='Public partition; patient independence of legacy checkpoints is not established')
    (out/(split.lower()+'_metrics.json')).write_text(json.dumps(result, indent=2, ensure_ascii=False), 'utf8')
    print(json.dumps({k:v for k,v in result.items() if k != 'config'}), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--split', choices=['Val', 'Test'], default='Val')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--original-task', choices=['classification', 'lungs', 'lesions'])
    args = p.parse_args(); run(args.name, args.split, args.device, args.original_task)
