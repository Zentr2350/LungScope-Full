"""Train a complete run; select checkpoint only on Val, never on Test."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import loader, prepare_batch
from .metrics import classification_metrics, segmentation_scores, segmentation_loss
from .models import create_model, CLASSIFIERS, SEGMENTERS

ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def file_sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def installed_versions():
    versions = {}
    for name in ['torchvision', 'Pillow', 'opencv-python', 'opencv-python-headless', 'PyQt5']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


@torch.inference_mode()
def evaluate(model, batches, task, device, criterion, save=None):
    model.eval()
    rows = []; truths = []; predictions = []
    total_loss = n = 0
    for x, y, indices in batches:
        x, y = prepare_batch(x, y, task, device)
        output = model(x)  # Metrics and model selection use full FP32 inference.
        loss = criterion(output, y)
        if not torch.isfinite(loss) or not torch.isfinite(output).all():
            raise FloatingPointError('Non-finite validation output')
        total_loss += float(loss)*len(x); n += len(x)
        if task == 'classification':
            public = torch.tensor([0, 2, 1], device=device)
            prob = output.softmax(1)
            raw = output.argmax(1)
            truth = public[y].tolist(); pred = public[raw].tolist()
            truths.extend(truth); predictions.extend(pred)
            for idx, ref, p, probs in zip(indices.tolist(), truth, pred, prob.tolist()):
                rows.append(dict(index=idx, reference=ref, prediction=p,
                                 probability_normal=probs[0], probability_non_covid=probs[2], probability_covid=probs[1]))
        else:
            d, iou, a, b, inter = segmentation_scores(output, y)
            for values in zip(indices.tolist(), d.tolist(), iou.tolist(), a.tolist(), b.tolist(), inter.tolist()):
                rows.append(dict(zip(['index', 'dice', 'iou', 'predicted_area', 'reference_area', 'intersection'], values)))
    result = classification_metrics(truths, predictions) if task == 'classification' else dict(
        n=n, dice=float(np.mean([r['dice'] for r in rows])), iou=float(np.mean([r['iou'] for r in rows])),
        empty_reference_count=sum(r['reference_area'] == 0 for r in rows), mask_threshold=.5)
    if task != 'classification':
        positive = [r for r in rows if r['reference_area'] > 0]
        empty = [r for r in rows if r['reference_area'] == 0]
        result['positive_dice'] = float(np.mean([r['dice'] for r in positive])) if positive else None
        result['positive_iou'] = float(np.mean([r['iou'] for r in positive])) if positive else None
        result['positive_count'] = len(positive)
        result['empty_reference_mean_predicted_pixels'] = float(np.mean([r['predicted_area'] for r in empty])) if empty else None
    result['loss'] = total_loss/n
    if save:
        with Path(save).open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    return result


def train(args):
    seed_everything(args.seed)
    task = args.task
    if (task == 'classification') != (args.model in CLASSIFIERS):
        raise ValueError('Architecture/task mismatch')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    out = ROOT/'experiments'/args.name
    out.mkdir(parents=True, exist_ok=True)
    if (out/'run.json').exists() and not args.resume:
        raise FileExistsError(f'Run exists: {out}; choose a new --name or --resume')
    processed = ROOT/'data/processed'
    config = vars(args).copy()
    config.update(optimizer='Adam', betas=[.9, .999], weight_decay=0,
                  scheduler='CosineAnnealingLR', min_lr=args.lr*.01,
                  selection_metric='macro_f1' if task == 'classification' else 'positive_dice' if task == 'lesions' else 'dice',
                  input_size=240 if task == 'classification' else 256,
                  amp_dtype='bfloat16' if device.type == 'cuda' and not args.no_amp else 'float32',
                  augmentations='independent horizontal flips p=.5; common minibatch angle U(-10,10); mask nearest',
                  validation_augmentation=False, checkpoint_selection='largest Val metric; first epoch wins ties',
                  dataset_metadata_sha256=file_sha(processed/'metadata.json'),
                  code_sha256={str(p.relative_to(ROOT)): file_sha(p) for p in [*(ROOT/'training').glob('*.py'), ROOT/'lungscope/inference/network.py'] if p.exists()},
                  environment=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                                   distributions=installed_versions(),
                                   platform=platform.platform(), device=str(device),
                                   gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None))
    model = create_model(args.model)
    if args.init:
        path = ROOT/args.init
        if args.model == 'custom_resnet34':
            state = torch.load(path, map_location='cpu', weights_only=True)['model']
        else:
            with path.open('rb') as f:
                state = torch.jit.load(f, map_location='cpu').state_dict()
        model.load_state_dict(state, strict=True)
        config['initialization_sha256'] = file_sha(path)
    else:
        config['initialization'] = 'random; no ImageNet weights'
    model.to(device=device, memory_format=torch.channels_last)
    config['parameters'] = sum(p.numel() for p in model.parameters())
    batches = loader(processed, task, 'Train', args.batch_size, args.seed, args.workers)
    valid = loader(processed, task, 'Val', args.batch_size, args.seed, args.workers)
    config.update(train_samples=len(batches.dataset), validation_samples=len(valid.dataset), batches_per_epoch=len(batches))
    if task == 'classification':
        lab = np.load(processed/'lungs_labels.npy')[batches.dataset.indices]
        raw = np.asarray([0, 2, 1])[lab]
        counts = np.bincount(raw, minlength=3)
        weights = torch.as_tensor(len(raw)/(3*counts), device=device, dtype=torch.float32)
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
        config['raw_class_counts'] = counts.tolist(); config['class_weights'] = weights.tolist()
    else:
        criterion = segmentation_loss
        config['loss'] = '.5 * BCE + .5 * mean per-image soft Dice loss; smooth=1'
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr*.01)
    start_epoch = 1; best = -float('inf'); history = []
    if args.resume:
        c = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
        previous = json.loads((out/'run.json').read_text('utf8'))
        for k in ['model', 'task', 'seed', 'epochs', 'batch_size', 'lr', 'init', 'no_amp', 'dataset_metadata_sha256', 'code_sha256']:
            if previous[k] != config[k]:
                raise ValueError(f'Resume configuration mismatch: {k}')
        model.load_state_dict(c['model']); optimizer.load_state_dict(c['optimizer']); scheduler.load_state_dict(c['scheduler'])
        start_epoch = c['epoch']+1; best = c['best_metric']; history = c['history']
        random.setstate(c['python_rng']); np.random.set_state(('MT19937', np.asarray(c['numpy_rng'][0], dtype=np.uint32), *c['numpy_rng'][1:]))
        torch.set_rng_state(c['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(c['cuda_rng'])
        batches.generator.set_state(c['loader_rng'])
    (out/'run.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), 'utf8')
    beginning = time.perf_counter()
    for epoch in range(start_epoch, args.epochs+1):
        model.train(); total = count = 0; before = time.perf_counter()
        for step, (x, y, _) in enumerate(batches, 1):
            x, y = prepare_batch(x, y, task, device, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' and not args.no_amp):
                output = model(x)
            loss = criterion(output.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite training loss at {epoch}:{step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(x); count += len(x)
            if step == 1 or step % 100 == 0:
                print(json.dumps(dict(run=args.name, epoch=epoch, step=step, steps=len(batches), loss=total/count, seconds=round(time.perf_counter()-before, 2))), flush=True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter()-before
        val = evaluate(model, valid, task, device, criterion)
        metric = val[config['selection_metric']]
        lr = optimizer.param_groups[0]['lr']; scheduler.step()
        row = dict(epoch=epoch, train_loss=total/count, validation=val, lr=lr,
                   train_seconds=train_seconds, elapsed_seconds=time.perf_counter()-beginning)
        history.append(row)
        improved = metric > best
        if improved:
            best = metric
        nr = np.random.get_state()
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          epoch=epoch, best_metric=best, history=history, config=config,
                          python_rng=random.getstate(), numpy_rng=(nr[1].tolist(), *nr[2:]),
                          torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                          loader_rng=batches.generator.get_state())
        torch.save(checkpoint, out/'last.pt')
        if improved:
            torch.save(checkpoint, out/'best.pt')
        (out/'history.json').write_text(json.dumps(history, indent=2), 'utf8')
        print(json.dumps(dict(run=args.name, epoch=epoch, validation=val, best=best, seconds=row['elapsed_seconds'])), flush=True)
    final = dict(status='complete', epochs=args.epochs, best_metric=best,
                 best_epoch=max(history, key=lambda r: r['validation'][config['selection_metric']])['epoch'],
                 best_sha256=file_sha(out/'best.pt'), last_sha256=file_sha(out/'last.pt'))
    (out/'completed.json').write_text(json.dumps(final, indent=2), 'utf8')
    print(json.dumps(final), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['classification', 'lungs', 'lesions'], required=True)
    p.add_argument('--model', choices=CLASSIFIERS+SEGMENTERS, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--init', default=None, help='Root-relative path to an original checkpoint')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    return p


if __name__ == '__main__':
    train(parser().parse_args())
