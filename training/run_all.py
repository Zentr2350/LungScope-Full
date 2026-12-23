"""Execute the predeclared study; retain stdout and stop on any failed run."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .train import ROOT, file_sha


def command(args, log):
    print('RUN', ' '.join(args), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf8') as f:
        subprocess.run([sys.executable, '-u', '-X', 'utf8', *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def run(device):
    p = ROOT/'training/protocol.json'
    protocol = json.loads(p.read_text('utf8'))
    lock = ROOT/'experiments/protocol_frozen.json'
    frozen = dict(protocol=protocol, protocol_sha256=file_sha(p))
    if lock.exists():
        if json.loads(lock.read_text('utf8')) != frozen:
            raise RuntimeError('Protocol changed after execution began')
    else:
        lock.write_text(json.dumps(frozen, indent=2), 'utf8')
    logs = ROOT/'experiments/logs'
    all_names = []
    for task, spec in protocol['tasks'].items():
        for model in spec['models']:
            all_names.append(dict(task=task, model=model, name=f'{task}_{model}', init=None,
                                  **{k:spec[k] for k in ['epochs', 'batch_size', 'lr']}))
    all_names.extend(protocol['fine_tuning'])
    for spec in all_names:
        name = spec['name']; out = ROOT/'experiments'/name
        if not (out/'completed.json').exists():
            args = ['-m', 'training.train', '--task', spec['task'], '--model', spec['model'],
                    '--name', name, '--epochs', str(spec['epochs']), '--batch-size', str(spec['batch_size']),
                    '--lr', str(spec['lr']), '--seed', str(protocol['seed']), '--device', device]
            if spec['init']:
                args += ['--init', spec['init']]
            if (out/'last.pt').exists():
                args += ['--resume']
            command(args, logs/(name+'.log'))
        if not (out/'val_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--split', 'Val', '--device', device], logs/(name+'.log'))
    for task in protocol['tasks']:
        name = 'original_'+task
        if not (ROOT/'experiments'/name/'val_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--original-task', task, '--split', 'Val', '--device', device], logs/(name+'.log'))
    if (ROOT/'training/study_extension.json').exists():
        from .complete_study import complete
        complete(device)
        return
    # Freeze choice based on Val first; only then disclose Test metrics.
    command(['-m', 'training.select'], logs/'selection.log')
    for spec in all_names:
        name = spec['name']
        if not (ROOT/'experiments'/name/'test_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--split', 'Test', '--device', device], logs/(name+'.log'))
    for task in protocol['tasks']:
        name = 'original_'+task
        if not (ROOT/'experiments'/name/'test_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--original-task', task, '--split', 'Test', '--device', device], logs/(name+'.log'))
    (ROOT/'experiments/study_complete.json').write_text(json.dumps(dict(status='complete', runs=[s['name'] for s in all_names], protocol_sha256=file_sha(p)), indent=2), 'utf8')
    print('STUDY COMPLETE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    run(p.parse_args().device)
