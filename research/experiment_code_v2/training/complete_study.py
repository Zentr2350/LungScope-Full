"""Complete the predeclared extended comparison and then open Test once."""
import json
import time
from .train import ROOT, file_sha
from .run_all import command


def complete(device='cuda'):
    p = json.loads((ROOT/'training/protocol.json').read_text('utf8'))
    extension = json.loads((ROOT/'training/study_extension.json').read_text('utf8'))
    runs = [dict(task=task, model=model, name=f'{task}_{model}') for task, s in p['tasks'].items() for model in s['models']]
    runs += p['fine_tuning']
    for r in runs:
        if not (ROOT/'experiments'/r['name']/'val_metrics.json').exists():
            raise RuntimeError('First complete the initial training stage: '+r['name'])
    logs = ROOT/'experiments/logs'
    for spec in extension['runs']:
        out = ROOT/'experiments'/spec['name']
        if not (out/'completed.json').exists():
            args = ['-m', 'training.train', '--task', spec['task'], '--model', spec['model'], '--name', spec['name'],
                    '--epochs', str(spec['epochs']), '--batch-size', str(spec['batch_size']), '--lr', str(spec['lr']),
                    '--seed', str(extension['seed']), '--device', device]
            if (out/'last.pt').exists():
                args += ['--resume']
            command(args, logs/(spec['name']+'.log'))
        if not (out/'val_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', spec['name'], '--split', 'Val', '--device', device], logs/(spec['name']+'.log'))
    for task in p['tasks']:
        name = 'original_'+task
        if not (ROOT/'experiments'/name/'val_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--original-task', task, '--split', 'Val', '--device', device], logs/(name+'.log'))
    if not (ROOT/'experiments/selection.json').exists():
        command(['-m', 'training.select'], logs/'selection.log')
    runs += extension['runs']
    for spec in runs:
        name = spec['name']
        if not (ROOT/'experiments'/name/'test_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--split', 'Test', '--device', device], logs/(name+'.log'))
    for task in p['tasks']:
        name = 'original_'+task
        if not (ROOT/'experiments'/name/'test_metrics.json').exists():
            command(['-m', 'training.evaluate', '--name', name, '--original-task', task, '--split', 'Test', '--device', device], logs/(name+'.log'))
    result = dict(status='complete', runs=[s['name'] for s in runs], protocol_sha256=file_sha(ROOT/'training/protocol.json'),
                  extension_sha256=file_sha(ROOT/'training/study_extension.json'))
    (ROOT/'experiments/study_complete.json').write_text(json.dumps(result, indent=2), 'utf8')
    print('EXTENDED STUDY COMPLETE', flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    complete(p.parse_args().device)
