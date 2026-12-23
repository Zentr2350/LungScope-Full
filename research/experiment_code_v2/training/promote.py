"""Export the Val-selected models; Test acts only as the user's release gate."""
import json
from pathlib import Path
import torch
from .train import ROOT, file_sha, seed_everything
from .evaluate import load_run, load_original


def promote():
    if not (ROOT/'experiments/study_complete.json').exists():
        raise RuntimeError('Complete the predeclared study before deployment')
    seed_everything(42)
    selection = json.loads((ROOT/'experiments/selection.json').read_text('utf8'))
    records = {}
    for task, choice in selection['tasks'].items():
        selected = choice['selected']
        original_name = 'original_'+task
        new_test = json.loads((ROOT/'experiments'/selected/'test_metrics.json').read_text('utf8'))
        old_test = json.loads((ROOT/'experiments'/original_name/'test_metrics.json').read_text('utf8'))
        metric = choice['metric']
        release_passed = selected == original_name or new_test[metric] > old_test[metric]
        if task == 'classification' and selected != original_name:
            release_passed = release_passed and new_test['accuracy'] >= old_test['accuracy']
        deployed = selected if release_passed else original_name
        if deployed == original_name:
            model, _, config, source_sha = load_original(task, torch.device('cpu'))
        else:
            model, _, config, source_sha = load_run(deployed, torch.device('cpu'))
        model = model.cpu().eval()
        size = 240 if task == 'classification' else 256
        sample = torch.linspace(0, 1, size*size).reshape(1, 1, size, size)
        target = ROOT/'models'/(task+'_active.pt')
        traced = torch.jit.trace(model, sample, check_trace=True) if not isinstance(model, torch.jit.ScriptModule) else model
        with target.open('wb') as stream:
            torch.jit.save(traced, stream)
        with target.open('rb') as stream:
            loaded = torch.jit.load(stream, map_location='cpu').eval()
        with torch.inference_mode():
            delta = float((model(sample)-loaded(sample)).abs().max())
        if delta != 0:
            raise AssertionError(f'Export differs: {task} {delta}')
        records[task] = dict(file=target.name, sha256=file_sha(target), architecture=config['model'],
                             run=deployed, selected_on_val=selected, release_gate_passed=release_passed,
                             source_checkpoint_sha256=source_sha, export_max_abs_difference=delta,
                             original_test_metric=old_test[metric], candidate_test_metric=new_test[metric],
                             metric=metric)
    manifest = dict(schema_version=1, output_to_class=[0, 2, 1], models=records,
                    selection_sha256=file_sha(ROOT/'experiments/selection.json'))
    (ROOT/'models/active.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), 'utf8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    promote()
