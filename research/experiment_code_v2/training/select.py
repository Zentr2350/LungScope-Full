"""Freeze deployment choice from validation metrics before Test evaluation."""
import json
from .train import ROOT, file_sha


def select():
    protocol = json.loads((ROOT/'training/protocol.json').read_text('utf8'))
    extension_path = ROOT/'training/study_extension.json'
    extension = json.loads(extension_path.read_text('utf8')) if extension_path.exists() else None
    if extension:
        for run in extension['runs']:
            if not (ROOT/'experiments'/run['name']/'completed.json').exists():
                raise RuntimeError('Test is blocked until the predeclared 32-epoch comparison completes')
    path = ROOT/'experiments/selection.json'
    if path.exists():
        raise FileExistsError('A choice is already frozen; do not overwrite it after viewing Test')
    result = dict(protocol_sha256=file_sha(ROOT/'training/protocol.json'), selection_split='Val', tasks={})
    if extension:
        result['extension_sha256'] = file_sha(extension_path)
    for task, spec in protocol['tasks'].items():
        metric = 'macro_f1' if task == 'classification' else 'positive_dice' if task == 'lesions' else 'dice'
        original_name = 'original_'+task
        original = json.loads((ROOT/'experiments'/original_name/'val_metrics.json').read_text('utf8'))
        names = [f'{task}_{name}' for name in spec['models']]
        if extension and task == 'classification':
            names = [s['name'] for s in extension['runs']]
        names += [p['name'] for p in protocol['fine_tuning'] if p['task'] == task]
        ranked = sorted([(name, json.loads((ROOT/'experiments'/name/'val_metrics.json').read_text('utf8'))) for name in names],
                        key=lambda v: v[1][metric], reverse=True)
        eligible = []
        details = []
        for name, m in ranked:
            gains = m[metric]-original[metric]
            if task == 'classification':
                guard = all(new >= old-.01 for new, old in zip(m['recall'], original['recall']))
            else:
                guard = m['positive_dice'] >= original['positive_dice']-.005
                if original['empty_reference_mean_predicted_pixels'] is not None:
                    guard = guard and m['empty_reference_mean_predicted_pixels'] <= original['empty_reference_mean_predicted_pixels']+.01*256*256
            accepted = gains > .001 and guard
            details.append(dict(name=name, metric=m[metric], improvement=gains, guard_passed=guard,
                                eligible=accepted, checkpoint_sha256=m['checkpoint_sha256']))
            if accepted:
                eligible.append(name)
        winner = eligible[0] if eligible else original_name
        result['tasks'][task] = dict(metric=metric, original_metric=original[metric],
                                    selected=winner, changed=bool(eligible), candidates=details,
                                    original_checkpoint_sha256=original['checkpoint_sha256'])
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), 'utf8')
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    select()
