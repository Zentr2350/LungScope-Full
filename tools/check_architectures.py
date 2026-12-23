"""Check every candidate and diagram dimensions against real forward passes."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from training.models import create_model, CLASSIFIERS, SEGMENTERS
from lungscope.inference.engine import Engine


def main():
    torch.manual_seed(42); torch.set_num_threads(4)
    result = dict(candidates={}, diagrams={}, active={})
    for name in CLASSIFIERS+SEGMENTERS:
        model = create_model(name).cpu().eval()
        size = 240 if name in CLASSIFIERS else 256
        shapes = {}; hooks = []
        def capture(k):
            return lambda _, a, b: shapes.update({k: dict(input=list(a[0].shape), output=list(b.shape))})
        for key, module in model.named_modules():
            if key and ('.' not in key or key.startswith(('layers.', 'encoder.', 'decoder.')) and key.count('.') == 1):
                # ModuleList itself has no forward; record its children.
                if not isinstance(module, torch.nn.ModuleList):
                    hooks.append(module.register_forward_hook(capture(key)))
        with torch.inference_mode():
            output = model(torch.zeros(1, 1, size, size))
        for hook in hooks:
            hook.remove()
        assert list(output.shape) == ([1, 3] if name in CLASSIFIERS else [1, 1, 256, 256])
        result['candidates'][name] = dict(parameters=sum(p.numel() for p in model.parameters()), output=list(output.shape), stages=shapes)
    candidates = result['candidates']
    for name, prefix in [('custom_resnet34', 'layers.'), ('resnet18', 'layer')]:
        stages = candidates[name]['stages']
        keys = [prefix+str(i) for i in range(4)] if name == 'custom_resnet34' else [prefix+str(i) for i in range(1, 5)]
        assert [stages[k]['output'] for k in keys] == [[1, 64, 60, 60], [1, 128, 30, 30], [1, 256, 15, 15], [1, 512, 8, 8]]
    for name, width in [('unet16', 16), ('custom_unet32', 32)]:
        stages = candidates[name]['stages']
        for level in range(1, 5):
            c, size = width*2**(level-1), 256//2**(level-1)
            assert stages['encoder'+str(level)]['output'] == [1, c, size, size]
            assert stages['decoder'+str(level)]['input'] == [1, c*2, size, size]
            assert stages['decoder'+str(level)]['output'] == [1, c, size, size]
        assert stages['bottleneck']['output'] == [1, width*16, 16, 16]
    def diagram(name):
        tree = ET.parse(ROOT/'docs/TeX/schemes'/name)
        return ''.join(''.join(n.get('value', '').split()) for n in tree.findall('.//mxCell'))
    d = diagram('08_network.drawio.xml')
    for text in ['R34:3,4,6,3', 'R18:2,2,2,2', '512×8×8', 'Dropout0,4', 'Linear512→3']:
        assert text in d, ('ResNet diagram', text)
    result['diagrams']['08_network'] = 'passed'
    d = diagram('13_unet.drawio.xml')
    for text in ['E1:16/32×256×256', 'E4:128/256×32×32', 'D1:32→16/64→32', 'D4:256→128/512→256', '256/512×16×16', 'sigmoid']:
        assert text in d, ('U-Net diagram', text)
    result['diagrams']['13_unet'] = 'passed'
    engine = Engine('cpu'); engine.load()
    for task, model, size in [('classification', engine.classifier, 240), ('lungs', engine.lung_model, 256), ('lesions', engine.lesion_model, 256)]:
        with torch.inference_mode():
            shape = list(model(torch.zeros(1, 1, size, size)).shape)
        result['active'][task] = dict(parameters=sum(p.numel() for p in model.parameters()), output=shape,
                                     model=engine.model_metadata[task] if engine.model_metadata else 'original')
    result['status'] = 'passed'
    (ROOT/'reports/architectures_checked.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), 'utf8')
    (ROOT/'docs/TeX/architectures.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), 'utf8')
    print(json.dumps({k:v['parameters'] for k,v in candidates.items()}))
    print('Architecture and XML dimension checks passed')


if __name__ == '__main__':
    main()
