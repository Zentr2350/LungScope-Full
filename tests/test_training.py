import numpy as np
import pytest
import torch
from training.models import create_model, CLASSIFIERS, SEGMENTERS
from training.metrics import classification_metrics, segmentation_scores, segmentation_loss


def test_classification_metrics_known_matrix():
    m = classification_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0])
    assert m['matrix'] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m['accuracy'] == pytest.approx(4/6)
    assert m['macro_f1'] == pytest.approx((.5+.8+2/3)/3)


def test_segmentation_empty_and_disjoint_masks():
    pred = torch.tensor([[[[0., 0.], [0., 0.]]], [[[1., 0.], [0., 0.]]], [[[1., 0.], [0., 0.]]]])
    ref = torch.tensor([[[[0., 0.], [0., 0.]]], [[[1., 0.], [0., 0.]]], [[[0., 1.], [0., 0.]]]])
    dice, iou, *_ = segmentation_scores(pred, ref)
    assert dice.tolist() == [1, 1, 0]
    assert iou.tolist() == [1, 1, 0]


@pytest.mark.parametrize('name', CLASSIFIERS+SEGMENTERS)
def test_all_models_backward_and_shape(name):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    m = create_model(name).train()
    n = 64 if name in CLASSIFIERS else 32
    x = torch.rand(2, 1, n, n)
    y = m(x)
    if name in CLASSIFIERS:
        assert y.shape == (2, 3)
        loss = torch.nn.functional.cross_entropy(y, torch.tensor([0, 2]))
    else:
        assert y.shape == (2, 1, n, n)
        loss = segmentation_loss(y, (x > .5).float())
    assert torch.isfinite(loss)
    optimizer = torch.optim.Adam(m.parameters(), lr=.001)
    old = next(m.parameters()).detach().clone()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    optimizer.step()
    assert not torch.equal(old, next(m.parameters()).detach())


def test_original_unet_state_and_output_equivalence():
    from training.train import ROOT
    m = create_model('custom_unet32').eval()
    with (ROOT/'models/original/checkpointUnet_39.pt').open('rb') as f:
        old = torch.jit.load(f, map_location='cpu').eval()
    m.load_state_dict(old.state_dict(), strict=True)
    x = torch.linspace(0, 1, 256*256).reshape(1, 1, 256, 256)
    with torch.inference_mode():
        assert torch.equal(m(x), old(x))


def test_manifest_splits_have_no_identical_pixels():
    import csv
    from training.train import ROOT
    with (ROOT/'data/processed/manifest.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    for task in ['lungs', 'lesions']:
        task_rows = [r for r in rows if r['task'] == task]
        assert len({r['pixels_sha256'] for r in task_rows}) == len(task_rows)
        assert {r['split'] for r in task_rows} == {'Train', 'Val', 'Test'}
    shared = {}
    for r in rows:
        if r['pixels_sha256'] in shared:
            assert shared[r['pixels_sha256']] == r['split']
        shared[r['pixels_sha256']] = r['split']


@pytest.mark.parametrize('bad_order', [False, True])
def test_model_manifest_rejects_corruption_or_wrong_class_order(tmp_path, bad_order):
    import json
    from lungscope.inference.engine import Engine
    (tmp_path/'bad.pt').write_bytes(b'not a TorchScript model')
    manifest = dict(output_to_class=[0, 1, 2] if bad_order else [0, 2, 1],
                    models={task: dict(file='bad.pt', sha256='0'*64) for task in ['classification', 'lungs', 'lesions']})
    (tmp_path/'active.json').write_text(json.dumps(manifest), 'utf8')
    with pytest.raises(ValueError, match='Порядок' if bad_order else 'Контрольная'):
        Engine('cpu', tmp_path).load()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_interrupted_training_resume_matches_uninterrupted(tmp_path, monkeypatch, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    import json
    from training import train as module
    processed = tmp_path/'data/processed'
    processed.mkdir(parents=True)
    rng = np.random.default_rng(2026)
    np.save(processed/'classifier_images.npy', rng.integers(0, 256, (12, 32, 32), dtype=np.uint8))
    np.save(processed/'lungs_labels.npy', np.tile([0, 1, 2], 4))
    np.save(processed/'lungs_train_indices.npy', np.arange(9))
    np.save(processed/'lungs_val_indices.npy', np.arange(9, 12))
    (processed/'metadata.json').write_text('{"synthetic_test": true}', 'utf8')
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    def args(name, resume=False):
        a = module.parser().parse_args(['--task', 'classification', '--model', 'small_cnn',
              '--name', name, '--epochs', '2', '--batch-size', '3', '--device', device])
        a.resume = resume
        return a
    module.train(args('uninterrupted'))
    save = torch.save
    class SimulatedInterruption(Exception):
        pass
    def interrupted_save(obj, path, *a, **kw):
        save(obj, path, *a, **kw)
        if str(path).endswith('best.pt') and obj['epoch'] == 1:
            raise SimulatedInterruption()
    with monkeypatch.context() as m:
        m.setattr(torch, 'save', interrupted_save)
        with pytest.raises(SimulatedInterruption):
            module.train(args('resumed'))
    module.train(args('resumed', True))
    a = torch.load(tmp_path/'experiments/uninterrupted/last.pt', weights_only=True)
    b = torch.load(tmp_path/'experiments/resumed/last.pt', weights_only=True)
    assert a['epoch'] == b['epoch'] == 2
    assert a['history'][-1]['train_loss'] == b['history'][-1]['train_loss']
    assert a['history'][-1]['validation'] == b['history'][-1]['validation']
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])
