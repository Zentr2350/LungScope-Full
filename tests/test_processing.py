import numpy as np
import pytest
from lungscope.inference.processing import area_percentage, read_image
from lungscope.inference.engine import Engine


def test_area_intersection_excludes_outside_lungs():
    lungs = np.zeros((20, 20), dtype=bool); lungs[:10, :10] = True
    lesions = np.ones((20, 20), dtype=bool); lesions[:10, :10] = False; lesions[:5, :5] = True
    assert area_percentage(lungs, lesions) == 25.0


def test_empty_masks():
    blank = np.zeros((5, 5), dtype=bool)
    assert area_percentage(blank, blank) is None
    assert area_percentage(~blank, blank) == 0.0
    assert area_percentage(~blank, ~blank) == 100.0


def test_size_mismatch():
    with pytest.raises(ValueError): area_percentage(np.zeros((1, 1)), np.zeros((2, 2)))


def test_corrupt_image(tmp_path):
    path = tmp_path / "broken.png"; path.write_bytes(b"not an image")
    with pytest.raises(Exception): read_image(path)


def test_missing_model_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint_248.pt"):
        Engine("cpu", tmp_path).load()

def test_checkpoint_order():
    import torch
    engine = Engine("cpu")
    engine.classifier = torch.nn.Identity()
    assert engine.classify(torch.eye(3)) == [0, 2, 1]


def test_empty_intersection():
    l = np.eye(5, dtype=bool)
    assert area_percentage(l, ~l) == 0.0


@pytest.mark.parametrize("fmt", ["GIF", "TIFF"])
def test_disallowed_format(tmp_path, fmt):
    from PIL import Image
    path = tmp_path / "disguised.png"
    Image.new("RGB", (5, 4)).save(path, format=fmt)
    with pytest.raises(ValueError):
        read_image(path)
