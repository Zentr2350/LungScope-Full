"""Run from project root: python tests/integration_check.py."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys, json, time, ast, types, hashlib, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from lungscope.config import SAMPLES
from lungscope.inference.engine import Engine
from lungscope.inference.processing import classifier_array
from lungscope.ui.window import MainWindow
from lungscope.ui.theme import STYLE

reports = ROOT / "reports"; reports.mkdir(exist_ok=True)
sample = SAMPLES / "class_0_img_1.png"
image = Image.open(sample).convert("RGB")
# Exact comparison against original CLAHE + torchvision + masked normalization.
import cv2
gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.asarray(image.convert("L")))
original = transforms.ToTensor()(transforms.Resize((240, 240))(Image.fromarray(gray)))
mask = ~torch.isclose(original, torch.tensor(0.), atol=1e-6, rtol=0)
original = transforms.functional.normalize(original, [0.4226432144641876], [0.8053731322288513]) * mask
assert np.array_equal(original[0].numpy(), classifier_array(image))

cpu = Engine("cpu"); cpu_result = cpu.analyze(sample)
# Check exported inference against the selected checkpoint, not against obsolete weights.
manifest_path = ROOT/'models/active.json'
if manifest_path.exists():
    from training.evaluate import load_original, load_run
    entry = json.loads(manifest_path.read_text('utf8'))['models']['classification']
    if entry['run'] == 'original_classification':
        reference, *_ = load_original('classification', torch.device('cpu'))
    else:
        reference, *_ = load_run(entry['run'], torch.device('cpu'))
else:
    from lungscope.inference.network import ResNet
    reference = ResNet(in_channels=1).eval()
    legacy = ROOT/'models/original/checkpoint_248.pt'
    if not legacy.exists():
        legacy = ROOT/'models/checkpoint_248.pt'
    reference.load_state_dict(torch.load(legacy, map_location='cpu', weights_only=True)['model'])
with torch.inference_mode():
    a = reference(original[None]); b = cpu.classifier(original[None])
assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
checks = {"preprocessing_identical_to_original": True, "classifier_matches_selected_checkpoint": True}
if torch.cuda.is_available():
    gpu = Engine("cuda"); result = gpu.analyze(sample)
    checks["cuda_same_class_as_cpu"] = result.class_index == cpu_result.class_index
    assert checks["cuda_same_class_as_cpu"]
    checks["cuda_inference"] = result.summary()
    del gpu

# Cover all result branches with controlled classifier output and real segmentation models.
class ForcedClass(torch.nn.Module):
    def __init__(self, index): super().__init__(); self.index = index
    def forward(self, tensor):
        logits = torch.zeros((1, 3), device=tensor.device); logits[0, self.index] = 10; return logits

saved_classifier = cpu.classifier
for raw, index in enumerate((0, 2, 1)):
    cpu.classifier = ForcedClass(raw)
    result = cpu.analyze(sample)
    assert result.class_index == index and result.lungs.shape == (256, 256)
    assert index == 2 or not result.lesions.any()
    assert index == 2 or result.area is None
cpu.classifier = saved_classifier
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    target = cpu_result.export(Path(tmp) / "export_check")
    assert len(list(target.iterdir())) == 4
checks["all_three_branches_and_export"] = True

app = QApplication.instance() or QApplication([]); app.setStyle("Fusion"); app.setStyleSheet(STYLE)
window = MainWindow(); window.show(); app.processEvents()
assert not window.run_button.isEnabled()
window.load_image(str(sample)); assert window.run_button.isEnabled()
window.device.setCurrentIndex(1)
window.run_button.click()
assert not window.upload.isEnabled() and not window.run_button.isEnabled()
ticks = [0]; timer = QTimer(); timer.timeout.connect(lambda: ticks.__setitem__(0, ticks[0]+1)); timer.start(10)
deadline = time.monotonic() + 90
while window.worker.isRunning() and time.monotonic() < deadline:
    app.processEvents(); time.sleep(.005)
assert not window.worker.isRunning(), "Inference timeout"
for _ in range(10): app.processEvents(); time.sleep(.01)
assert window.result is not None and window.export_button.isEnabled() and ticks[0] > 5
window.resize(1280, 900); app.processEvents(); window.grab().save(str(reports / "interface_desktop.png"))
window.resize(720, 900); app.processEvents(); window.grab().save(str(reports / "interface_compact.png"))
assert not window.sidebar.isVisible()
assert window.scroll.horizontalScrollBar().maximum() == 0
window.load_image(str(SAMPLES / "img_10.png")); assert window.result is None and not window.export_button.isEnabled()
window.worker = None; window.close(); app.processEvents()
checks["gui_upload_analyze_clear_resize"] = True
checks["gui_event_loop_ticks_during_analysis"] = ticks[0]
(reports / "integration.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(checks, ensure_ascii=True, indent=2))
