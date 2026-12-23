from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json
import hashlib
from tempfile import TemporaryDirectory
import numpy as np
import torch
from PIL import Image
from lungscope.config import MODELS, CLASS_NAMES, CLASS_CODES, OUTPUT_TO_CLASS, COVID_CLASS
from .network import ResNet
from .processing import read_image, classifier_array, segmentation_array, area_percentage, overlay


@dataclass
class Result:
    source: str
    class_index: int
    elapsed: float
    device: str
    area: float | None
    image: Image.Image
    lungs: np.ndarray
    lesions: np.ndarray
    models: dict | None = None

    def summary(self):
        """Сформировать сериализуемые параметры одного расчёта."""
        return dict(model=self.models['classification']['file'] if self.models else "checkpoint_248.pt", schema_version=3, models=self.models, source=self.source, class_index=self.class_index,
                    class_code=CLASS_CODES[self.class_index], class_name=CLASS_NAMES[self.class_index],
                    elapsed_seconds=round(self.elapsed, 3), device=self.device,
                    highlighted_area_percent=self.area, mask_threshold=0.5,
                    note="Результат исследовательской модели. Площадь относится к двумерной маске.")

    def export(self, folder):
        """Записать комплект в новый каталог. При сбое сохранить Result."""
        folder = Path(folder)
        if folder.exists():
            raise FileExistsError("Каталог результата уже существует.")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".tmp-") as tmp:
            path = Path(tmp)
            self.image.save(path / "result.png")
            for name, mask in (("lungs", self.lungs), ("lesions", self.lesions)):
                pixels = mask.astype(np.uint8) * 255
                Image.fromarray(pixels).save(path / (name + ".png"))
            text = json.dumps(self.summary(), ensure_ascii=False, indent=2)
            (path / "result.json").write_text(text, encoding="utf-8")
            path.rename(folder)
        return folder


class Engine:
    """Load once per device; all tensors and models stay in the inference worker."""
    def __init__(self, device="auto", model_dir=MODELS):
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Неизвестное вычислительное устройство.")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA недоступна. Выберите CPU или Авто.")
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
        self.model_dir = Path(model_dir)
        self.classifier = self.lung_model = self.lesion_model = None
        self.model_metadata = None
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def load(self, progress=lambda message: None):
        if self.classifier is not None:
            return
        manifest_path = self.model_dir / 'active.json'
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text('utf8'))
            except json.JSONDecodeError as error:
                raise ValueError('Повреждён манифест моделей. Восстановите папку models.') from error
            if not isinstance(manifest, dict):
                raise ValueError('Повреждён манифест моделей. Восстановите папку models.')
            if manifest.get('output_to_class') != list(OUTPUT_TO_CLASS):
                raise ValueError('Порядок выходов моделей не соответствует кодам программы.')
            entries = manifest.get('models')
            if not isinstance(entries, dict) or any(
                not isinstance(entries.get(task), dict)
                or not isinstance(entries[task].get('file'), str)
                or not isinstance(entries[task].get('sha256'), str)
                for task in ('classification', 'lungs', 'lesions')
            ):
                raise ValueError('Неполный манифест моделей. Восстановите папку models.')
            loaded = []
            progress("Загружаем модели…")
            for task in ('classification', 'lungs', 'lesions'):
                entry = entries[task]
                name = entry['file']
                if Path(name).name != name:
                    raise ValueError('Недопустимый путь к модели.')
                path = self.model_dir / name
                if not path.is_file():
                    raise FileNotFoundError(f'Не найдена модель: {name}. Проверьте папку models.')
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if digest != entry['sha256']:
                    raise ValueError(f'Контрольная сумма модели {name} не совпадает. Восстановите файл.')
                with path.open('rb') as stream:
                    loaded.append(torch.jit.load(stream, map_location=self.device).eval())
            self.classifier, self.lung_model, self.lesion_model = loaded
            self.model_metadata = manifest['models']
            return
        legacy_dir = self.model_dir
        if not (legacy_dir / 'checkpoint_248.pt').exists() and (legacy_dir / 'original').is_dir():
            legacy_dir = legacy_dir / 'original'
        paths = [legacy_dir / name for name in ("checkpoint_248.pt", "checkpointUnet_39.pt", "checkpointUnetCovid_49.pt")]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Не найдена модель: {path.name}. Проверьте папку models.")
        progress("Загружаем модели…")
        classifier = ResNet(in_channels=1)
        checkpoint = torch.load(paths[0], map_location="cpu", weights_only=True)
        classifier.load_state_dict(checkpoint["model"], strict=True)
        classifier = classifier.to(self.device).eval()
        # Open via Python so TorchScript also works with Cyrillic paths on Windows.
        with paths[1].open("rb") as stream:
            lungs = torch.jit.load(stream, map_location=self.device).eval()
        with paths[2].open("rb") as stream:
            lesions = torch.jit.load(stream, map_location=self.device).eval()
        self.classifier, self.lung_model, self.lesion_model = classifier, lungs, lesions

    def classify(self, tensor):
        """Перевести индексы сети в коды системы для группы снимков."""
        raw = self.classifier(tensor).argmax(dim=1).tolist()
        return [OUTPUT_TO_CLASS[i] for i in raw]

    @torch.inference_mode()
    def analyze(self, path, progress=lambda message: None, *, snapshot=None):
        """Вернуть Result для снимка. progress получает название этапа."""
        start = perf_counter()
        image = snapshot if snapshot is not None else read_image(path)
        self.load(progress)
        progress("Классифицируем снимок…")
        data = torch.from_numpy(classifier_array(image).copy())
        index = self.classify(data[None, None].to(self.device))[0]
        progress("Выделяем область лёгких…")
        data = torch.from_numpy(segmentation_array(image).copy())
        tensor = data[None, None].to(self.device)
        lungs = self.lung_model(tensor)[0, 0].cpu().numpy() >= 0.5
        lesions = np.zeros_like(lungs)
        area = None
        if index == COVID_CLASS:
            progress("Выделяем предполагаемые области поражения…")
            lesions = self.lesion_model(tensor)[0, 0].cpu().numpy() >= 0.5
            area = area_percentage(lungs, lesions)
        view = overlay(image, lungs, lesions, index)
        elapsed = perf_counter() - start
        return Result(str(Path(path).resolve()), index, elapsed,
                      str(self.device), area, view, lungs, lesions, self.model_metadata)
