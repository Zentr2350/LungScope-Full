import torch

ц
# device = torch.device("cpu")

import json
import os
import cv2
import pandas as pd
import plotly.graph_objs as go
import numpy as np
import torch
import torchshow as ts
import torchvision.transforms.functional as F
from ignite.contrib.handlers import ProgressBar
from ignite.engine import Events, create_supervised_evaluator, create_supervised_trainer
from ignite.handlers import Checkpoint, DiskSaver, global_step_from_engine
from ignite.metrics import Accuracy, Loss
from IPython.display import clear_output, display
# from ipywidgets import Button
from PIL import Image
from torch import Tensor, nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from tqdm import tqdm

"""Функция предобрработки изображения"""


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    image_cv2 = np.array(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    image_clahe = clahe.apply(image_cv2)
    image = Image.fromarray(image_clahe)

    image_array = np.array(image)
    image_array[np.isclose(image_array, 0, atol=1e-6, rtol=0)] = 1e-5
    new_image = Image.fromarray(image_array)

    return new_image


"""Датасет применяющий маски к снимкам"""


class CustomDataset(Dataset):
    def __init__(self, image_folder, mask_folder, ans_path, transform=None):
        self.image_folder = image_folder
        # self.mask_folder = mask_folder
        self.transform = transform
        self.images = os.listdir(image_folder)
        # self.masks = os.listdir(mask_folder)

        self.images.sort(key=lambda i: int(i.removesuffix(".png").split("_")[1]))
        # self.masks.sort(key=lambda i: int(i.removesuffix(".png").split("_")[1]))

        self.answers = pd.read_csv(ans_path)["target_feature"].values

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_folder, self.images[idx])
        # mask_name = os.path.join(self.mask_folder, self.images[idx])

        image = apply_clahe(Image.open(img_name).convert("L"))
        # mask = Image.open(mask_name).convert("L")
        #
        # image = Image.composite(image, Image.new("L", image.size, (0,)), mask)
        if self.transform:
            image = self.transform(image)
        return image, self.answers[idx]


"""Создание аугментаций и нормализация изображения без изменения нулей (для осхранения маски)"""


class MaskNormalize(torch.nn.Module):
    def __init__(self, mean, std, inplace=False):
        super().__init__()
        self.mean = mean
        self.std = std
        self.inplace = inplace

    def forward(self, tensor: Tensor) -> Tensor:
        zeros = torch.where(torch.isclose(tensor, torch.tensor(0.), atol=1e-6, rtol=0), torch.tensor(0),
                            torch.tensor(1))
        return F.normalize(tensor, self.mean, self.std, self.inplace) * zeros


augmentations = transforms.Compose(
    [
        transforms.RandomCrop(240),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        MaskNormalize(mean=[0.4226432144641876], std=[0.8053731322288513]),
    ]
)

dataset = CustomDataset(
    "train_images",
    "train_images",
    "train_answers.csv",
    augmentations,
)

dataset_train, dataset_valid = random_split(dataset, [0.99, 0.01])

"""Расчет параметров нормализации"""

# def calculate_mean_std(b):
#     mean_sum = 0.0
#     std_sum = 0.0
#     count = 0
#
#     for images in tqdm(dataset):
#         image = images[0]
#
#         mask = (image != 0).float()
#         mean_without_zeros = torch.sum(image) / torch.sum(mask)
#         std_without_zeros = torch.sqrt(
#             torch.sum((image - mean_without_zeros) ** 2) / torch.sum(mask)
#         )
#
#         mean_sum += mean_without_zeros
#         std_sum += std_without_zeros
#         count += 1
#
#     mean = mean_sum / count
#     std = std_sum / count
#
#     print(f"Mean: {mean.item()}")
#     print(f"Std: {std.item()}")


# mean_std_btn = Button(description="Посчитать mean и std для нормализации")
# mean_std_btn.on_click(calculate_mean_std)
# display(mean_std_btn)

"""Пример"""

img, ans = dataset[2191]
ts.show(img)
print(img)

"""Модель - видоизмененная ResNet34"""


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=3, stride=stride, bias=False, padding=1
    )


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=1, stride=stride, bias=False
    )


class BasicBlock(nn.Module):
    def __init__(
            self, in_channels: int, channels: int, stride: int = 1, downsample=None
    ):
        super().__init__()
        self.conv1 = conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


def layer(layer_index: int, size: int) -> nn.Sequential:
    channels = 2 ** (6 + layer_index)
    stride = 1 if layer_index == 0 else 2

    if layer_index != 0:
        prev_channels = channels // 2

        downsample = nn.Sequential(
            conv1x1(prev_channels, channels, 2),
            nn.BatchNorm2d(channels),
        )
    else:
        prev_channels = 64
        downsample = None

    blocks = [
        BasicBlock(
            prev_channels,
            channels,
            stride,
            downsample,
        )
    ]
    for _ in range(size - 1):
        blocks.append(
            BasicBlock(
                channels,
                channels,
            )
        )

    return nn.Sequential(*blocks)


def layers(size: list):
    return nn.Sequential(*[layer(i, j) for i, j in enumerate(size)])


class ResNet(nn.Module):
    def __init__(
            self, in_channels=3, num_classes: int = 3, num_layers: int = 4
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layers = layers([3, 4, 6, 3])

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flat = nn.Flatten()
        self.fc_do = nn.Dropout(0.4)
        self.fc = nn.Linear(2 ** (5 + num_layers), num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layers(x)

        x = self.avgpool(x)
        x = self.flat(x)
        x = self.fc_do(x)
        x = self.fc(x)

        return x


"""Функция интерактивного отображения графика потерь"""


def plot_losses(train, val):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=train,
            mode="lines+markers",
            name=f'Train Loss = {train[-1] if train else "nan"}',
        )
    )
    fig.add_trace(
        go.Scatter(
            y=val, mode="lines+markers", name=f'Val Loss = {val[-1] if val else "nan"}'
        )
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis_title="Epochs",
        yaxis_title="Loss",
        legend_orientation="h",
        legend=dict(x=0.5, xanchor="center"),
    )
    fig.show()


batch_size = 128

train_loader = DataLoader(dataset_train, batch_size)
val_loader = DataLoader(dataset_valid, batch_size)

"""Вес используется для исправления дизбаланса классов"""

import torch

total_samples = 8525 + 9546 + 8929
weight_class_0 = total_samples / (3 * 8525)
weight_class_1 = total_samples / (3 * 9546)
weight_class_2 = total_samples / (3 * 8929)

class_weights = torch.tensor([weight_class_0, weight_class_1, weight_class_2]).to(device)
print(class_weights)

model = ResNet(in_channels=1).to(device)
print(model)
print(f'параметры: {sum(p.numel() for p in model.parameters())}')
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_func = torch.nn.CrossEntropyLoss(weight=class_weights)

trainer = create_supervised_trainer(model, optimizer, loss_func, device)

metrics = {"loss": Loss(loss_func), "accuracy": Accuracy()}

train_evaluator = create_supervised_evaluator(model, metrics=metrics, device=device)
valid_evaluator = create_supervised_evaluator(model, metrics=metrics, device=device)

train_hist = []
valid_hist = []

# scheduler = StepLR(optimizer, step_size=16, gamma=0.1)
# trainer.add_event_handler(Events.EPOCH_COMPLETED, lambda engine: scheduler.step())


to_save = {"model": model, "optimizer": optimizer, "trainer": trainer}

if input("Восстановить прогресс с точки сохранения? (Y/N)").lower() == "y":
    name = input("Название файла сохранения")
    checkpoint_fp = "new_checkpoints/" + name + ".pt"

    checkpoint = torch.load(checkpoint_fp, map_location=device)
    Checkpoint.load_objects(to_load=to_save, checkpoint=checkpoint)

    with open(f"new_checkpoints/{name}.json") as fd:
        json_data = json.load(fd)
        train_hist = list(json_data["train_hist"])
        valid_hist = list(json_data["valid_hist"])

"""Сохранение чекпоинтов каждую эпоху"""

checkpoint_dir = "new_checkpoints/"
disk_saver = DiskSaver(checkpoint_dir, create_dir=True, require_empty=False)
checkpoint = Checkpoint(
    to_save,
    disk_saver,
    n_saved=None,
    global_step_transform=global_step_from_engine(trainer),
)
valid_evaluator.add_event_handler(Events.COMPLETED, checkpoint)


def save_hist(*args, **kwargs):
    with open(
            str(checkpoint.last_checkpoint).removesuffix(".pt") + ".json",
            "w",
            encoding="utf-8",
    ) as f:
        json.dump(
            {"train_hist": train_hist, "valid_hist": valid_hist},
            f,
            ensure_ascii=False,
            indent=4,
        )


valid_evaluator.add_event_handler(Events.COMPLETED, save_hist)

"""Отображение прогресса обучения"""

pbar_trainer = ProgressBar()
pbar_trainer.attach(trainer)

pbar_train_evaluator = ProgressBar()
pbar_train_evaluator.attach(train_evaluator)

pbar_valid_evaluator = ProgressBar()
pbar_valid_evaluator.attach(valid_evaluator)

"""Вычисление метрик, их вывод"""


def compute_epoch_results(engine):
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Learning Rate: {current_lr}")
    train_evaluator.run(train_loader)
    valid_evaluator.run(val_loader)
    clear_output()
    plot_losses(train_hist, valid_hist)


trainer.add_event_handler(Events.EPOCH_COMPLETED, compute_epoch_results)


def save_epoch_results(engine, hist):
    hist.append(engine.state.metrics["loss"])


train_evaluator.add_event_handler(
    Events.EPOCH_COMPLETED, save_epoch_results, hist=train_hist
)
valid_evaluator.add_event_handler(
    Events.EPOCH_COMPLETED, save_epoch_results, hist=valid_hist
)


def print_epoch_result(engine, title):
    print(title, engine.state.metrics)


train_evaluator.add_event_handler(
    Events.EPOCH_COMPLETED, print_epoch_result, title="train"
)
valid_evaluator.add_event_handler(
    Events.EPOCH_COMPLETED, print_epoch_result, title="valid"
)

"""Обучение модели"""

trainer.run(train_loader, max_epochs=100)

"""![График обучения](https://i.imgur.com/Yz33pAe.png)

Сохранение результатов
"""

# class TestDataset(Dataset):
#     def __init__(self, image_folder, mask_folder, transform=None):
#         self.image_folder = image_folder
#         self.mask_folder = mask_folder
#         self.transform = transform
#         self.images = os.listdir(image_folder)
#         self.images.sort(key=lambda i: int(i.removesuffix(".png").split("_")[1]))
#         self.masks = os.listdir(mask_folder)
#         self.masks.sort(key=lambda i: int(i.removesuffix(".png").split("_")[1]))
#
#     def __len__(self):
#         return len(self.images)
#
#     def __getitem__(self, idx):
#         img_name = os.path.join(self.image_folder, self.images[idx])
#         mask_name = os.path.join(self.mask_folder, self.images[idx])
#
#         image = apply_clahe(Image.open(img_name).convert("L"))
#         mask = Image.open(mask_name).convert("L")
#
#         image = Image.composite(image, Image.new("L", image.size, (0,)), mask)
#         if self.transform:
#             image = self.transform(image)
#
#         return image.to(device)
#
# test_transform = transforms.Compose(
#     [
#         transforms.ToTensor(),
#         MaskNormalize(mean=[0.4226432144641876], std=[0.8053731322288513]),
#     ]
# )
#
# test_ds = TestDataset("data/test_images", "data/test_mask2", transform=test_transform)
#
# from torch.nn import functional
#
# import numpy as np
#
# test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
#
# model.eval()
#
# ids = []
# predictions = []
#
# with torch.no_grad():
#     i = 0
#     for batch in tqdm(test_loader):
#         inputs = batch
#         outputs = model(inputs)
#
#         ids.append(i)
#
#         i += 1
#         predictions.append(np.argmax(outputs.cpu().numpy()))
#
#
# df = pd.DataFrame({"id": ids, "target_feature": predictions})
#
# csv_filename = "predictions.csv"
# df.to_csv(csv_filename, index=False)
#
# print(f"Predictions saved to {csv_filename}")
