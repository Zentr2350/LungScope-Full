import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
from ipywidgets import Button
from PIL import Image
from torch import Tensor, nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from tqdm import tqdm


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
        self.mask_folder = mask_folder
        self.transform = transform
        self.images = os.listdir(image_folder)
        self.masks = os.listdir(mask_folder)

        self.images.sort(key=lambda i: int(i.removesuffix(".png").split("_")[1]))
        self.masks.sort(key=lambda i: int(i.removesuffix(".png").split("_")[1]))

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
        zeros = torch.where(torch.isclose(tensor, torch.tensor(0.), atol=1e-6, rtol=0), torch.tensor(0), torch.tensor(1))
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
    "train_lung_masks",
    "train_answers.csv",
    augmentations,
)

dataset_train, dataset_valid = random_split(dataset, [0.8, 0.2])

"""Расчет параметров нормализации"""

def calculate_mean_std(b):
    mean_sum = 0.0
    std_sum = 0.0
    count = 0

    for images in tqdm(dataset):
        image = images[0]

        mask = (image != 0).float()
        mean_without_zeros = torch.sum(image) / torch.sum(mask)
        std_without_zeros = torch.sqrt(
            torch.sum((image - mean_without_zeros) ** 2) / torch.sum(mask)
        )

        mean_sum += mean_without_zeros
        std_sum += std_without_zeros
        count += 1

    mean = mean_sum / count
    std = std_sum / count

    print(f"Mean: {mean.item()}")
    print(f"Std: {std.item()}")


mean_std_btn = Button(description="Посчитать mean и std для нормализации")
mean_std_btn.on_click(calculate_mean_std)
display(mean_std_btn)

"""Пример"""

img, ans = dataset[2191]
ts.show(img)
print(img)
