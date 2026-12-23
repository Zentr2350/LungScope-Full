import torchvision.transforms.functional as F
import os
import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset
from torchvision import transforms
from unet import unett


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    image_cv2 = np.array(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    image_clahe = clahe.apply(image_cv2)
    image = Image.fromarray(image_clahe)

    image_array = np.array(image)
    image_array[np.isclose(image_array, 0, atol=1e-6, rtol=0)] = 1e-5
    new_image = Image.fromarray(image_array)

    return new_image


class CustomDataset(Dataset):
    def __init__(self, image_folder, transform=None):
        self.image = image_folder
        # self.mask_folder = mask_folder
        self.transform = transform

    def __getitem__(self, path):
        image = apply_clahe(Image.open(path).convert("L"))
        # mask = Image.open(mask_name).convert("L")

        # image = Image.composite(image, Image.new("L", image.size, (0,)), mask)
        if self.transform:
            image = self.transform(image)
        return image


class MaskNormalize(torch.nn.Module):
    def __init__(self, mean, std, inplace=False):
        super().__init__()
        self.mean = mean
        self.std = std
        self.inplace = inplace

    def forward(self, tensor: Tensor) -> Tensor:
        zeros = torch.where(torch.isclose(tensor, torch.tensor(0.), atol=1e-6, rtol=0), torch.tensor(0), torch.tensor(1))
        return F.normalize(tensor, self.mean, self.std, self.inplace) * zeros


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


def answer(id):
    augmentations = transforms.Compose(
        [
            transforms.Resize((240, 240)),
            transforms.ToTensor(),
            MaskNormalize(mean=[0.4226432144641876], std=[0.8053731322288513]),
        ]
    )

    dataset = CustomDataset(
        id,
        augmentations,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    total_samples = 8525 + 9546 + 8929
    weight_class_0 = total_samples / (3 * 8525)
    weight_class_1 = total_samples / (3 * 9546)
    weight_class_2 = total_samples / (3 * 8929)

    class_weights = torch.tensor([weight_class_0, weight_class_1, weight_class_2]).to(device)
    model = ResNet(in_channels=1).to(device)

    checkpoint_fp = "temp/webui/checkpoint_248.pt"

    checkpoint = torch.load(checkpoint_fp, map_location=device)

    model.load_state_dict(checkpoint['model'])
    model = model.to(device)

    model.eval()
    pass

    f = 0
    s = 0
    t = 0
    img = dataset[id]

    img = img.reshape([1, 1, 240, 240])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    input_data = img.to(device)

    with torch.no_grad():
        output = model(input_data)

    f += output[0][0]
    s += output[0][1]
    t += output[0][2]
    # print(output.argmax().item())
    print(float(f), float(s), float(t))

    return (output.argmax().item(), unett(id, output.argmax().item()))


# input = 'C:\Projects\Classification of X-ray images\COVID-19\COVID-19\images\covid_29.png'

# print(answer(input))
