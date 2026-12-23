import torch

import torchvision.transforms.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import numpy as np
import torch
from torchvision import transforms
from torch import nn
from PIL import Image, ImageFilter

import torchshow as ts
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

import os
from torch.utils.data import Dataset
import re
INPUT_PATH = ''

def sorted_alphanumeric(data):
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [ convert(c) for c in re.split('([0-9]+)', key) ]
    return sorted(data, key=alphanum_key)

class CustomDataset(Dataset):
    def __init__(self, image_folder, transform=None):
        self.image = image_folder
        self.transform = transform
        # self.images = sorted_alphanumeric(os.listdir(image_folder))
        # print(self.images)

    def __getitem__(self, path):
        global INPUT_PATH

        image = Image.open(path).convert("L")

        if self.transform:
            image = self.transform(image)

        return image



class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, init_features=32):
        super(UNet, self).__init__()

        features = init_features
        self.encoder1 = conv_block(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = conv_block(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = conv_block(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = conv_block(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = conv_block(features * 8, features * 16)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = conv_block((features * 8) * 2, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = conv_block((features * 4) * 2, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = conv_block((features * 2) * 2, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = conv_block(features * 2, features)

        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        return torch.sigmoid(self.conv(dec1))

    def process(self, data):
        return self(data)


def conv_block(in_channels, features):
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=features,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(num_features=features),
        nn.ReLU(inplace=True),
        nn.Conv2d(
            in_channels=features,
            out_channels=features,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(num_features=features),
        nn.ReLU(inplace=True)
    )


def change_red_transparency(input_image_path, output_image_path, id, color=False):
    img = Image.open(input_image_path)
    img = img.filter(ImageFilter.FIND_EDGES)

    img1 = Image.open(id)
    img1 = img1.resize((256, 256))
    img1 = img1.convert('RGB')

    if color:
        green_img = Image.new('RGB', img.size, color=(254, 254, 34))
    else:
        green_img = Image.new('RGB', img.size, color=(0, 255, 0))
    green_img.putalpha(img)

    img1.paste(green_img, (0, 0), mask=green_img)
    img1.save(output_image_path)


def masks(id, color=False):
    augmentations = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ]
    )

    dataset = CustomDataset(id, augmentations)


    model = torch.jit.load('temp/webui/checkpointUnet_39.pt', map_location=torch.device('cpu'))
    model = model.to(device)

    print(dataset[id])
    model.eval()
    mask = model(dataset[id].to(device).reshape((1, 1, 256, 256)))
    # ts.show(mask)

    mask_pil = F.to_pil_image(mask[0, 0].cpu())
    output_path = 'temp/webui/output/output_mask.png'
    mask_pil.save(output_path, format='PNG')
    print(INPUT_PATH, 99)
    input_path = 'temp/webui/output/output_mask.png'
    output_path = 'temp/webui/output/output_mask2.png'
    lung = INPUT_PATH.replace("/", '/')

    change_red_transparency(input_path, output_path, id, color)
    return 1

# print(masks("C:\Projects\Classification of X-ray images\Pneumonia/16439.png"))
