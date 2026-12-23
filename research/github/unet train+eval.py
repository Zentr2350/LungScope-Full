import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import numpy as np
import torch
from torchvision import transforms
from torch import nn
import torch.optim as optim
import torchshow as ts
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

from PIL import Image
import os
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, image_folder, mask_folder, transform=None):
        self.image_folder = image_folder
        self.mask_folder = mask_folder
        self.transform = transform
        self.images = os.listdir(image_folder)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_folder, self.images[idx])
        mask_name = os.path.join(self.mask_folder, self.images[idx])

        image = Image.open(img_name).convert("L")
        mask = Image.open(mask_name).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask

dataset = CustomDataset('C:/Users/Mitya/PycharmProjects/MLproject/train_images', 'C:/Users/Mitya/PycharmProjects/MLproject/train_lung_masks1', transform=transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ]
))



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
def calculate_white_pixel_similarity(image1, image2):
    # Проверка на совпадение размеров изображений
    assert image1.shape == image2.shape, "Изображения должны иметь одинаковые размеры"
    image1 = image1.to(device)
    image2 = image2.to(device)

    # Подсчет количества белых пикселей в каждом изображении
    white_pixels_image1 = torch.sum(image1 == 1).item()
    white_pixels_image2 = torch.sum(image2 == 1).item()

    # Подсчет совпадающих белых пикселей
    matching_white_pixels = torch.sum((image1 == 1) & (image2 == 1)).item()

    # Вычисление процента совпадения белых пикселей
    similarity_percentage = (matching_white_pixels / white_pixels_image1) * 100.0

    return similarity_percentage
def calculate_iou(predicted_mask, true_mask):
    # Порог для бинаризации масок (может быть настроен в зависимости от вашего случая)
    threshold = 0.5
    predicted_mask = predicted_mask.to(device)
    true_mask = true_mask.to(device)

    # Бинаризация масок
    predicted_mask = (predicted_mask > threshold).float()
    true_mask = (true_mask > threshold).float()

    # Вычисление областей предсказанной и истинной масок
    intersection = torch.sum(predicted_mask * true_mask)
    union = torch.sum(predicted_mask) + torch.sum(true_mask) - intersection

    # Избегание деления на ноль
    epsilon = 1e-7

    # Вычисление IoU
    iou = (intersection + epsilon) / (union + epsilon)

    return iou.item()

def dice_coefficient(prediction, target):
    prediction = prediction.to(device)
    target = target.to(device)
    intersection = torch.sum(prediction * target)
    union = torch.sum(prediction) + torch.sum(target)

    dice = (2. * intersection) / (union + 1e-8)  # Добавляем небольшую константу для избежания деления на ноль
    return dice.item()
n = 0
model = torch.jit.load('unet/checkpoint1_39.pt')

model = model.to(device)
# print(dataset[0][0].size())
# model.eval()
# img = model(dataset[0][0].to(device).reshape((1, 1, 256, 256)))
# predicted_mask = img[0]  # Замените на вашу предсказанную маску
# true_mask = dataset[0][1]       # Замените на вашу истинную маску
#
# iou = calculate_iou(predicted_mask, true_mask)
# print("IoU:", iou)
for i in range(27000):
    img = model(dataset[i][0].to(device).reshape((1, 1, 256, 256)))
    # predicted_image = img[0]  # Замените на вашу предсказанную маску
    # ground_truth_image = dataset[i][1]
    # predicted_mask = (predicted_image > 0.5).float()
    # ground_truth_mask = (ground_truth_image > 0.5).float()
    # # Замените на вашу истинную маску
    #
    # n += dice_coefficient(predicted_mask, ground_truth_mask)
    predicted_mask = img[0]  # Замените на вашу предсказанную маску
    true_mask = dataset[0][1]       # Замените на вашу истинную маску

    n += calculate_white_pixel_similarity(predicted_mask, true_mask)
print(n / 27000)