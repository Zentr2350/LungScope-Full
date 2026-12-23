"""Architectures with explicit, serializable configuration.

CustomUNet preserves names and operations of the author's published U-Net.
All classifier logits use the original order Normal, COVID-19, Non-COVID.
"""
import torch
from torch import nn
from lungscope.inference.network import ResNet


def conv_block(in_channels: int, features: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, features, 3, padding=1, bias=False),
        nn.BatchNorm2d(features), nn.ReLU(inplace=True),
        nn.Conv2d(features, features, 3, padding=1, bias=False),
        nn.BatchNorm2d(features), nn.ReLU(inplace=True))


class CustomUNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, init_features: int = 32):
        super().__init__()
        f = init_features
        self.encoder1 = conv_block(in_channels, f)
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = conv_block(f, f*2)
        self.pool2 = nn.MaxPool2d(2)
        self.encoder3 = conv_block(f*2, f*4)
        self.pool3 = nn.MaxPool2d(2)
        self.encoder4 = conv_block(f*4, f*8)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = conv_block(f*8, f*16)
        self.upconv4 = nn.ConvTranspose2d(f*16, f*8, 2, stride=2)
        self.decoder4 = conv_block(f*16, f*8)
        self.upconv3 = nn.ConvTranspose2d(f*8, f*4, 2, stride=2)
        self.decoder3 = conv_block(f*8, f*4)
        self.upconv2 = nn.ConvTranspose2d(f*4, f*2, 2, stride=2)
        self.decoder2 = conv_block(f*4, f*2)
        self.upconv1 = nn.ConvTranspose2d(f*2, f, 2, stride=2)
        self.decoder1 = conv_block(f*2, f)
        self.conv = nn.Conv2d(f, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        e4 = self.encoder4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))
        d4 = self.decoder4(torch.cat((self.upconv4(b), e4), 1))
        d3 = self.decoder3(torch.cat((self.upconv3(d4), e3), 1))
        d2 = self.decoder2(torch.cat((self.upconv2(d3), e2), 1))
        d1 = self.decoder1(torch.cat((self.upconv1(d2), e1), 1))
        return torch.sigmoid(self.conv(d1))


class EncoderDecoder(nn.Module):
    """U-shaped encoder/decoder without encoder-to-decoder skip connections."""
    def __init__(self, width: int = 16):
        super().__init__()
        f = width
        self.encoder = nn.ModuleList([conv_block(1, f), conv_block(f, f*2),
                                      conv_block(f*2, f*4), conv_block(f*4, f*8)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(f*8, f*16)
        self.up = nn.ModuleList([nn.ConvTranspose2d(f*16, f*8, 2, 2),
                                 nn.ConvTranspose2d(f*8, f*4, 2, 2),
                                 nn.ConvTranspose2d(f*4, f*2, 2, 2),
                                 nn.ConvTranspose2d(f*2, f, 2, 2)])
        self.decoder = nn.ModuleList([conv_block(f*8, f*8), conv_block(f*4, f*4),
                                      conv_block(f*2, f*2), conv_block(f, f)])
        self.output = nn.Conv2d(f, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.encoder:
            x = self.pool(block(x))
        x = self.bottleneck(x)
        for up, block in zip(self.up, self.decoder):
            x = block(up(x))
        return torch.sigmoid(self.output(x))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        seq = []
        previous = 1
        for width in [16, 32, 64, 128]:
            seq += [nn.Conv2d(previous, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            previous = width
        self.features = nn.Sequential(*seq)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(.4)
        self.fc = nn.Linear(128, 3)

    def forward(self, x):
        return self.fc(self.dropout(self.pool(self.features(x)).flatten(1)))


CLASSIFIERS = ('small_cnn', 'resnet18', 'custom_resnet34')
SEGMENTERS = ('encoder_decoder16', 'unet16', 'custom_unet32')


def create_model(name):
    if name == 'small_cnn':
        return SmallCNN()
    if name == 'resnet18':
        from torchvision.models import resnet18
        m = resnet18(weights=None, num_classes=3)
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        m.fc = nn.Sequential(nn.Dropout(.4), nn.Linear(512, 3))
        return m
    if name == 'custom_resnet34':
        return ResNet(in_channels=1)
    if name == 'encoder_decoder16':
        return EncoderDecoder(16)
    if name == 'unet16':
        return CustomUNet(init_features=16)
    if name == 'custom_unet32':
        return CustomUNet(init_features=32)
    raise ValueError(f'Unknown architecture: {name}')
