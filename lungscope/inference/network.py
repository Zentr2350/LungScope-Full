"""Original classifier architecture; parameter names preserved for checkpoint compatibility."""

from torch import Tensor, nn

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
