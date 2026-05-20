import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(in_ch, out_ch, kernel=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            conv_bn(channels, channels),
            conv_bn(channels, channels),
        )

    def forward(self, x):
        return x + self.block(x)


class ResNet9(nn.Module):
    """
    ResNet-9: fast.ai-style architecture for CIFAR-10.
    Achieves ~93-94% val accuracy in ~30 epochs.
    Input: (B, 3, 32, 32) → Output: (B, 10)
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.prep = conv_bn(3, 64)

        self.layer1 = nn.Sequential(
            conv_bn(64, 128),
            nn.MaxPool2d(2),
            Residual(128),
        )
        self.layer2 = nn.Sequential(
            conv_bn(128, 256),
            nn.MaxPool2d(2),
        )
        self.layer3 = nn.Sequential(
            conv_bn(256, 512),
            nn.MaxPool2d(2),
            Residual(512),
        )

        self.pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.prep(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        return self.classifier(x)


def get_model(device="cpu"):
    model = ResNet9()
    return model.to(device)
