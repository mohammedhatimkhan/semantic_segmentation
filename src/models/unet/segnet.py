

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class SEGNET(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=[64, 128, 256, 512]):
        super(SEGNET, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.ModuleList()
        self.unpool = nn.ModuleList()

        # Encoder (Downsampling)
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            self.pool.append(nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True))
            in_channels = feature

        # Decoder (Upsampling)
        reversed_features = list(reversed(features))
        for idx in range(len(reversed_features)):
            self.unpool.append(nn.MaxUnpool2d(kernel_size=2, stride=2))
            out_channels_dec = reversed_features[idx + 1] if idx + 1 < len(reversed_features) else reversed_features[-1]
            self.ups.append(DoubleConv(reversed_features[idx], out_channels_dec))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        indices_list = []
        sizes = []
        for down, pool in zip(self.downs, self.pool):
            x = down(x)
            sizes.append(x.size())
            x, indices = pool(x)
            indices_list.append(indices)

        for up, unpool, size, indices in zip(self.ups, self.unpool, reversed(sizes), reversed(indices_list)):
            x = unpool(x, indices, output_size=size)
            x = up(x)

        return self.final_conv(x)


def test():
    x = torch.randn((2, 3, 512, 512))
    model = SEGNET(in_channels=3, out_channels=3)
    preds = model(x)
    print(preds.shape)
    print(x.shape)
    # assert preds.shape == x.shape

test()
