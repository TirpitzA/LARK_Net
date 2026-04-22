import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile  # 导入thop库


class DoubleConv(nn.Module):
    """(Convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Maxpooling followed by DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling followed by DoubleConv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # Note: For non-bilinear, out_channels must be half of in_channels
            up_in_ch = in_channels - out_channels
            self.up = nn.ConvTranspose2d(up_in_ch, up_in_ch, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class ReducedUNet(nn.Module):
    """A basic U-Net structure without LARK, MSUF, or ESRA modules."""

    def __init__(self, in_channels=3, num_classes=1, base=32):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16

        # --- Encoder ---
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, 1, 1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True)
        )
        self.e1 = DoubleConv(c1, c1)
        self.d1 = Down(c1, c2)
        self.e2 = DoubleConv(c2, c2)
        self.d2 = Down(c2, c3)
        self.e3 = DoubleConv(c3, c3)
        self.d3 = Down(c3, c4)
        self.e4 = DoubleConv(c4, c4)
        self.d4 = Down(c4, c5)

        # --- Bottleneck ---
        self.bottleneck = DoubleConv(c5, c5)

        # --- Decoder ---
        self.up1 = Up(c5 + c4, c4, bilinear=True)
        self.up2 = Up(c4 + c3, c3, bilinear=True)
        self.up3 = Up(c3 + c2, c2, bilinear=True)
        self.up4 = Up(c2 + c1, c1, bilinear=True)

        self.head = nn.Conv2d(c1, num_classes, 1, 1, 0)

    def forward(self, x):
        x = self.stem(x)
        s1 = self.e1(x)

        x = self.d1(s1)
        s2 = self.e2(x)

        x = self.d2(s2)
        s3 = self.e3(x)

        x = self.d3(s3)
        s4 = self.e4(x)

        x = self.d4(s4)

        # Bottleneck processing
        x = self.bottleneck(x)

        # Decoder with skip connections
        x = self.up1(x, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)

        return self.head(x)


if __name__ == '__main__':
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    # 实例化模型
    model = ReducedUNet(in_channels=3, num_classes=1, base=32).to(device)

    inp = torch.randn(1, 3, 256, 256).to(device)
    model.eval()

    macs, params = profile(model, inputs=(inp,))

    # 将MACs转换为GFLOPs，将参数量转换为百万 (M)
    gflops = macs / 1e9
    params_m = params / 1e6

    # 运行一次前向传播来验证输出形状
    with torch.no_grad():
        out = model(inp)

    print(f"Input shape: {inp.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {params_m:.2f}M")
    print(f"GFLOPs: {gflops:.2f}G")