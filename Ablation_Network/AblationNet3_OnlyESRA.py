import torch
import torch.nn as nn
import torch.nn.functional as F


class ESRA(nn.Module):
    """Efficient Spatial Reduction Attention"""
    def __init__(self, c: int, sr_ratio: int = 4, head: int = 1):
        super().__init__()
        self.c = c
        self.head = head
        self.dk = c // head
        self.q = nn.Linear(c, c)
        self.kv = nn.Linear(c, c * 2)
        self.proj = nn.Linear(c, c)
        self.sr = nn.Conv2d(c, c, kernel_size=sr_ratio, stride=sr_ratio, groups=c, bias=False)
        self.norm = nn.LayerNorm(c)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = x.flatten(2).transpose(1, 2)  # B, N, C
        q = self.q(q)
        # spatial reduction on x
        xr = self.sr(x)
        br, cr, hr, wr = xr.shape
        xr = xr.flatten(2).transpose(1, 2)
        kv = self.kv(xr).chunk(2, dim=-1)
        k, v = kv[0], kv[1]
        # reshape to heads
        q = q.view(b, -1, self.head, self.dk).transpose(1, 2)  # B, H, N, D
        k = k.view(b, -1, self.head, self.dk).transpose(1, 2)  # B, H, Nr, D
        v = v.view(b, -1, self.head, self.dk).transpose(1, 2)
        score = (q @ k.transpose(-2, -1)) * (self.dk ** -0.5)
        attn = score.softmax(dim=-1)
        y = attn @ v  # B, H, N, D
        y = y.transpose(1, 2).contiguous().view(b, -1, c)
        y = self.proj(y)
        y = self.norm(y)
        return y.transpose(1, 2).view(b, c, h, w)


class DoubleConv(nn.Module):
    """(卷积 => [BN] => ReLU) * 2"""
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
    """最大池化下采样然后是双卷积"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """原始UNet上采样模块"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            up_in_ch = in_channels - out_channels
            self.up = nn.ConvTranspose2d(up_in_ch, up_in_ch, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class AblationNet3_OnlyESRA(nn.Module):
    """消融实验网络3：去掉LARK编码器和MSUF解码器，使用ReducedUNet结构，只保留ESRA底层"""
    def __init__(self, in_channels=3, num_classes=1, base=32, heads=1):
        super().__init__()
        c1, c2, c3, c4 = base, base*2, base*4, base*8
        
        # 使用原始ReducedUNet的编码器结构（无LARK）
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, 1, 1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True)
        )
        self.e1 = DoubleConv(c1, c1)
        self.d1 = nn.MaxPool2d(2)
        self.e2 = DoubleConv(c1, c2)
        self.d2 = nn.MaxPool2d(2)
        self.e3 = DoubleConv(c2, c3)
        self.d3 = nn.MaxPool2d(2)
        self.e4 = DoubleConv(c3, c4)
        self.d4 = nn.MaxPool2d(2)

        # 底层只有ESRA注意力（调整空间缩减比例以适应小特征图）
        self.bot_attn = ESRA(c4, sr_ratio=2, head=heads)

        # 使用原始UNet解码器（无MSUF）
        self.up1 = Up(c4 + c4, c3, bilinear=True)
        self.up2 = Up(c3 + c3, c2, bilinear=True)
        self.up3 = Up(c2 + c2, c1, bilinear=True)
        self.up4 = Up(c1 + c1, c1, bilinear=True)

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

        # 只有ESRA注意力处理
        x = self.bot_attn(x)

        x = self.up1(x, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)
        return self.head(x)

from thop import profile  # 导入thop库
def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

if __name__ == '__main__':
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    # 实例化模型
    model = AblationNet3_OnlyESRA(in_channels=3, num_classes=1, base=32).to(device)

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