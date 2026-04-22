import torch
import torch.nn as nn
from .msag import MSAG


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class ConvMixerBlock(nn.Module):
    def __init__(self, dim=1024, depth=7, k=7):
        super(ConvMixerBlock, self).__init__()
        self.block = nn.Sequential(
            *[nn.Sequential(
                Residual(nn.Sequential(
                    # deep wise
                    nn.Conv2d(dim, dim, kernel_size=(k, k), groups=dim, padding=(k // 2, k // 2)),
                    nn.GELU(),
                    nn.BatchNorm2d(dim)
                )),
                nn.Conv2d(dim, dim, kernel_size=(1, 1)),
                nn.GELU(),
                nn.BatchNorm2d(dim)
            ) for i in range(depth)]
        )

    def forward(self, x):
        x = self.block(x)
        return x


class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x


class CMUNet(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, l=7, k=7):
        """
        Args:
            img_ch : input channel.
            output_ch: output channel.
            l: number of convMixer layers
            k: kernal size of convMixer

        """
        super(CMUNet, self).__init__()

        # Encoder
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Conv1 = conv_block(ch_in=img_ch, ch_out=64)
        self.Conv2 = conv_block(ch_in=64, ch_out=128)
        self.Conv3 = conv_block(ch_in=128, ch_out=256)
        self.Conv4 = conv_block(ch_in=256, ch_out=512)
        self.Conv5 = conv_block(ch_in=512, ch_out=1024)
        self.ConvMixer = ConvMixerBlock(dim=1024, depth=l, k=k)
        # Decoder
        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Up_conv5 = conv_block(ch_in=512 * 2, ch_out=512)
        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_conv4 = conv_block(ch_in=256 * 2, ch_out=256)
        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_conv3 = conv_block(ch_in=128 * 2, ch_out=128)
        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_conv2 = conv_block(ch_in=64 * 2, ch_out=64)
        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)
        # Skip-connection
        self.msag4 = MSAG(512)
        self.msag3 = MSAG(256)
        self.msag2 = MSAG(128)
        self.msag1 = MSAG(64)

    def forward(self, x):
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)
        x5 = self.ConvMixer(x5)

        x4 = self.msag4(x4)
        x3 = self.msag3(x3)
        x2 = self.msag2(x2)
        x1 = self.msag1(x1)

        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)
        d1 = self.Conv_1x1(d2)
        return d1


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    # 检查是否有可用的 CUDA 设备
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU.")

    device = torch.device("cuda:0")

    # 1. 初始化模型和输入
    batch_size = 8
    input_channels = 3
    num_classes = 2
    img_size = 256

    model = CMUNet(input_channels, num_classes).to(device)
    model.eval()  # 设置为评估模式，这对于性能测试很重要

    # 2. 计算可训练参数 (原始功能)
    total_params = count_parameters(model)
    print(f"Total number of trainable parameters: {total_params / 1e6:.2f} M")

    print("-" * 30)

    # 3. 计算 GFLOPS (计算量)
    # GFLOPS通常是针对单张图片计算的，所以我们创建一个 batch_size=1 的输入
    dummy_input = torch.randn(1, input_channels, img_size, img_size).to(device)
    #macs, params = profile(model, inputs=(dummy_input,))
    # FLOPs ≈ 2 * MACs (1个MACs = 1次乘法 + 1次加法)
    #gflops = (macs * 2) / 1e9
    # print(f"Model GFLOPS (for a single {img_size}x{img_size} image): {gflops:.2f} GFLOPS")
    #
    # print("-" * 30)
    #
    # # 4. 计算 FPS (推理速度)
    # print(f"Calculating FPS with batch size: {batch_size}...")
    # # 准备用于测试的输入数据
    # test_input = torch.randn(batch_size, input_channels, img_size, img_size).to(device)
    #
    # # 预热 (Warm-up)
    # # 首次运行GPU操作通常较慢，因为需要初始化和缓存。进行几次预热以获得稳定结果。
    # warmup_iter = 10
    # print("Warming up...")
    # with torch.no_grad():  # 在推理时关闭梯度计算以加速
    #     for _ in range(warmup_iter):
    #         _ = model(test_input)
    #
    # # 精确计时
    # num_iter = 100  # 测试迭代次数
    # # 使用 torch.cuda.Event 进行精确的 GPU 计时
    # start_event = torch.cuda.Event(enable_timing=True)
    # end_event = torch.cuda.Event(enable_timing=True)
    #
    # start_event.record()
    # with torch.no_grad():
    #     for _ in range(num_iter):
    #         _ = model(test_input)
    # end_event.record()
    #
    # # 等待所有GPU任务完成
    # torch.cuda.synchronize()
    #
    # # 计算总时间和 FPS
    # elapsed_time_ms = start_event.elapsed_time(end_event)  # 毫秒
    # total_time_s = elapsed_time_ms / 1000  # 秒
    #
    # # 平均每次迭代（一个 batch）的时间
    # avg_batch_time = total_time_s / num_iter
    #
    # # FPS = 总处理图片数 / 总时间
    # # 总处理图片数 = 迭代次数 * 每批图片数
    # fps = (num_iter * batch_size) / total_time_s
    #
    # print(f"Completed {num_iter} iterations in {total_time_s:.2f} seconds.")
    # print(f"Average time per batch: {avg_batch_time * 1000:.2f} ms")
    # print(f"FPS (Frames Per Second): {fps:.2f}")