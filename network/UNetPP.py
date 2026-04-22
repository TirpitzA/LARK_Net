import torch
import torch.nn as nn
import torch.nn.functional as F

class VGGBlock(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        return out

class UNetPlusPlus(nn.Module):
    def __init__(self, num_classes=2, input_channels=3, deep_supervision=False):
        super().__init__()
        self.deep_supervision = deep_supervision

        nb_filter = [32, 64, 128, 256, 512]  # 可调整的通道数

        # 编码器部分（Downsampling）
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # 编码器层（VGG Blocks）
        self.conv0_0 = VGGBlock(input_channels, nb_filter[0], nb_filter[0])
        self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1])
        self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2])
        self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3])
        self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4])

        # 解码器层（密集跳跃连接）
        self.conv0_1 = VGGBlock(nb_filter[0] + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_1 = VGGBlock(nb_filter[1] + nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_1 = VGGBlock(nb_filter[2] + nb_filter[3], nb_filter[2], nb_filter[2])
        self.conv3_1 = VGGBlock(nb_filter[3] + nb_filter[4], nb_filter[3], nb_filter[3])

        self.conv0_2 = VGGBlock(nb_filter[0]*2 + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_2 = VGGBlock(nb_filter[1]*2 + nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_2 = VGGBlock(nb_filter[2]*2 + nb_filter[3], nb_filter[2], nb_filter[2])

        self.conv0_3 = VGGBlock(nb_filter[0]*3 + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_3 = VGGBlock(nb_filter[1]*3 + nb_filter[2], nb_filter[1], nb_filter[1])

        self.conv0_4 = VGGBlock(nb_filter[0]*4 + nb_filter[1], nb_filter[0], nb_filter[0])

        # 深度监督输出层
        if self.deep_supervision:
            self.final1 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
            self.final2 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
            self.final3 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
            self.final4 = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
        else:
            self.final = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器路径
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        # 解码器路径（密集跳跃连接）
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))

        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))

        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))

        # 深度监督输出
        if self.deep_supervision:
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            output4 = self.final4(x0_4)
            return [output1, output2, output3, output4]
        else:
            output = self.final(x0_4)
            return output


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    x = torch.rand((2, 3, 256, 256)).to("cuda:0")
    model = UNetPlusPlus(2, 3).to("cuda:0")
    y = model(x)
    print(y.shape)
    print(f"Total number of trainable parameters: {count_parameters(model)}")


# 你的原始函数
from thop import profile

def count_parameters(model):
    """计算模型的可训练参数数量"""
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

    model = AHNDNet2(input_channels, num_classes).to(device)
    model.eval()  # 设置为评估模式，这对于性能测试很重要

    # 2. 计算可训练参数 (原始功能)
    total_params = count_parameters(model)
    print(f"Total number of trainable parameters: {total_params / 1e6:.2f} M")

    print("-" * 30)

    # 3. 计算 GFLOPS (计算量)
    # GFLOPS通常是针对单张图片计算的，所以我们创建一个 batch_size=1 的输入
    dummy_input = torch.randn(1, input_channels, img_size, img_size).to(device)
    macs, params = profile(model, inputs=(dummy_input,))
    # FLOPs ≈ 2 * MACs (1个MACs = 1次乘法 + 1次加法)
    gflops = (macs * 2) / 1e9
    print(f"Model GFLOPS (for a single {img_size}x{img_size} image): {gflops:.2f} GFLOPS")

    print("-" * 30)

    # 4. 计算 FPS (推理速度)
    print(f"Calculating FPS with batch size: {batch_size}...")
    # 准备用于测试的输入数据
    test_input = torch.randn(batch_size, input_channels, img_size, img_size).to(device)

    # 预热 (Warm-up)
    # 首次运行GPU操作通常较慢，因为需要初始化和缓存。进行几次预热以获得稳定结果。
    warmup_iter = 10
    print("Warming up...")
    with torch.no_grad():  # 在推理时关闭梯度计算以加速
        for _ in range(warmup_iter):
            _ = model(test_input)

    # 精确计时
    num_iter = 100  # 测试迭代次数
    # 使用 torch.cuda.Event 进行精确的 GPU 计时
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    with torch.no_grad():
        for _ in range(num_iter):
            _ = model(test_input)
    end_event.record()

    # 等待所有GPU任务完成
    torch.cuda.synchronize()

    # 计算总时间和 FPS
    elapsed_time_ms = start_event.elapsed_time(end_event)  # 毫秒
    total_time_s = elapsed_time_ms / 1000  # 秒

    # 平均每次迭代（一个 batch）的时间
    avg_batch_time = total_time_s / num_iter

    # FPS = 总处理图片数 / 总时间
    # 总处理图片数 = 迭代次数 * 每批图片数
    fps = (num_iter * batch_size) / total_time_s

    print(f"Completed {num_iter} iterations in {total_time_s:.2f} seconds.")
    print(f"Average time per batch: {avg_batch_time * 1000:.2f} ms")
    print(f"FPS (Frames Per Second): {fps:.2f}")