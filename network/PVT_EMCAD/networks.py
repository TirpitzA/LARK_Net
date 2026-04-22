import torch
import torch.nn as nn
import torch.nn.functional as F

from .pvtv2 import pvt_v2_b0, pvt_v2_b1, pvt_v2_b2, pvt_v2_b3, pvt_v2_b4, pvt_v2_b5
from .resnet import resnet18, resnet34, resnet50, resnet101, resnet152
from .decoders import EMCAD


class EMCADNet(nn.Module):
    def __init__(self, num_classes=1, kernel_sizes=[1,3,5], expansion_factor=2, dw_parallel=True, add=True, lgag_ks=3, activation='relu',
                 encoder='pvt_v2_b0', pretrain=True, pretrained_dir='network/PVT_EMCAD/pretrained_pth'):     #./pretrained_pth/     network/PVT_EMCAD/pretrained_pth/
        super(EMCADNet, self).__init__()

        # conv block to convert single channel to 3 channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )
        
        # backbone network initialization with pretrained weight
        if encoder == 'pvt_v2_b0':
            self.backbone = pvt_v2_b0()
            path = pretrained_dir + '/pvt_v2_b0.pth'
            channels=[256, 160, 64, 32]
        elif encoder == 'pvt_v2_b1':
            self.backbone = pvt_v2_b1()
            path = pretrained_dir + '/pvt_v2_b1.pth'
            channels=[512, 320, 128, 64]
        elif encoder == 'pvt_v2_b2':
            self.backbone = pvt_v2_b2()
            path = pretrained_dir + '/pvt_v2_b2.pth'
            channels=[512, 320, 128, 64]
        elif encoder == 'pvt_v2_b3':
            self.backbone = pvt_v2_b3()
            path = pretrained_dir + '/pvt_v2_b3.pth'
            channels=[512, 320, 128, 64]
        elif encoder == 'pvt_v2_b4':
            self.backbone = pvt_v2_b4()
            path = pretrained_dir + '/pvt_v2_b4.pth'
            channels=[512, 320, 128, 64]
        elif encoder == 'pvt_v2_b5':
            self.backbone = pvt_v2_b5() 
            path = pretrained_dir + '/pvt_v2_b5.pth'
            channels=[512, 320, 128, 64]
        elif encoder == 'resnet18':
            self.backbone = resnet18(pretrained=pretrain)
            channels=[512, 256, 128, 64]
        elif encoder == 'resnet34':
            self.backbone = resnet34(pretrained=pretrain)
            channels=[512, 256, 128, 64]
        elif encoder == 'resnet50':
            self.backbone = resnet50(pretrained=pretrain)
            channels=[2048, 1024, 512, 256]
        elif encoder == 'resnet101':
            self.backbone = resnet101(pretrained=pretrain)  
            channels=[2048, 1024, 512, 256]
        elif encoder == 'resnet152':
            self.backbone = resnet152(pretrained=pretrain)  
            channels=[2048, 1024, 512, 256]
        else:
            print('Encoder not implemented! Continuing with default encoder pvt_v2_b2.')
            self.backbone = pvt_v2_b2()  
            path = pretrained_dir + '/pvt_v2_b2.pth'
            channels=[512, 320, 128, 64]
            
        if pretrain==True and 'pvt_v2' in encoder:
            save_model = torch.load(path)
            model_dict = self.backbone.state_dict()
            state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
            model_dict.update(state_dict)
            self.backbone.load_state_dict(model_dict)
        
        print('Model %s created, param count: %d' %
                     (encoder+' backbone: ', sum([m.numel() for m in self.backbone.parameters()])))
        
        #   decoder initialization
        self.decoder = EMCAD(channels=channels, kernel_sizes=kernel_sizes, expansion_factor=expansion_factor, dw_parallel=dw_parallel, add=add, lgag_ks=lgag_ks, activation=activation)
        
        print('Model %s created, param count: %d' %
                     ('EMCAD decoder: ', sum([m.numel() for m in self.decoder.parameters()])))
             
        self.out_head4 = nn.Conv2d(channels[0], num_classes, 1)
        self.out_head3 = nn.Conv2d(channels[1], num_classes, 1)
        self.out_head2 = nn.Conv2d(channels[2], num_classes, 1)
        self.out_head1 = nn.Conv2d(channels[3], num_classes, 1)
        
    def forward(self, x, mode='test'):
        
        # if grayscale input, convert to 3 channels
        if x.size()[1] == 1:
            x = self.conv(x)
        
        # encoder
        x1, x2, x3, x4 = self.backbone(x)
        #print(x1.shape, x2.shape, x3.shape, x4.shape)

        # decoder
        dec_outs = self.decoder(x4, [x3, x2, x1])
        
        # prediction heads  
        p4 = self.out_head4(dec_outs[0])
        p3 = self.out_head3(dec_outs[1])
        p2 = self.out_head2(dec_outs[2])
        p1 = self.out_head1(dec_outs[3])

        p4 = F.interpolate(p4, scale_factor=32, mode='bilinear')
        p3 = F.interpolate(p3, scale_factor=16, mode='bilinear')
        p2 = F.interpolate(p2, scale_factor=8, mode='bilinear')
        p1 = F.interpolate(p1, scale_factor=4, mode='bilinear')

        if mode == 'test':
            #return [p4, p3, p2, p1]
            return  p1
        
        #return [p4, p3, p2, p1]
        return p1
               

        
if __name__ == '__main__':
    model = EMCADNet().cuda()
    input_tensor = torch.randn(8, 3, 256, 256).cuda()

    P = model(input_tensor)
    print(P.shape)
    #print(P[0].size(), P[1].size(), P[2].size(), P[3].size())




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