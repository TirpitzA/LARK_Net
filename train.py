import os
import random
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn as nn
from datetime import datetime
import time

from dataloader.dataset import MedicalDataSets
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from albumentations import RandomRotate90, Resize

from utils.util import AverageMeter
import utils.losses as losses
from utils.metrics import iou_score


# our network
from network.LARK_Net import LARK_Net

# 对照实验
from network.Rolling_Unet import Rolling_Unet_S
from network.CMUNeXt import cmunext
from network.TransUNet import TransUNet,CONFIGS
from network.DLKA.MaxViT_deform_LKA import MaxViT_deformableLKAFormer
from network.CPFNet import CPF_Net
from network.UNetPP import UNetPlusPlus
from network.ParNet.PraNet_ResNet import PRANet
from network.AttU_Net import AttU_Net
from network.UNet.unet_model import UNet
from network.PVT_EMCAD.networks import EMCADNet
from network.MALUNet import MALUNet
from network.CMUNet.CMUNet import CMUNet


#消融实验
from Ablation_Network.baseline import ReducedUNet
from Ablation_Network.AblationNet3_OnlyESRA import AblationNet3_OnlyESRA
from Ablation_Network.AblationNet4_NoESRA import AblationNet4_NoESRA

def seed_torch(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.benchmark = True  # 启用 benchmark 模式以提升速度
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

seed_torch(41)

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="",choices=["LARK_Net","Rolling_Unet_S","CMUNeXt","MaxViT_deformableLKAFormer",
                                                                        "CPF_Net","UNetPlusPlus","PRANet","AttU_Net","UNet","TransUNet","EMCADNet",
                                                                        "MALUNet","CMUNet",
                                                                        "ReducedUNet","AblationNet3_OnlyESRA","AblationNet4_NoESRA",], help='model')
parser.add_argument('--base_dir', type=str, default="./data/HRF(256p)", help='dir')
parser.add_argument('--train_file_dir', type=str, default="HRF(256p)_train.txt", help='dir')
parser.add_argument('--val_file_dir', type=str, default="HRF(256p)_val.txt", help='dir')
parser.add_argument('--base_lr', type=float, default=0.01,help='segmentation network learning rate')   #0.01
parser.add_argument('--batch_size', type=int, default=8,help='batch_size per gpu')
parser.add_argument('--epochs', type=int, default=200, help='number of training epochs')
# 优化器参数
parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["SGD", "AdamW", "Adam"], help='optimizer type')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum for SGD optimizer')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
args = parser.parse_args()

def setup_checkpoint_dir(args):
    """创建checkpoint目录结构"""
    # 从训练文件名提取数据集名称
    dataset_name = args.train_file_dir.split("_")[0]  # ddti_train.txt -> ddti
    model_name = args.model.lower()  # 转为小写
    
    checkpoint_dir = f"checkpoint/{dataset_name}/{model_name}"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    return checkpoint_dir, dataset_name

def getDataloader():
    img_size = 256                       #数据集尺寸
    train_transform = Compose([
        RandomRotate90(),
        transforms.Flip(),
        Resize(img_size, img_size),
        transforms.Normalize(),
    ])

    val_transform = Compose([
        Resize(img_size, img_size),
        transforms.Normalize(),
    ])
    db_train = MedicalDataSets(base_dir=args.base_dir, split="train", transform=train_transform,
                               train_file_dir=args.train_file_dir, val_file_dir=args.val_file_dir)
    db_val = MedicalDataSets(base_dir=args.base_dir, split="val", transform=val_transform,
                             train_file_dir=args.train_file_dir, val_file_dir=args.val_file_dir)
    print("train num:{}, val num:{}".format(len(db_train), len(db_val)))

    # trainloader = DataLoader(db_train, batch_size=args.batch_size, shuffle=True,
    #                          num_workers=16, pin_memory=False)
    # valloader = DataLoader(db_val, batch_size=args.batch_size, shuffle=False,
    #                        num_workers=32)

    trainloader = DataLoader(db_train, batch_size=args.batch_size, shuffle=True,
                             num_workers=8,
                             pin_memory=True)  # <-- 设置为 True

    valloader = DataLoader(db_val, batch_size=args.batch_size, shuffle=False,
                           num_workers=8,  # <-- 建议将验证集的也调为一致
                           pin_memory=True)  # <-- 设置为 True


    return trainloader, valloader

def get_model(args):


    if args.model == "LARK_Net":
        model = LARK_Net(in_channels=3,num_classes=1)


    elif args.model == "Rolling_Unet_S":
        model = Rolling_Unet_S(num_classes=1,input_channels=3)

    elif args.model == "CMUNeXt":
        model = cmunext()

    elif args.model == "TransUNet":
        config_vit = CONFIGS["R50-ViT-B_16"]
        config_vit.n_classes = 1
        config_vit.n_skip = 3
        config_vit.patches = {}
        config_vit.patches["grid"] = (14, 14)
        model = TransUNet(config_vit, img_size=256, num_classes=1)

    elif args.model == "MaxViT_deformableLKAFormer":
        model = MaxViT_deformableLKAFormer(num_classes=1)

    elif args.model == "CPF_Net":
        model = CPF_Net(1, 3).to("cuda:0")

    elif args.model == "UNetPlusPlus":
        model = UNetPlusPlus(1, 3).to("cuda:0")

    elif args.model == "PRANet":
        model = PRANet(num_classes=1).to("cuda:0")

    elif args.model == "AttU_Net":
        model = AttU_Net(img_ch=3,output_ch=1).to("cuda:0")

    elif args.model == "UNet":
        model = UNet(n_channels=3,n_classes=1).to("cuda:0")

    elif args.model == "EMCADNet":
        model = EMCADNet(num_classes=1).to("cuda:0")

    elif args.model == "MALUNet":
        model = MALUNet(
            num_classes=1,
            input_channels=3,
            c_list=[8, 16, 24, 32, 48, 64],  # Channel configuration
            bridge=True  # Use the SC_Att_Bridge
        )

    elif args.model == "CMUNet":
        model = CMUNet(img_ch=3,output_ch=1)

    elif args.model == "ReducedUNet":
        model = ReducedUNet(in_channels=3, num_classes=1, base=32)
    elif args.model == "AblationNet3_OnlyESRA":
        model = AblationNet3_OnlyESRA(in_channels=3, num_classes=1, base=32, heads=1)
    elif args.model == "AblationNet4_NoESRA":
        model = AblationNet4_NoESRA(in_channels=3, num_classes=1, base=32)



    else:
        model = None
        print("model err")
        exit(0)
    return model.cuda()

def get_optimizer(model, args):
    """根据参数创建优化器"""
    if args.optimizer_type == "SGD":
        optimizer = optim.SGD(
            model.parameters(), 
            lr=args.base_lr, 
            momentum=args.momentum, 
            weight_decay=args.weight_decay
        )
    elif args.optimizer_type == "AdamW":
        optimizer = optim.AdamW(
            model.parameters(), 
            lr=args.base_lr, 
            weight_decay=args.weight_decay
        )
    elif args.optimizer_type == "Adam":
        optimizer = optim.Adam(
            model.parameters(), 
            lr=args.base_lr, 
            weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer type: {args.optimizer_type}")
    
    return optimizer

def train(args):
    # 设置保存目录
    checkpoint_dir, dataset_name = setup_checkpoint_dir(args)
    
    # 设置日志文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(checkpoint_dir, f"training_log_{timestamp}.txt")
    
    # 打开日志文件进行写入
    log_f = open(log_file, 'w')
    
    print("="*50)
    print(f"开始训练: 模型={args.model}, 数据集={dataset_name}")
    print(f"权重文件将保存到: {checkpoint_dir}/best_model.pth")
    print(f"训练日志保存到: {log_file}")
    print("="*50)
    
    log_f.write("="*50 + "\n")
    log_f.write(f"开始训练: 模型={args.model}, 数据集={dataset_name}\n")
    log_f.write(f"权重文件将保存到: {checkpoint_dir}/best_model.pth\n")
    log_f.write(f"训练日志保存到: {log_file}\n")
    log_f.write("="*50 + "\n")
    
    base_lr = args.base_lr
    trainloader, valloader = getDataloader()
    model = get_model(args)
    
    print("train file dir:{} val file dir:{}".format(args.train_file_dir, args.val_file_dir))
    log_f.write("train file dir:{} val file dir:{}\n".format(args.train_file_dir, args.val_file_dir))
    # 使用动态优化器创建
    optimizer = get_optimizer(model, args)
    # optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.99, weight_decay=0.0001)  #UNet


    criterion = losses.__dict__['BCEDiceLoss']().cuda()
    
    print("{} iterations per epoch".format(len(trainloader)))
    log_f.write("{} iterations per epoch\n".format(len(trainloader)))
    
    # 动态获取配置信息
    max_epoch = args.epochs
    optimizer_name = optimizer.__class__.__name__
    criterion_name = criterion.__class__.__name__
    
    # 记录训练配置 - 从代码中动态获取实际值
    config_info = f"""训练配置:
  - 模型: {args.model}
  - 学习率: {base_lr}
  - 批次大小: {args.batch_size}
  - 总训练轮数: {max_epoch}
  - 优化器: {optimizer_name}
  - 损失函数: {criterion_name}
"""
    print(config_info)
    log_f.write(config_info + "\n")
    
    best_iou = 0
    iter_num = 0
    # max_epoch = args.epochs
    max_iterations = len(trainloader) * max_epoch
    
    # 记录总体训练开始时间
    total_start_time = time.time()
    print(f"\n🚀 开始训练 - 总共 {max_epoch} 个epoch，每个epoch {len(trainloader)} 个batch")
    log_f.write(f"\n🚀 开始训练 - 总共 {max_epoch} 个epoch，每个epoch {len(trainloader)} 个batch\n")
    
    for epoch_num in range(max_epoch):
        # 记录epoch开始时间
        epoch_start_time = time.time()
        
        model.train()
        avg_meters = {'loss': AverageMeter(),
                      'iou': AverageMeter(),
                      'val_loss': AverageMeter(),
                      'val_iou': AverageMeter(),
                      'SE': AverageMeter(),
                      'PC': AverageMeter(),
                      'F1': AverageMeter(),
                      'ACC': AverageMeter()
                      }
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            outputs = model(volume_batch)
            
            loss = criterion(outputs, label_batch)
            iou, dice, _, _, _, _, _ = iou_score(outputs, label_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            avg_meters['loss'].update(loss.item(), volume_batch.size(0))
            avg_meters['iou'].update(iou, volume_batch.size(0))

        model.eval()
        with torch.no_grad():
            for i_batch, sampled_batch in enumerate(valloader):
                input, target = sampled_batch['image'], sampled_batch['label']
                input = input.cuda()
                target = target.cuda()
                
                output = model(input)
                loss = criterion(output, target)
                
                iou, _, SE, PC, F1, _, ACC = iou_score(output, target)
                avg_meters['val_loss'].update(loss.item(), input.size(0))
                avg_meters['val_iou'].update(iou, input.size(0))
                avg_meters['SE'].update(SE, input.size(0))
                avg_meters['PC'].update(PC, input.size(0))
                avg_meters['F1'].update(F1, input.size(0))
                avg_meters['ACC'].update(ACC, input.size(0))

        # 计算epoch训练时间
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        epoch_mins = int(epoch_duration // 60)
        epoch_secs = int(epoch_duration % 60)
        
        # 记录训练指标和时间
        log_message = (
            'epoch [%d/%d] (%dm %ds)  train_loss : %.4f, train_iou: %.4f '
            '- val_loss %.4f - val_iou %.4f - val_SE %.4f - val_PC %.4f - val_F1 %.4f - val_ACC %.4f'
            % (epoch_num, max_epoch, epoch_mins, epoch_secs, avg_meters['loss'].avg, avg_meters['iou'].avg,
               avg_meters['val_loss'].avg, avg_meters['val_iou'].avg, avg_meters['SE'].avg,
               avg_meters['PC'].avg, avg_meters['F1'].avg, avg_meters['ACC'].avg))
        
        print(log_message)
        log_f.write(log_message + "\n")
        log_f.flush()  # 确保及时写入文件

        # 保存最佳模型（仅保存模型权重）
        if avg_meters['val_iou'].avg > best_iou:
            best_iou = avg_meters['val_iou'].avg
            
            # 只保存模型权重
            best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
            torch.save(model.state_dict(), best_model_path)
            
            save_message = "=> saved best model at epoch %d with val_iou: %.4f" % (epoch_num, best_iou)
            print(save_message)
            log_f.write(save_message + "\n")
            log_f.flush()
    
    # 计算总体训练时间
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    total_hours = int(total_duration // 3600)
    total_mins = int((total_duration % 3600) // 60)
    total_secs = int(total_duration % 60)
    
    # 训练完成后的总结
    final_summary = f"""{"="*50}
🎉 训练完成！
⏱️  总训练时间: {total_hours}h {total_mins}m {total_secs}s
📈 最佳验证IoU: {best_iou:.4f}
💾 模型权重保存在: {checkpoint_dir}/best_model.pth
{"="*50}"""
    
    print(final_summary)
    log_f.write(final_summary + "\n")
    log_f.close()
    
    return "Training Finished!"

if __name__ == "__main__":
    train(args)

