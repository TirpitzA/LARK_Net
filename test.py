import os
import random
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader.dataset import MedicalDataSets
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from albumentations import RandomRotate90, Resize

from utils.util import AverageMeter
import utils.losses as losses
from utils.metrics import iou_score

from network.LARK_Net import LARK_Net


def seed_torch(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


seed_torch(41)

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="LARK_Net",choices=["LARK_Net"], help='model')
parser.add_argument('--base_dir', type=str, default="./data/ddti", help='dir')
parser.add_argument('--train_file_dir', type=str, default="ddti_train.txt", help='dir')
parser.add_argument('--val_file_dir', type=str, default="ddti_val.txt", help='dir')
parser.add_argument('--base_lr', type=float, default=0.01,help='segmentation network learning rate')   #0.01
parser.add_argument('--batch_size', type=int, default=8,help='batch_size per gpu')
args = parser.parse_args()


def getDataloader():
    img_size = 256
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

    trainloader = DataLoader(db_train, batch_size=8, shuffle=True,
                             num_workers=8, pin_memory=False)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False,
                           num_workers=1)
    return trainloader, valloader


def get_model(args):
    if args.model == "LARK_Net":
        model = LARK_Net()

    else:
        model = None
        print("model err")
        exit(0)
    return model.cuda()


def test(args):
    # 加载数据集
    _, valloader = getDataloader()

    # 获取模型
    model = get_model(args)
    print("Testing with model: {}".format(args.model))

    # 加载模型权重
    model_path = f'checkpoint/ddti/LARK_Net/best_model.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Loaded model weights from {model_path}")
    else:
        print(f"Model weights not found at {model_path}")
        return

    # 定义损失函数
    criterion = losses.__dict__['BCEDiceLoss']().cuda()

    # 设置模型为评估模式
    model.eval()

    avg_meters = {'val_loss': AverageMeter(),
                  'val_iou': AverageMeter(),
                  'SE': AverageMeter(),
                  'PC': AverageMeter(),
                  'F1': AverageMeter(),
                  'ACC': AverageMeter()
                  }

    # 不需要计算梯度，因此使用 torch.no_grad()
    with torch.no_grad():
        for i_batch, sampled_batch in enumerate(valloader):
            input, target = sampled_batch['image'], sampled_batch['label']
            input = input.cuda()
            target = target.cuda()

            # 前向传播
            output = model(input)
            loss = criterion(output, target)

            # 计算各项指标
            iou, _, SE, PC, F1, _, ACC = iou_score(output, target)

            # 更新统计数据
            avg_meters['val_loss'].update(loss.item(), input.size(0))
            avg_meters['val_iou'].update(iou, input.size(0))
            avg_meters['SE'].update(SE, input.size(0))
            avg_meters['PC'].update(PC, input.size(0))
            avg_meters['F1'].update(F1, input.size(0))
            avg_meters['ACC'].update(ACC, input.size(0))

    # 打印最终结果
    print(
        'Test results: '
        '- val_loss %.4f - val_iou %.4f - val_SE %.4f - val_PC %.4f - val_F1 %.4f - val_ACC %.4f'
        % (avg_meters['val_loss'].avg, avg_meters['val_iou'].avg, avg_meters['SE'].avg,
           avg_meters['PC'].avg, avg_meters['F1'].avg, avg_meters['ACC'].avg)
    )

    return "Testing Finished!"



if __name__ == "__main__":
    # train(args)
    test(args)
