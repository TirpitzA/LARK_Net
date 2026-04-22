import os
import random
import argparse

from glob import glob
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', type=str, default="CVC-ClinicDB", help='dataset_name')
parser.add_argument('--dataset_root', type=str, default="./data", help='dir')

parser.add_argument('--num_samples', type=int, default=612, help='Number of images to sample')   #设置数据集样本数量
args = parser.parse_args()


if __name__ == '__main__':
    name = args.dataset_name
    root = os.path.join(args.dataset_root, args.dataset_name)

    # 获取所有图像文件路径
    img_paths = glob(os.path.join(root, 'images', '*.png'))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_paths]

    # 随机选择指定数量的图像
    selected_img_ids = random.sample(img_ids, args.num_samples)

    # 划分训练集和验证集
    train_img_ids, val_img_ids = train_test_split(selected_img_ids, test_size=0.3, random_state=random.randint(0, 1024))

    # 保存训练集图像ID
    with open(os.path.join(root, f'{name}_train.txt'), 'w') as file:
        for img_id in train_img_ids:
            file.write(f"{img_id}\n")
    print(f"训练集文件已生成：{os.path.join(root, f'{name}_train.txt')}")

    # 保存验证集图像ID
    with open(os.path.join(root, f'{name}_val.txt'), 'w') as file:
        for img_id in val_img_ids:
            file.write(f"{img_id}\n")
    print(f"验证集文件已生成：{os.path.join(root, f'{name}_val.txt')}")