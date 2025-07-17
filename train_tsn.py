
# coding=gb2312
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import Compose, Lambda
import os
from tqdm import tqdm
import argparse
from dataset.dataset import RadarSignalDataset
from model.CRLN import CRLN
from utils import PDWToDotMatrix, custom_collate

def parse_args():
    parser = argparse.ArgumentParser()
    # 数据集参数
    parser.add_argument('--data_path', type=str, default="data/radar_signal_samples_2500.npz",
                      help='数据集路径')
    parser.add_argument('--train_split', type=float, default=0.8,
                      help='训练集占比（默认：0.8）')
    parser.add_argument('--batch_size', type=int, default=1,
                      help='批次大小（默认：4）')
    parser.add_argument('--num_workers', type=int, default=0,
                      help='数据加载线程数')
    
    # 训练相关参数
    parser.add_argument('--epochs', type=int, default=40,
                      help='训练代数（默认：40）')
    parser.add_argument('--lr', type=float, default=0.00001,
                      help='初始学习率（默认：0.001）')
    parser.add_argument('--lr_gamma', type=float, default=0.1,
                      help='学习率衰减因子（默认：0.1）')
    parser.add_argument('--milestones', type=list, default=[20],
                      help='学习率衰减节点（默认：[20]）')
    
    # 模型保存与类型控制参数
    parser.add_argument('--save_dir', type=str, default="checkpoints",
                      help='模型保存目录')
    parser.add_argument('--save_name', type=str, default="adn",
                      help='模型保存文件名前缀')
    parser.add_argument('--type_id', type=int, default=1, choices=[1,2,3,4,5],
                      help='指定训练的雷达类型（1-5，对应论文中5类雷达）') 
    
    return parser.parse_args()

def main():
    args = parse_args()
    target_type = args.type_id  # 获取目标训练类型（1-5）
    
    # 1. 数据集加载与预处理（仅关注目标类型的样本）
    transform = Compose([
        Lambda(lambda x: x[:,:5]),  # 提取PDW特征（TOA、CF、PA、PW、DOA）
        PDWToDotMatrix()  # 映射为点阵图（符合论文3.1.1节PDW-点阵图映射逻辑）
    ])
    full_dataset = RadarSignalDataset(
        npz_file_path=args.data_path,
        transform=transform,
    )
    # 划分训练集和测试集
    train_size = int(args.train_split * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(
        full_dataset, [train_size, test_size]
    )
    # 数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        collate_fn=custom_collate
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        collate_fn=custom_collate
    )
    

    # 2. 模型与优化器配置（仅训练目标类型的ADN）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRLN().to(device)
    # 优化器）
    optimizer = optim.Adam(
        model.tsn.parameters(),  
        lr=args.lr
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=args.milestones, 
        gamma=args.lr_gamma
    )
    
    # 训练前冻结ADN和RISN的参数（不更新）
    for param in model.adn.parameters():
        param.requires_grad = False
    for param in model.risn.parameters():
        param.requires_grad = False

    best_acc = 0.0  # 初始化最佳像素准确率
    criterion_tsn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_loss_tsn = 0.0
        train_correct_pixels = 0  # 正确预测的像素数
        train_total_pixels = 0    # 总像素数

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            batch_loss = 0.0
            batch_loss_tsn = 0.0
            batch_correct = 0
            batch_total = 0

            for sample in batch:
                dot_matrix = sample['dot_matrix'].unsqueeze(0).to(device)  # [1,3,512,512]
                tsn_labels = sample['tsn_labels'].unsqueeze(0).to(device)  # [1,6,512,512]（已去除多余的unsqueeze，保持原形状）

                optimizer.zero_grad()
                outputs = model(dot_matrix)
                tsn_out = outputs['tsn']  # [1,6,512,512]

                # 计算损失（假设criterion_tsn是适用于多通道的损失函数，如CrossEntropyLoss需调整通道维度）
                loss_tsn = criterion_tsn(tsn_out, tsn_labels)
                loss = loss_tsn

                loss.backward()

                # ----------------------
                # 计算像素级准确率
                # ----------------------
                # 1. 对通道维度取最大值，得到每个像素的预测类别（shape: [1,512,512]）
                _, predicted = torch.max(tsn_out, dim=1)  # 沿通道维度（dim=1）取最大值
                # 2. 标签需转换为类别索引（若标签是one-hot格式，需先转换为单通道索引）
                # 假设tsn_labels是one-hot格式（6通道），转换为单通道索引（[1,512,512]）
                _, tsn_labels_idx = torch.max(tsn_labels, dim=1)
                # 3. 统计正确的像素数和总像素数
                batch_total_pixels = tsn_labels_idx.numel()  # 总像素数：1*512*512=262144
                batch_correct_pixels = (predicted == tsn_labels_idx).sum().item()  # 正确像素数

                # 累加批次统计量
                batch_correct += batch_correct_pixels
                batch_total += batch_total_pixels
                batch_loss += loss.item()
                batch_loss_tsn += loss_tsn.item()

            optimizer.step()

            # 累加 epoch 统计量
            train_loss += batch_loss
            train_loss_tsn += batch_loss_tsn
            train_correct_pixels += batch_correct
            train_total_pixels += batch_total

        # 计算训练集像素准确率
        train_acc = 100.0 * train_correct_pixels / train_total_pixels

        # ----------------------
        # 验证过程
        # ----------------------
        model.eval()
        test_loss = 0.0
        test_loss_tsn = 0.0
        test_correct_pixels = 0
        test_total_pixels = 0

        with torch.no_grad():
            for batch in test_loader:
                batch_test_loss = 0.0
                batch_test_loss_tsn = 0.0
                batch_test_correct = 0
                batch_test_total = 0

                for sample in batch:
                    dot_matrix = sample['dot_matrix'].unsqueeze(0).to(device)
                    tsn_labels = sample['tsn_labels'].unsqueeze(0).to(device)  # [1,6,512,512]

                    outputs = model(dot_matrix)
                    tsn_out = outputs['tsn']  # [1,6,512,512]

                    loss_tsn_val = criterion_tsn(tsn_out, tsn_labels)

                    # 计算验证集像素准确率（同训练集逻辑）
                    _, predicted = torch.max(tsn_out, dim=1)
                    _, tsn_labels_idx = torch.max(tsn_labels, dim=1)
                    batch_test_total_pixels = tsn_labels_idx.numel()
                    batch_test_correct_pixels = (predicted == tsn_labels_idx).sum().item()

                    batch_test_loss += loss_tsn_val.item()
                    batch_test_loss_tsn += loss_tsn_val.item()
                    batch_test_correct += batch_test_correct_pixels
                    batch_test_total += batch_test_total_pixels

                test_loss += batch_test_loss
                test_loss_tsn += batch_test_loss_tsn
                test_correct_pixels += batch_test_correct
                test_total_pixels += batch_test_total

        # 计算验证集像素准确率
        test_acc = 100.0 * test_correct_pixels / test_total_pixels
        scheduler.step()

        # 打印训练/验证结果
        print(f"Epoch {epoch+1}, "
              f"Train Loss: {train_loss/len(train_dataset):.4f}, "
              f"Train Pixel Acc: {train_acc:.2f}%, "
              f"TSN Train Loss: {train_loss_tsn/len(train_dataset):.4f}")
        print(f"          "
              f"Test Loss: {test_loss/len(test_dataset):.4f}, "
              f"Test Pixel Acc: {test_acc:.2f}%, "
              f"TSN Test Loss: {test_loss_tsn/len(test_dataset):.4f}\n")

        # 按最高验证像素准确率保存模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.tsn.state_dict(), os.path.join(args.save_dir, f"best_tsn_{args.save_name}_{best_acc:.2f}.pth"))
            print(f"Best model saved with Test Pixel Acc: {best_acc:.2f}%\n")

    # 保存最终模型
    torch.save(model.tsn.state_dict(), os.path.join(args.save_dir, f"final_tsn_{args.save_name}_{best_acc:.2f}.pth"))
    print(f"Training completed. Best Test Pixel Accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()