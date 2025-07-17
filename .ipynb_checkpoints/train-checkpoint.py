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
from utils import PDWToDotMatrix,custom_collate

def parse_args():
    parser = argparse.ArgumentParser(description='CRLN网络训练脚本（基于论文第三章）')
    # 数据集参数
    parser.add_argument('--data_path', type=str, default="data/radar_signal_samples_2500.npz",
                      help='数据集路径')
    parser.add_argument('--train_split', type=float, default=0.8,
                      help='训练集占比（默认：0.8）')
    parser.add_argument('--batch_size', type=int, default=4,
                      help='批次大小（默认：4）')
    parser.add_argument('--num_workers', type=int, default=0,
                      help='数据加载线程数')
    
    # 训练相关参数
    parser.add_argument('--epochs', type=int, default=40,
                      help='训练代数（默认：40）')
    parser.add_argument('--lr', type=float, default=0.001,
                      help='初始学习率（默认：0.001）')
    parser.add_argument('--lr_gamma', type=float, default=0.1,
                      help='学习率衰减因子（默认：0.1）')
    parser.add_argument('--milestones', type=list, default=[20],
                      help='学习率衰减节点（默认：[20]）')
    
    # 模型保存参数
    parser.add_argument('--save_dir', type=str, default="checkpoints",
                      help='模型保存目录')
    parser.add_argument('--save_name', type=str, default="crln_epoch40.pth",
                      help='模型保存文件名')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. 数据集加载与预处理（适配第三章PDW-点阵图映射逻辑）
    transform = Compose([
        Lambda(lambda x: x[:,:5]),  # 提取PDW特征
        PDWToDotMatrix()  # 映射为点阵图
    ])
    full_dataset = RadarSignalDataset(
        npz_file_path=args.data_path,
        transform=transform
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
    

    # 2. 模型与优化器配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRLN().to(device)
    
    # 损失函数（匹配论文中网络损失设计）
    criterion_tsn = nn.BCELoss()  # 类型分割网络损失（二进制交叉熵）
    criterion_adn = nn.CrossEntropyLoss()  # 个数判决网络损失（交叉熵）
    criterion_risn = nn.BCELoss()  # 个体分割网络损失（二进制交叉熵）
    
    # 优化器与学习率调度
    optimizer = optim.Adam([p for p in model.adn.parameters() if p.requires_grad], lr=args.lr)
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=args.milestones, 
        gamma=args.lr_gamma
    )
    full_state_dict = torch.load('checkpoints/best_tsn_crln_epoch40.pth_99.76')
    
    tsn_state_dict = {
    k.replace('tsn.', ''): v  # 移除键名中的'tsn.'前缀，匹配TSN网络的参数名
    for k, v in full_state_dict.items()
    if k.startswith('tsn.')  # 仅保留TSN的参数
    }
    model.tsn.load_state_dict(tsn_state_dict)
    # 3. 训练过程
    os.makedirs(args.save_dir, exist_ok=True)
    # 训练前冻结TSN和RISN的参数（只更新ADN）
    for param in model.tsn.parameters():
        param.requires_grad = False
    for param in model.risn.parameters():
        param.requires_grad = False

    

    best_acc = 0.0  # 初始化最佳准确率

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            batch_loss = 0.0
            batch_correct = 0
            batch_total = 0

            for sample in batch:
                dot_matrix = sample['dot_matrix'].unsqueeze(0).to(device)  # [1,3,512,512]
                adn_labels = sample['adn_labels'].to(device)  # [5]（雷达数量标签：0/1/≥2）

                optimizer.zero_grad()
                outputs = model(dot_matrix)
                adn_out = outputs['adn']  # [B,3]（B为当前批次处理的样本数，通常为5类雷达的数量）
                print(adn_out,adn_labels)
                # 计算ADN损失（雷达数量分类任务）
                loss_adn = criterion_adn(adn_out, adn_labels)
                loss = loss_adn

                loss.backward()

                # 计算分类准确率
                _, predicted = torch.max(adn_out, dim=1)
                batch_correct += (predicted == adn_labels).sum().item()
                batch_total += adn_labels.size(0)
                batch_loss += loss.item()

            optimizer.step()

            # 累加 epoch 统计量
            train_loss += batch_loss
            train_correct += batch_correct
            train_total += batch_total

        # 计算训练集准确率
        train_acc = 100.0 * train_correct / train_total

        # ----------------------
        # 验证过程
        # ----------------------
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for batch in test_loader:
                batch_test_loss = 0.0
                batch_test_correct = 0
                batch_test_total = 0

                for sample in batch:
                    dot_matrix = sample['dot_matrix'].unsqueeze(0).to(device)
                    adn_labels = sample['adn_labels'].to(device)  # [1,3]

                    outputs = model(dot_matrix)
                    adn_out = outputs['adn']  # [B,3]

                    loss_adn_val = criterion_adn(adn_out, adn_labels)

                    # 计算验证集准确率
                    _, predicted = torch.max(adn_out, dim=1)
                    batch_test_correct += (predicted == adn_labels).sum().item()
                    batch_test_total += adn_labels.size(0)
                    batch_test_loss += loss_adn_val.item()

                test_loss += batch_test_loss
                test_correct += batch_test_correct
                test_total += batch_test_total

        # 计算验证集准确率
        test_acc = 100.0 * test_correct / test_total
        scheduler.step()

        # 打印训练/验证结果
        print(f"Epoch {epoch+1}, "
              f"Train Loss: {train_loss/len(train_dataset):.4f}, "
              f"Train Acc: {train_acc:.2f}%, "
              f"ADN Train Loss: {train_loss/len(train_dataset):.4f}")
        print(f"          "
              f"Test Loss: {test_loss/len(test_dataset):.4f}, "
              f"Test Acc: {test_acc:.2f}%, "
              f"ADN Test Loss: {test_loss/len(test_dataset):.4f}\n")

        # 按最高验证准确率保存模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(args.save_dir, f"best_adn_{args.save_name}_{best_acc:.2f}.pth"))
            print(f"Best model saved with Test Acc: {best_acc:.2f}%\n")

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(args.save_dir, f"final_adn_{args.save_name}_{best_acc:.2f}.pth"))
    print(f"Training completed. Best Test Accuracy: {best_acc:.2f}%")
if __name__ == "__main__":
    main()