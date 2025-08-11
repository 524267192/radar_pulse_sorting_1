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
    parser = argparse.ArgumentParser(description='ADN网络单独训练脚本（基于论文第三章，按类型训练）')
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
        PDWToDotMatrix()  # 映射为点阵图（符合论文3.1.1节PDW-点阵图映射逻辑）  #这里转为图像了，用unet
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
    
    # # 加载预训练的TSN参数（冻结，不更新）
    # tsn_ckpt = torch.load("/root/autodl-tmp/pdw/checkpoints/final_tsn_adn_99.77.pth")
    # #tsn_state_dict = {k.replace('tsn.', ''): v for k, v in tsn_ckpt.items() if k.startswith('tsn.')}
    # model.tsn.load_state_dict(tsn_ckpt)
    
    # 冻结所有无关参数（TSN、其他类型ADN、所有RISN）
    for param in model.tsn.parameters():
        param.requires_grad = False  # 冻结TSN
    
    for param in model.risn.parameters():
        param.requires_grad = False  # 冻结所有RISN
    
    # 损失函数（ADN为分类任务，用交叉熵损失，符合论文3.1.2节）
    criterion_adn = nn.CrossEntropyLoss()
    
    # 优化器（仅优化目标类型ADN的参数）
    optimizer = optim.Adam(
        model.adn.parameters(),  # 仅目标ADN可训练
        lr=args.lr
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=args.milestones, 
        gamma=args.lr_gamma
    )
    

    # 3. 训练过程（仅处理目标类型的子图）
    os.makedirs(args.save_dir, exist_ok=True)
    best_acc = 0.0  # 记录目标类型ADN的最佳准确率

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in tqdm(train_loader, desc=f"Type {target_type} | Epoch {epoch+1}/{args.epochs}"):
            batch_loss = 0.0
            batch_correct = 0
            batch_total = 0

            for sample in batch:
                dot_matrix = sample['dot_matrix'].unsqueeze(0).to(device)  # [1,3,512,512]
                adn_label = sample['adn_labels'][target_type - 1].unsqueeze(0).to(device)  # 单个类型的标签（0/1/≥2）

                optimizer.zero_grad()
                outputs = model(dot_matrix,1)
                # 仅提取目标类型ADN的输出（对应位置为target_type-1）
                adn_out = outputs['adn']
                print(adn_out,adn_label)
                # 计算目标ADN的损失
                loss_adn = criterion_adn(adn_out, adn_label)
                loss = loss_adn

                loss.backward()
                optimizer.step()

                # 计算准确率（目标类型ADN的预测结果）
                _, predicted = torch.max(adn_out, dim=1)
                batch_correct += (predicted == adn_label).sum().item()
                batch_total += 1  # 每个样本对应1个类型的标签
                batch_loss += loss.item()

            # 累加 epoch 统计量
            train_loss += batch_loss
            train_correct += batch_correct
            train_total += batch_total

        # 计算训练集指标
        train_acc = 100.0 * train_correct / train_total
        avg_train_loss = train_loss / len(train_dataset)

        # ----------------------
        # 验证过程（仅验证目标类型）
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
                    adn_label = sample['adn_labels'][target_type - 1].unsqueeze(0).to(device)  # 单个类型的标签

                    outputs = model(dot_matrix,1)
                    adn_out = outputs['adn']

                    loss_adn_val = criterion_adn(adn_out, adn_label)

                    # 计算验证准确率
                    _, predicted = torch.max(adn_out, dim=1)
                    batch_test_correct += (predicted == adn_label).sum().item()
                    batch_test_total += 1
                    batch_test_loss += loss_adn_val.item()

                test_loss += batch_test_loss
                test_correct += batch_test_correct
                test_total += batch_test_total

        # 计算验证集指标
        test_acc = 100.0 * test_correct / test_total
        avg_test_loss = test_loss / len(test_dataset)
        scheduler.step()

        # 打印训练/验证结果（仅目标类型ADN）
        print(f"Type {target_type} | Epoch {epoch+1}, "
              f"Train Loss: {avg_train_loss:.4f}, "
              f"Train Acc: {train_acc:.2f}%")
        print(f"          "
              f"Test Loss: {avg_test_loss:.4f}, "
              f"Test Acc: {test_acc:.2f}%\n")

        # 保存目标类型ADN的最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(args.save_dir, 
                                    f"best_adn_type{target_type}_{args.save_name}_{best_acc:.2f}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Best Type {target_type} ADN saved with Test Acc: {best_acc:.2f}%\n")

    # 保存最终模型
    final_path = os.path.join(args.save_dir, 
                             f"final_adn_type{target_type}_{args.save_name}_{best_acc:.2f}.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Training completed for Type {target_type}. Best Test Accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()