import torch.nn as nn
import torch


class TypeSegmentationNetwork(nn.Module):
    """类型分割网络（TSN）：依据表3.4设计的9层U-Net结构"""
    def __init__(self):
        super().__init__()
        # 编码器（下采样，4层，表3.4左半部分）
        self.encoder = nn.Sequential(
            # 第1层：输入3通道→64通道，输出256×256
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 下采样至256×256
            
            # 第2层：64→128通道，输出128×128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 下采样至128×128
            
            # 第3层：128→256通道，输出64×64
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 下采样至64×64
            
            # 第4层：256→512通道，输出32×32
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)   # 下采样至32×32
        )
        
        # 解码器（上采样，4层，表3.4右半部分）
        self.decoder = nn.Sequential(
            # 第5层：512→512通道，输出64×64
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 上采样至64×64
            
            # 第6层：512→256通道，输出128×128
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 上采样至128×128
            
            # 第7层：256→128通道，输出256×256
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 上采样至256×256
            
            # 第8层：128→64通道，输出512×512
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 上采样至512×512
            
            # 第9层：输出层，64→6通道（表3.4输出层定义）
            nn.Conv2d(64, 6, kernel_size=1),  # 1×1卷积调整通道数
            nn.Softmax(dim=1)  # 输出6类概率分布
        )
    
    def forward(self, x):
        # 编码器→解码器前向传播，符合表3.4的级联流程
        x_encoded = self.encoder(x)
        x_decoded = self.decoder(x_encoded)
        return x_decoded


class AmountDecisionNetwork(nn.Module):
    """个数判决网络（ADN）：6层结构，输出3类（0/1/≥2部雷达），符合论文3.1.2节定义"""
    def __init__(self):
        super().__init__()
        # 特征提取器（4层卷积+池化，共4层）
        self.features = nn.Sequential(
            # 第1层：3→64通道，下采样至256×256
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：64×256×256
            
            # 第2层：64→128通道，下采样至128×128
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：128×128×128
            
            # 第3层：128→256通道，下采样至64×64
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：256×64×64
            
            # 第4层：256→512通道，下采样至32×32
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：512×32×32
        )
        
        # 分类器（2层全连接+输出层，共2层，总层数6层）
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 32 * 32, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 3),  # 输出3类
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class RecurrentIndividualSegmentationNetwork(nn.Module):
    """个体逐次分割网络（RISN）：9层U-Net，输出4通道mask，符合论文3.1.2节定义"""
    def __init__(self):
        super().__init__()
        # 编码器（与TSN结构一致，5层）
        self.encoder = nn.Sequential(
            # 第1层：3→64通道，下采样至256×256
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：64×256×256
            
            # 第2层：64→128通道，下采样至128×128
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：128×128×128
            
            # 第3层：128→256通道，下采样至64×64
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：256×64×64
            
            # 第4层：256→512通道，下采样至32×32
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)   # 输出：512×32×32
        )
        
        # 解码器（与TSN结构一致，4层，输出通道改为4）
        self.decoder = nn.Sequential(
            # 第5层：512→512通道，上采样至64×64
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：512×64×64
            
            # 第6层：512→256通道，上采样至128×128
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：256×128×128
            
            # 第7层：256→128通道，上采样至256×256
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：128×256×256
            
            # 第8层：128→64通道，上采样至512×512
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：64×512×512
            
            # 第9层：输出4通道（背景/雷达1/其他雷达/丢失点）
            nn.Conv2d(64, 4, 1),
            nn.Softmax(dim=1)  # 输出：4×512×512
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))


class CRLN(nn.Module):
    """级联-循环回路网络（CRLN）：1个TSN+5个ADN+5个RISN，符合论文3.1.2节结构"""
    def __init__(self):
        super().__init__()
        self.tsn = TypeSegmentationNetwork()  # 类型分割网络（1个）
        # 5个ADN（每类雷达对应1个，分别处理5种雷达类型）
        self.adn =AmountDecisionNetwork()# nn.ModuleList([AmountDecisionNetwork() for _ in range(5)])
        # 5个RISN（每类雷达对应1个，与ADN一一对应）
        self.risn =RecurrentIndividualSegmentationNetwork()# nn.ModuleList([RecurrentIndividualSegmentationNetwork() for _ in range(5)])
    
    def forward(self, x,type_id):
        # 1. TSN语义分割：输出[B,6,512,512]（5类雷达+背景）
        tsn_out = self.tsn(x)  # 对应论文"先语义分割提取同类型雷达"{insert\_element\_0\_}
        
        # 2. 初始化输出容器
        adn_outs = []  # 存储所有ADN输出（按类型区分）
        risn_outs = []  # 存储所有RISN输出（按类型区分）
        results = []  # 存储最终单雷达子图（含类型信息）
        
        
        batch_size = x.size(0)
        
        
        
        for b in range(batch_size):
            type_mask = (tsn_out[b, type_id] > 0.5).float().unsqueeze(0)  # [1,512,512]
            seg_x = x[b].unsqueeze(0) * type_mask  # 单类型子图：[1,3,512,512]
            adn_out = self.adn(seg_x)  # 输出[1,3]（0:无雷达；1:1个；2:≥2个）
            adn_outs.append(adn_out)
        return {
            'tsn': tsn_out,  # TSN输出用于语义分割损失计算
            'adn': torch.cat(adn_outs, dim=0),  # 所有ADN输出：[B×5,3]
            #'risn': torch.cat(risn_outs, dim=0) if risn_outs else torch.empty(0),  # 所有RISN输出：[M,4,512,512]
            #'results': results  # 最终分割的单雷达子图及类型
        }
        '''
        # 遍历5类雷达（type_id=1~5，跳过背景通道0）
        for type_id in range(1, 6):
            # 提取当前类型子图（基于TSN输出的掩码）
            type_mask = (tsn_out[b, type_id] > 0.5).float().unsqueeze(0)  # [1,512,512]
            seg_x = x[b].unsqueeze(0) * type_mask  # 单类型子图：[1,3,512,512]
            
            # 3. 调用当前类型专属ADN判断雷达数量
            adn = self.adns[type_id - 1]  # 索引0-4对应类型1-5
            adn_out = adn(seg_x)  # 输出[1,3]（0:无雷达；1:1个；2:≥2个）
            adn_outs.append(adn_out)
        '''
        '''
        radar_count = torch.argmax(adn_out, dim=1).item()
        
        # 4. 按ADN结果处理：无雷达则跳过
        if radar_count == 0:
            continue
        
        # 5. 递归分割逻辑（仅处理含雷达的子图）
        current_subgraphs = [seg_x]
        while current_subgraphs:
            subgraph = current_subgraphs.pop(0)
            # 递归调用当前类型ADN重新判断
            adn_recur = adn(subgraph)
            count = torch.argmax(adn_recur, dim=1).item()
            
            if count == 1:
                # 单雷达子图：直接加入结果
                results.append((subgraph, type_id))
            elif count >= 2:
                # 多雷达子图：调用当前类型专属RISN分割
                risn = self.risns[type_id - 1]
                risn_out = risn(subgraph)  # 输出[1,4,512,512]（背景/目标雷达/其他雷达/丢失点）
                risn_outs.append(risn_out)
                # 提取目标雷达（通道1）和剩余雷达（通道2）的掩码
                radar1_mask = (risn_out[0, 1] > 0.5).float().unsqueeze(0)
                radar_remaining_mask = (risn_out[0, 2] > 0.5).float().unsqueeze(0)
                # 目标雷达加入结果，剩余子图继续分割
                results.append((subgraph * radar1_mask, type_id))
                current_subgraphs.append(subgraph * radar_remaining_mask)
        '''
        
        # 返回符合论文要求的输出格式（用于损失计算和结果分析）
        return {
            'tsn': tsn_out,  # TSN输出用于语义分割损失计算
            'adn': torch.cat(adn_outs, dim=0),  # 所有ADN输出：[B×5,3]
            #'risn': torch.cat(risn_outs, dim=0) if risn_outs else torch.empty(0),  # 所有RISN输出：[M,4,512,512]
            #'results': results  # 最终分割的单雷达子图及类型
        }