import torch.nn as nn
import torch

class TypeSegmentationNetwork(nn.Module):
    """类型分割网络（TSN）：9层U-Net，输出6通道mask（含背景），符合论文中CRLN网络的语义分割功能定义{insert\_element\_0\_}"""
    def __init__(self):
        super().__init__()
        # 编码器（下采样，4层下采样模块+1层瓶颈层，共5层）
        self.encoder = nn.Sequential(
            # 第1层：输入3通道→64通道，下采样至256×256
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：64×256×256{insert\_element\_1\_}
            
            # 第2层：64通道→128通道，下采样至128×128
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：128×128×128{insert\_element\_2\_}
            
            # 第3层：128通道→256通道，下采样至64×64
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：256×64×64{insert\_element\_3\_}
            
            # 第4层：256通道→512通道，下采样至32×32
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 输出：512×32×32{insert\_element\_4\_}
            
            # 第5层（瓶颈层）：保持512通道，尺寸32×32
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)  # 输出：512×32×32{insert\_element\_5\_}
        )
        
        # 解码器（上采样，4层上采样模块，与编码器对称，共4层）
        self.decoder = nn.Sequential(
            # 第6层：512通道→512通道，上采样至64×64
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：512×64×64{insert\_element\_6\_}
            
            # 第7层：512通道→256通道，上采样至128×128
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：256×128×128{insert\_element\_7\_}
            
            # 第8层：256通道→128通道，上采样至256×256
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：128×256×256{insert\_element\_8\_}
            
            # 第9层：128通道→64通道，上采样至512×512，最终输出6通道
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 输出：64×512×512{insert\_element\_9\_}
            
            # 输出层：64通道→6通道（5类雷达+背景），Softmax激活
            nn.Conv2d(64, 6, 1),
            nn.Softmax(dim=1)  # 输出：6×512×512{insert\_element\_10\_}
        )
    
    def forward(self, x):
        # 输入：[B, 3, 512, 512]，输出：[B, 6, 512, 512]，与论文中TSN输出尺寸一致{insert\_element\_11\_}
        return self.decoder(self.encoder(x))


class AmountDecisionNetwork(nn.Module):
    """个数判决网络（ADN）：3层结构，输出3类（0/1/≥2部雷达）"""
    def __init__(self):
        super().__init__()
        # 特征提取器（3层卷积+池化）
        self.features = nn.Sequential(
            # 第1层：输入3通道→64通道，下采样至256x256
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x256x256
            
            # 第2层：64通道→128通道，下采样至128x128
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128x128x128
            
            # 第3层：128通道→256通道，下采样至64x64（最终特征图）
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)   # 256x64x64
        )
        
        # 分类器（精简全连接层）
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # 输入维度：256通道 × 64×64特征图
            nn.Linear(256 * 64 * 64, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3),  # 输出3类
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

class RecurrentIndividualSegmentationNetwork(nn.Module):
    """个体逐次分割网络（RISN）：4层U-Net，输出4通道mask"""
    def __init__(self):
        super().__init__()
        # 编码器
        self.encoder = nn.Sequential(
            # 第1层
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x256x256 -> 64x128x128
            
            # 第2层
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128x128x128 -> 128x64x64
            
            # 第3层
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 256x64x64 -> 256x32x32
            
            # 第4层（瓶颈层）
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)  # 512x32x32
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            # 第4层
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 256x64x64
            
            # 第3层
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 128x128x128
            
            # 第2层
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 64x256x256
            
            # 第1层
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 64x512x512
            
            nn.Conv2d(64, 4, 1),  # 输出4通道（背景/雷达1/其他雷达/丢失点）
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))

class CRLN(nn.Module):
    """级联-循环回路网络（CRLN）整体结构"""
    def __init__(self):
        super().__init__()
        self.tsn = TypeSegmentationNetwork()
        self.adn = AmountDecisionNetwork()
        self.risn = RecurrentIndividualSegmentationNetwork()
    
    def forward(self, x):
        # 1. 类型分割网络（TSN）输出：[B,6,512,512]（6类：5类雷达+背景）
        tsn_out = self.tsn(x)  # 对应论文中"先语义分割提取同类型雷达"的步骤
        
        # 2. 初始化输出容器
        adn_outs = []
        risn_outs = []
        results = []  # 存储最终单雷达子图
        
            
        
        # 3. 循环处理每个样本的类型子图
        batch_size = x.size(0)
        
        
        for b in range(batch_size):
            for type_id in range(1, 6):
                 # 1. 提取当前类型子图
                type_mask = (tsn_out[b, type_id] > 0.5).float().unsqueeze(0)  # [1,512,512]
                seg_x = x[b].unsqueeze(0) * type_mask  # [1,3,512,512]

                # 2. 第一步ADN判断
                adn_out = self.adn(seg_x)
                adn_outs.append(adn_out)
        return {
            'tsn': tsn_out,  # TSN输出用于损失计算
            'adn': torch.cat(adn_outs, dim=0),  # 所有ADN输出：[B×5,3]
            }
    
    
    
    
        for b in range(batch_size):
            for type_id in range(1, 6):  # 遍历5种雷达类型
                # 1. 提取当前类型子图
                type_mask = (tsn_out[b, type_id] > 0.5).float().unsqueeze(0)  # [1,512,512]
                print(x[b].unsqueeze(0).size(),type_mask.size())
                seg_x = x[b].unsqueeze(0) * type_mask  # [1,3,512,512]

                # 2. 第一步ADN判断
                adn_out = self.adn(seg_x)
                adn_outs.append(adn_out)
                
                radar_count = torch.argmax(adn_out, dim=1).item()  # 0:无雷达；1:1个；2:≥2个

                # 3. 根据第一步结果直接处理简单情况，避免冗余递归
                if radar_count == 0:
                    # 无雷达：直接跳过，无需后续操作
                    continue
                elif radar_count == 1:
                    # 1个雷达：直接加入结果，无需递归
                    results.append((seg_x, type_id))
                else:  # radar_count ≥2（即argmax=2）
                    # 多雷达：进入循环递归分割
                    current_subgraphs = [seg_x]
                    while current_subgraphs:
                        subgraph = current_subgraphs.pop(0)
                        # 对当前子图判断（递归中的ADN，此时主要处理分割后的剩余子图）
                        adn_recur = self.adn(subgraph)
                        count = torch.argmax(adn_recur, dim=1).item()

                        if count == 0:
                            # 剩余子图无雷达：跳过
                            continue
                        elif count == 1:
                            # 剩余子图有1个雷达：加入结果
                            results.append((subgraph, type_id))
                        else:  # count ≥2
                            # 剩余子图仍有多雷达：调用RISN分割
                            risn_out = self.risn(subgraph)
                            risn_outs.append(risn_out)
                            # 提取目标雷达和剩余雷达掩码
                            radar1_mask = (risn_out[0, 1] > 0.5).float().unsqueeze(0)
                            radar_remaining_mask = (risn_out[0, 2] > 0.5).float().unsqueeze(0)
                            # 目标雷达加入结果，剩余雷达继续分割
                            results.append((subgraph * radar1_mask, type_id))
                            current_subgraphs.append(subgraph * radar_remaining_mask)

        # 返回符合论文要求的输出格式
        return {
            'tsn': tsn_out,  # TSN输出用于损失计算
            'adn': torch.cat(adn_outs, dim=0),  # 所有ADN输出：[B×5,3]
            'risn': torch.cat(risn_outs, dim=0) if risn_outs else torch.empty(0),  # 所有RISN输出：[M,4,512,512]
            'results': results  # 最终分割的单雷达子图
        }