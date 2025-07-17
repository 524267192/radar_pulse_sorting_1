import numpy as np
import torch
from torch.utils.data import Dataset

class RadarSignalDataset(Dataset):
    def __init__(self, npz_file_path, transform=None):
        """
        初始化雷达信号数据集
        :param npz_file_path: .npz文件路径，包含2500个样本（对应论文中2500个样本的数据集设计{insert\_element\_0\_}）
        :param transform: 数据预处理变换（如归一化等）
        """
        self.data = np.load(npz_file_path)
        self.sample_keys = self.data.files  # 获取所有样本键（arr_0, arr_1, ..., arr_2499）
        self.transform = transform
        
    def __len__(self):
        return len(self.sample_keys)
    
    def __getitem__(self, idx):
        sample_key = self.sample_keys[idx]
        sample = self.data[sample_key]  # 形状[n,7]：前5列PDW特征，后2列（类型标签0-4、雷达编号）
        
        # 分离原始特征和标签
        pdw_features = sample[:, :5].astype(np.float32)  # 5维脉冲信号（TOA、CF、PA、PW、DOA）
        raw_type = sample[:, 5].astype(np.int64)  # 雷达类型标签（0-4）
        raw_id = sample[:, 6].astype(np.int64)    # 雷达编号
        
        # 生成TSN标签（6类：5类雷达+背景，与点阵图坐标对应）
        # 1. 计算点阵图坐标（与transform逻辑一致）
        toa = pdw_features[:, 0]
        cf = pdw_features[:, 1]
        x = (toa / (toa.max() + 1e-8) * 511).astype(np.int32)  # TOA→x坐标
        y = (cf / (cf.max() + 1e-8) * 511).astype(np.int32)  # CF→y坐标
        
        # 2. 构建512x512类型掩码
        tsn_mask = np.zeros((512, 512), dtype=np.int64)
        for xi, yi, t in zip(x, y, raw_type):
            tsn_mask[yi, xi] = t + 1  # 类型标签0-4转为1-5，区分背景0
        
        # 3. 转换为6类独热编码（[6,512,512]）
        tsn_labels = np.zeros((6, 512, 512), dtype=np.float32)
        for i in range(6):
            tsn_labels[i] = (tsn_mask == i).astype(np.float32)
        
        # 生成ADN标签（[5,3]独热编码，5类雷达×3类数量判决）
        adn_labels = np.zeros((5, 3), dtype=np.float32)  # 初始化5类×3类的独热矩阵
        for type_id in range(5):  # 遍历5种雷达类型（0-4）
            # 筛选当前类型的脉冲
            type_mask = (raw_type == type_id)
            type_rid = raw_id[type_mask] if np.any(type_mask) else []
            
            # 确定数量类别（0：无雷达；1：1部雷达；2：≥2部雷达）
            if not np.any(type_mask):
                count_label = 0
            else:
                unique_count = len(np.unique(type_rid))
                count_label = 1 if unique_count == 1 else 2
            
            # 独热编码赋值（对应列置1）
            adn_labels[type_id, count_label] = 1.0
        
        # 生成RISN标签：仅保留ADN判断为≥2部雷达的类型子图标签
        risn_labels_list = []
        for type_id in range(5):  # 原始类型为0-4（对应5种雷达）
            # 筛选当前类型的脉冲
            type_mask = (raw_type == type_id)
            type_pulses = sample[type_mask]  # 当前类型的所有脉冲
            type_x = x[type_mask]
            type_y = y[type_mask]
            type_rid = raw_id[type_mask]
            
            # 仅当当前类型含≥2部雷达时，生成RISN标签（符合论文中RISN的处理场景）
            if np.any(type_mask) and len(np.unique(type_rid)) >= 2:
                risn_mask = np.zeros((512, 512), dtype=np.int64)  # 0=背景
                target_id = np.unique(type_rid)[0]  # 当前类型中的首个雷达
                for xi, yi, rid in zip(type_x, type_y, type_rid):
                    if rid == target_id:
                        risn_mask[yi, xi] = 1  # 目标雷达
                    else:
                        risn_mask[yi, xi] = 2  # 其他雷达
                # 转换为4类独热编码（背景/目标雷达/其他雷达/丢失点）
                risn_label = np.zeros((4, 512, 512), dtype=np.float32)
                for i in range(4):
                    risn_label[i] = (risn_mask == i).astype(np.float32)
                risn_labels_list.append(risn_label)
        
        # 转换为张量
        adn_labels = torch.from_numpy(adn_labels)
        # RISN标签形状为[M,4,512,512]（M为需RISN处理的类型数），与网络输出直接匹配
        risn_labels = torch.from_numpy(np.stack(risn_labels_list, axis=0)) if risn_labels_list else torch.empty((0, 4, 512, 512))
        
        # 应用transform将PDW特征映射为点阵图（3×512×512）
        if self.transform:
            dot_matrix = self.transform(pdw_features)
        else:
            dot_matrix = pdw_features  # 实际应确保transform存在（映射为点阵图）
        
        return {
            'dot_matrix': torch.from_numpy(dot_matrix),  # 3×512×512点阵图
            'tsn_labels': torch.from_numpy(tsn_labels),  # 6×512×512类型分割标签
            'adn_labels': adn_labels,  # [5,3]独热编码，对应5类雷达的数量判决（0/1/≥2部）
            'risn_labels': risn_labels  # M×4×512×512个体分割标签（仅含需RISN处理的类型）
        }