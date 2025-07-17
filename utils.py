import numpy as np

class PDWToDotMatrix:
    def __call__(self, pdw_features):
        # PDW特征：[n,5]，对应TOA、CF、PA、PW、DOA
        toa = pdw_features[:, 0]
        cf = pdw_features[:, 1]
        pa = pdw_features[:, 2]
        pw = pdw_features[:, 3]
        doa = pdw_features[:, 4]
        
        # 归一化并映射到点阵图坐标和HSV通道
        x = (toa / (toa.max() + 1e-8) * 511).astype(np.int32)  # TOA→x坐标�?12x512�?
        y = (cf / (cf.max() + 1e-8) * 511).astype(np.int32)  # CF→y坐标
        h = (doa / 120 * 255).astype(np.float32)  
        s = (pa * 255).astype(np.float32)  
        v = (pw / 1 * 255).astype(np.float32)  
        
        dot_matrix = np.zeros((3, 512, 512), dtype=np.float32)
        for xi, yi, hi, si, vi in zip(x, y, h, s, v):
            dot_matrix[0, yi, xi] = hi / 255.0  
            dot_matrix[1, yi, xi] = si / 255.0  
            dot_matrix[2, yi, xi] = vi / 255.0  
        return dot_matrix
    
def custom_collate(batch):
    return batch  # 直接返回样本列表，不进行拼接