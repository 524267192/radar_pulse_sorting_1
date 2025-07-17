import numpy as np
import random

# 雷达类型及对应标签（按要求设置）
RADAR_TYPES = {
    "常规雷达": 0,
    "抖动雷达": 1,
    "参差雷达": 2,
    "捷变频雷�?: 3,
    "脉组捷变频雷�?: 4
}

# 雷达参数范围（参考论文表3.7�?.6中的随机参数设置�?
RADAR_PARAMS = {
    "常规雷达": {
        "pri_range": (0.01, 0.02),    # PRI范围（ms�?
        "freq_range": (500, 1000),    # 载频范围（MHz�?
        "pa_range": (0, 1),           # 脉冲幅度范围（V�?
        "pw_range": (0.1, 1),         # 脉冲宽度范围（μs�?
        "doa_range": (0, 120),        # 到达角范围（度）
        "count_range": (1, 3)         # 每个样本中该类型雷达数量范围
    },
    "抖动雷达": {
        "pri_range": (0.01, 0.02),
        "jitter_rate": (0.5, 0.7),    # 抖动率范�?
        "freq_range": (500, 1000),
        "pa_range": (0, 1),
        "pw_range": (0.1, 1),
        "doa_range": (0, 120),
        "count_range": (1, 3)
    },
    "参差雷达": {
        "pri_range": (0.01, 0.06),    # 参差PRI范围（ms�?
        "freq_range": (500, 1000),
        "pa_range": (0, 1),
        "pw_range": (0.1, 1),
        "doa_range": (0, 120),
        "count_range": (1, 3)
    },
    "捷变频雷�?: {
        "pri_range": (0.01, 0.02),
        "freq_total_band": (300, 600),# 总带宽（MHz�?
        "freq_hop_step": (40, 60),    # 跳频步长（MHz�?
        "pa_range": (0, 1),
        "pw_range": (0.1, 1),
        "doa_range": (0, 120),
        "count_range": (1, 3)
    },
    "脉组捷变频雷�?: {
        "pri_range": (0.01, 0.02),
        "freq_total_band": (300, 600),
        "freq_hop_step": (40, 60),
        "pa_range": (0, 1),
        "pw_range": (0.1, 1),
        "doa_range": (0, 120),
        "count_range": (1, 3)
    }
}

def generate_single_radar_pdw(radar_type, radar_id, duration=1.0):
    params = RADAR_PARAMS[radar_type]
    radar_type_id = RADAR_TYPES[radar_type]  # 获取类型标签
    
    # 计算脉冲数量（根据PRI和仿真时长）
    pri_base = random.uniform(*params["pri_range"])
    n_pulses = int(duration / pri_base) + 1  # 脉冲�?= 时长 / 平均PRI
    
    # 生成TOA序列（到达时间）
    toa = np.cumsum([pri_base] * n_pulses)  # 初始TOA序列
    if radar_type == "抖动雷达":
        # 抖动雷达添加PRI抖动（参考论文中抖动率设置）
        jitter = random.uniform(*params["jitter_rate"]) * pri_base
        toa += np.random.uniform(-jitter, jitter, n_pulses)
    toa = toa[toa <= duration]  # 确保TOA不超过仿真时�?
    
    # 生成载频（CF�?
    if radar_type in ["捷变频雷�?, "脉组捷变频雷�?]:
        # 捷变频雷达生成跳频序列（参考论文中总带宽和跳频步长�?
        start_freq = random.uniform(500, 1000 - params["freq_total_band"][1])
        freq = []
        current_freq = start_freq
        for _ in range(len(toa)):
            freq.append(current_freq)
            # 随机触发跳频（脉组捷变频可调整跳频概率）
            hop_prob = 0.3 if radar_type == "捷变频雷�? else 0.5
            if random.random() < hop_prob:
                current_freq += random.uniform(*params["freq_hop_step"])
                current_freq = min(current_freq, start_freq + params["freq_total_band"][1])
        freq = np.array(freq)
    else:
        # 非捷变频雷达使用固定范围的载�?
        freq = np.random.uniform(*params["freq_range"], len(toa))
    
    # 生成其他PDW参数（PA、PW、DOA�?
    pa = np.random.uniform(*params["pa_range"], len(toa))    # 脉冲幅度
    pw = np.random.uniform(*params["pw_range"], len(toa))    # 脉冲宽度
    doa = np.random.uniform(*params["doa_range"], len(toa))  # 到达�?
    
    # 构造PDW矩阵（前5列为特征：TOA, CF, PA, PW, DOA�?
    pdw_features = np.column_stack([toa, freq, pa, pw, doa])
    # 添加标签（后2列：雷达类型标签、雷达编号）
    labels = np.array([[radar_type_id, radar_id]] * len(toa))
    return np.column_stack([pdw_features, labels])

def generate_sample(duration=1.0):
    all_pdw = []
    radar_id = 0  # 雷达编号（区分同一类型的不同雷达）
    
    # 为每种雷达类型生成随机数量的雷达（参考论文中样本内雷达数量设置）
    for radar_type in RADAR_TYPES:
        count = random.randint(*RADAR_PARAMS[radar_type]["count_range"])
        for _ in range(count):
            # 生成单部雷达的PDW及标�?
            radar_pdw = generate_single_radar_pdw(radar_type, radar_id, duration)
            all_pdw.append(radar_pdw)
            radar_id += 1
    
    # 合并所有雷达的PDW并按TOA升序排序（还原真实接收时序，🔶1-159🔶�?
    sample = np.vstack(all_pdw)
    sample = sample[sample[:, 0].argsort()]  # 按TOA（第0列）排序
    return sample

# 生成2500个样本并保存
if __name__ == "__main__":
    num_samples = 2500
    samples = []
    for i in range(num_samples):
        # 每个样本仿真时长设为1ms（可根据需要调整）
        sample = generate_sample(duration=1.0)
        samples.append(sample)
        if (i + 1) % 100 == 0:
            print(f"已生�?{i + 1}/{num_samples} 个样�?)
    
    # 保存为npz文件（支持多个不同形状的数组�?
    np.savez("radar_signal_samples_2500.npz", *samples)
    print(f"2500个样本生成完成，保存�?radar_signal_samples_2500.npz")