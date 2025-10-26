# -*- coding: utf-8 -*-
"""
任务 2.4(a) 数据集构建脚本
滑窗长度 = 8192 点，无重叠
48 kHz 数据降采样到 12 kHz → 时间窗统一为 682.7 ms
标签：N=0，OR=1，IR=2，B=3
划分：train 60 % ｜ val 20 % ｜ test 20 % （固定随机种子 42）
输出：6 个 .npy 文件 + 划分统计信息
"""
import os
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample
from sklearn.model_selection import train_test_split

# ========= 1. 参数 =========
WIN         = 8192          # 窗口长度
ORIGIN_12K  = 12000         # 故障数据原始采样率
ORIGIN_48K  = 48000         # 正常数据原始采样率
SEED        = 42            # 固定随机种子
SAVE_NPY    = True          # 是否保存 npy

# 文件夹→标签
LABEL_MAP   = {"N": 0, "OR": 1, "IR": 2, "B": 3}

# 你的顶层数据目录（修改成自己的）
BASE_DIR    = r".."

# ========= 2. 工具函数 =========
def load_de_time(path: str) -> np.ndarray:
    """读取 mat 并返回 DE_time 通道"""
    mat = loadmat(path)
    for k in mat:
        if k.endswith("_DE_time"):
            return mat[k].flatten()
    raise ValueError(f"未找到 DE_time 变量：{path}")

def resample_48k_to_12k(data: np.ndarray) -> np.ndarray:
    """48000 Hz → 12000 Hz，降采样 4 倍"""
    return resample(data, len(data) // 4)

def slide_window_no_overlap(data: np.ndarray, win: int):
    """无重叠滑窗 → (n_segments, win)"""
    n = len(data) // win
    return data[: n * win].reshape(-1, win)

def build_all_segments(folder_dict: dict):
    """遍历文件夹，返回 X, y （list）"""
    X, y = [], []
    for fault_type, folder_path in folder_dict.items():
        label = LABEL_MAP[fault_type]
        for root, _, files in os.walk(folder_path):
            for f in files:
                if not f.lower().endswith(".mat"):
                    continue
                filepath = os.path.join(root, f)
                sig = load_de_time(filepath)

                # 统一采样率
                if "48kHz" in root or "Normal" in root:
                    sig = resample_48k_to_12k(sig)

                segs = slide_window_no_overlap(sig, WIN)
                X.append(segs)
                y.append(np.full(segs.shape[0], label))
    return np.vstack(X), np.hstack(y)

# ========= 3. 文件夹集合 =========
folder_dict = {
    "N":  os.path.join(BASE_DIR, "48kHz_Normal_data"),
    "OR": os.path.join(BASE_DIR, "12kHz_DE_data", "OR"),
    "IR": os.path.join(BASE_DIR, "12kHz_DE_data", "IR"),
    "B":  os.path.join(BASE_DIR, "12kHz_DE_data", "B"),
}

# ========= 4. 主流程 =========
print(">>> 开始构建数据集 ...")
X, y = build_all_segments(folder_dict)
print(f"总样本数：{X.shape[0]}，维度：{X.shape[1]}")

# 6:2:2 两次划分
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=SEED, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp)

# ========= 5. 保存 =========
if SAVE_NPY:
    np.save("../data/raw_dataset/X_train.npy", X_train)
    np.save("../data/raw_dataset/y_train.npy", y_train)
    np.save("../data/raw_dataset/X_val.npy", X_val)
    np.save("../data/raw_dataset/y_val.npy", y_val)
    np.save("../data/raw_dataset/X_test.npy", X_test)
    np.save("../data/raw_dataset/y_test.npy", y_test)
    print(">>> 6 个 .npy 文件已保存到当前目录！")

# ========= 6. 打印统计 =========
print("\n>>> 数据集划分结果（段数）<<<")
for split, yt in zip(["训练集", "验证集", "测试集"],
                     [y_train, y_val, y_test]):
    total = len(yt)
    cls, cnt = np.unique(yt, return_counts=True)
    print(f"{split:6s}: 总计 {total:5d} 段", end=" → ")
    print(", ".join([f"{k}类={v}" for k, v in zip(cls, cnt)]))