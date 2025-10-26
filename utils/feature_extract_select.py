# -*- coding: utf-8 -*-
"""
任务2.4(b) 特征提取 + 特征选择
18 维 → 冗余剔除 → Top-10 (Spearman)
输出：
  X_train_feat.npy  (n_samples, 10)
  X_val_feat.npy
  X_test_feat.npy
  feat_selected_names.json
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

# ---------- 1. 参数 ----------
FS = 12_000                   # 统一采样率
N_FFT = 8192                  # FFT 点数
N_PER_SEG = 256               # STFT 每帧长度
TOP_K = 10                    # 最终保留特征数
REDUNDANT_TH = 0.9            # 冗余阈值

# ---------- 2. 特征提取函数 ----------
def rms(x):
    return np.sqrt(np.mean(x**2))

def peak_to_peak(x):
    return np.max(x) - np.min(x)

def crest_factor(x):
    return np.max(np.abs(x)) / rms(x)

def impulse_factor(x):
    return np.max(np.abs(x)) / np.mean(np.abs(x))

def skewness(x):
    return np.mean((x - np.mean(x))**3) / (np.std(x)**3 + 1e-8)

def kurtosis(x):
    return np.mean((x - np.mean(x))**4) / (np.std(x)**4 + 1e-8) - 3

def freq_features(yf, freqs):
    """频域 6 维"""
    rms_f = np.sqrt(np.mean(yf**2))
    fc = np.sum(yf * freqs) / np.sum(yf + 1e-8)
    var_f = np.mean((yf - np.mean(yf))**2)
    peak_f = freqs[np.argmax(yf)]
    skew_f = skewness(yf)
    kurt_f = kurtosis(yf)
    return [rms_f, fc, var_f, peak_f, skew_f, kurt_f]

def stft_features(Z, f_ax):
    """时频域 6 维"""
    rms_t = np.mean(np.sqrt(np.mean(np.abs(Z)**2, axis=0)))
    var_t = np.var(np.sqrt(np.mean(np.abs(Z)**2, axis=0)))
    kur_t = kurtosis(np.sqrt(np.mean(np.abs(Z)**2, axis=0)))
    skew_t = skewness(np.sqrt(np.mean(np.abs(Z)**2, axis=0)))
    peak_freq_mean = np.mean(f_ax[np.argmax(np.abs(Z), axis=0)])
    peak_freq_var = np.var(f_ax[np.argmax(np.abs(Z), axis=0)])
    return [rms_t, var_t, kur_t, skew_t, peak_freq_mean, peak_freq_var]

def extract_18feat(seg):
    """输入单条 8192 点 → 18 维向量"""
    # 时域
    t_f = [rms(seg), peak_to_peak(seg), kurtosis(seg), skewness(seg),
           crest_factor(seg), impulse_factor(seg)]
    # 频域
    yf = np.abs(np.fft.fft(seg))[:N_FFT//2]
    freqs = np.fft.fftfreq(N_FFT, 1/FS)[:N_FFT//2]
    f_f = freq_features(yf, freqs)
    # 时频域
    f, t, Z = stft(seg, fs=FS, nperseg=N_PER_SEG, boundary='zeros')
    tf_f = stft_features(Z, f)
    return np.array(t_f + f_f + tf_f)

# ---------- 3. 批量提取 ----------
def build_18feat(X):
    feats = [extract_18feat(x) for x in X]
    return np.array(feats)

# ---------- 4. Spearman 冗余剔除 + Top-K ----------
def select_features(X, y, top_k=TOP_K, rho_th=REDUNDANT_TH):
    n_feat = X.shape[1]
    rho_matrix = np.corrcoef(X, rowvar=False)
    # 计算与标签相关性
    rho_label = np.array([spearmanr(X[:, i], y)[0] for i in range(n_feat)])
    # 去掉冗余：|ρ|>rho_th 时保留与标签相关性更高的
    keep = set(range(n_feat))
    for i in range(n_feat):
        for j in range(i+1, n_feat):
            if abs(rho_matrix[i, j]) > rho_th:
                if abs(rho_label[i]) > abs(rho_label[j]):
                    keep.discard(j)
                else:
                    keep.discard(i)
    keep = list(keep)
    # 按 |ρ_label| 排序取 Top-K
    keep_sorted = sorted(keep, key=lambda x: abs(rho_label[x]), reverse=True)[:top_k]
    return keep_sorted, rho_label, rho_matrix

# ---------- 5. 主流程 ----------
def main():
    print(">>> 加载原始 8192 点数据 ...")
    X_train = np.load("../data/raw_dataset/X_train.npy")
    X_val   = np.load("../data/raw_dataset/X_val.npy")
    X_test  = np.load("../data/raw_dataset/X_test.npy")
    y_train = np.load("../data/raw_dataset/y_train.npy")

    print(">>> 提取 18 维特征（耗时几秒）...")
    X_train_18 = build_18feat(X_train)
    X_val_18   = build_18feat(X_val)
    X_test_18  = build_18feat(X_test)

    print(">>> Spearman 冗余剔除 + Top-10 选择 ...")
    feat_names = [f"T{i}" for i in range(6)] + [f"F{i}" for i in range(6)] + [f"TF{i}" for i in range(6)]
    selected, rho_label, rho_mat = select_features(X_train_18, y_train)

    print("选中特征序号:", selected)
    print("对应名称:", [feat_names[i] for i in selected])

    # 保存新特征
    np.save("../data/feature_dataset/X_train_feat.npy", X_train_18[:, selected])
    np.save("../data/feature_dataset/X_val_feat.npy", X_val_18[:, selected])
    np.save("../data/feature_dataset/X_test_feat.npy", X_test_18[:, selected])

    with open("feat_selected_names.json", "w") as f:
        json.dump([feat_names[i] for i in selected], f)

    # 画热力图
    plt.figure(figsize=(8, 6))
    plt.imshow(rho_mat, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(18), feat_names, rotation=45)
    plt.yticks(range(18), feat_names)
    plt.title("Spearman Correlation Matrix (18-D)")
    plt.tight_layout()
    plt.savefig("spearman_heatmap.png", dpi=300)
    plt.close()
    print(">>> 已保存：X_*_feat.npy + feat_selected_names.json + spearman_heatmap.png")

if __name__ == "__main__":
    main()