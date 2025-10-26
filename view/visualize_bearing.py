import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.fft import fft
from scipy.signal import stft
plt.rcParams["font.family"] = "SimHei"  # 设置中文字体为黑体
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
# ========== 1. 路径配置 ==========
base_path = r".."

files = {
    "Normal": os.path.join(base_path, "48kHz_Normal_data", "N_0.mat"),
    "OR": os.path.join(base_path, "12kHz_DE_data", "OR", "Centered", "0007", "OR007@6_0.mat"),
    "IR": os.path.join(base_path, "12kHz_DE_data", "IR", "0007", "IR007_0.mat"),
    "B": os.path.join(base_path, "12kHz_DE_data", "B", "0007", "B007_0.mat")
}

# ========== 2. 读取函数 ==========
def read_mat_de(filepath):
    mat = scipy.io.loadmat(filepath)
    for key in mat:
        if key.endswith("_DE_time"):
            return mat[key].flatten()
    raise ValueError("未找到 DE_time 数据")

# ========== 3. 画图保存函数 ==========
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"已保存图像：{filename}")

# ========== 4. 时域图 ==========
plt.figure(figsize=(10, 6))
for label, path in files.items():
    data = read_mat_de(path)[:2048]
    plt.plot(data, label=label)
plt.title("时域波形对比（前2048点）")
plt.xlabel("采样点")
plt.ylabel("加速度")
plt.legend()
save_plot("时域波形对比.png")

# ========== 5. 频域图（FFT） ==========
plt.figure(figsize=(10, 6))
for label, path in files.items():
    data = read_mat_de(path)[:8192]
    Y = np.abs(fft(data))[:4096]
    freq = np.linspace(0, 12000, len(Y))
    plt.plot(freq, Y, label=label)
plt.title("频域幅值谱对比（FFT）")
plt.xlabel("频率 (Hz)")
plt.ylabel("幅值")
plt.xlim(0, 5000)
plt.legend()
save_plot("频域幅值谱对比.png")

# ========== 6. 时频域图（STFT） ==========
for label, path in files.items():
    data = read_mat_de(path)[:8192]
    f, t, Zxx = stft(data, fs=12000, nperseg=256)
    plt.figure(figsize=(6, 4))
    plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
    plt.title(f"时频谱图（STFT）-{label}")
    plt.ylabel("频率 (Hz)")
    plt.xlabel("时间 (s)")
    plt.ylim(0, 5000)
    save_plot(f"时频图_{label}.png")