#!/usr/bin/env python3
"""
MQTT 订阅-可视化一体 demo
支持 DE/FE 双通道、多次发布、实时滚动波形 + 频谱
"""
import struct, time, threading
import numpy as np
import paho.mqtt.client as mqtt
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib as mpl
mpl.rcParams['font.family'] = 'SimHei'        # 指定默认字体
mpl.rcParams['axes.unicode_minus'] = False    # 解决负号显示为方块

BROKER = '127.0.0.1'
PORT   = 1883
TOPIC  = 'sensor/status'

# ---------------- 参数 ----------------
WIN   = 1024          # 单包长度
ROLL  = 10 * WIN      # 滚动窗口长度
FS    = 48_000        # 采样率（仅用于频谱横轴）

# ---------------- 全局缓存 ----------------
de_buf, fe_buf = [], []   # 分别存 DE/FE 的 float32
lock = threading.Lock()   # 保护缓存

# ---------------- MQTT 回调 ----------------
def on_message(client, userdata, msg):
    buf = msg.payload
    if len(buf) < 5:
        return
    t, l, seq = struct.unpack('>BHH', buf[:5])
    if t not in (0x01, 0x02):          # 只认 DE/FE
        return
    window = np.frombuffer(buf[5:], dtype=np.float32)

    with lock:
        dst = de_buf if t == 0x01 else fe_buf
        dst.extend(window)

        # 保持缓存不超过滚动窗口
        if len(dst) > ROLL:
            del dst[:len(dst)-ROLL]

    print(f'Sub: seq={seq}  T={"DE" if t==0x01 else "FE"}  pts={len(window)}')

# ---------------- 可视化 ----------------
def init_fig():
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    fig.canvas.manager.set_window_title('MQTT 实时波形与频谱')
    axes = axes.ravel()
    lines = []
    for ax in axes:
        ax.grid(alpha=0.3)
    # 0=DE 波形  1=FE 波形  2=DE 频谱  3=FE 频谱
    lines.append(axes[0].plot([], [], lw=0.8, color='C0')[0])
    lines.append(axes[1].plot([], [], lw=0.8, color='C1')[0])
    lines.append(axes[2].plot([], [], lw=0.8, color='C0')[0])
    lines.append(axes[3].plot([], [], lw=0.8, color='C1')[0])
    axes[0].set_title('DE 时域波形'); axes[0].set_ylabel('Acceleration')
    axes[1].set_title('FE 时域波形'); axes[1].set_ylabel('Acceleration')
    axes[2].set_title('DE 频谱');     axes[2].set_ylabel('Magnitude')
    axes[3].set_title('FE 频谱');     axes[3].set_ylabel('Magnitude')
    for ax in [axes[2], axes[3]]:
        ax.set_xlim(0, FS//2)
    return fig, axes, lines

def update(_):
    with lock:
        de = np.array(de_buf[-ROLL:]) if de_buf else np.zeros(WIN)
        fe = np.array(fe_buf[-ROLL:]) if fe_buf else np.zeros(WIN)

    # 时域
    t_axis = np.arange(len(de)) / FS * 1000   # ms
    lines[0].set_data(t_axis, de)
    lines[1].set_data(np.arange(len(fe)) / FS * 1000, fe)
    for ax, idx in [(axes[0], 0), (axes[1], 1)]:
        ax.set_xlim(0, t_axis[-1] if len(t_axis) else 1)
        ax.relim(); ax.autoscale_view()

    # 频域
    for data, ax, line, name in [(de, axes[2], lines[2], 'DE'),
                                   (fe, axes[3], lines[3], 'FE')]:
        if len(data) < WIN:
            continue
        N = len(data)
        yf = np.fft.rfft(data * np.hanning(N), n=N) / N
        xf = np.fft.rfftfreq(N, 1/FS)
        line.set_data(xf, 20*np.log10(np.abs(yf)+1e-12))
        ax.relim(); ax.autoscale_view()

    return lines

# ---------------- 主流程 ----------------
client = mqtt.Client()
client.on_message = on_message
client.connect(BROKER, PORT, 60)
client.subscribe(TOPIC)
# 启动网络线程
threading.Thread(target=lambda: client.loop_forever(), daemon=True).start()

# 启动动态图
fig, axes, lines = init_fig()
ani = FuncAnimation(fig, update, interval=200, blit=False)
plt.tight_layout()
plt.show()