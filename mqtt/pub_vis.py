#!/usr/bin/env python3
import struct, time, numpy as np
import paho.mqtt.client as mqtt
from tkinter import Tk, Label, Button, ttk, Spinbox
from scipy.io import loadmat

BROKER   = '127.0.0.1'
PORT     = 1883
TOPIC    = 'sensor/status'
MAT_FILE = '../data/48kHz_Normal_data/N_0.mat'  # 固定文件
WIN      = 1024                           # 每包点数
INTERVAL = 0                           # 秒（0=最快速）

class PubConfig:
    def __init__(self):
        self.client = mqtt.Client()
        self.client.connect(BROKER, PORT, 60)
        self.root = Tk()
        self.root.title('海工轴承 MQTT 发布配置')
        self.build_ui()

    # ---------------- UI：全配置项 ----------------
    def build_ui(self):
        # 1. 采样位置（DE/FE/BA，但 BA 不可选）
        Label(self.root, text='采样位置').grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.loc = ttk.Combobox(self.root, values=['DE', 'FE', 'BA'], width=10)
        self.loc.set('DE')
        self.loc.grid(row=0, column=1)
        self.loc.bind('<<ComboboxSelected>>', self.on_loc_change)

        # 2. 采样频率（可选，但无实质作用）
        Label(self.root, text='采样频率').grid(row=1, column=0, sticky='w', padx=5, pady=5)
        self.fs = ttk.Combobox(self.root, values=['12 kHz', '35 kHz', '48 kHz'], width=10)
        self.fs.set('48 kHz')
        self.fs.grid(row=1, column=1)

        # 3. 采样时长（分钟，可选，但无实质作用）
        Label(self.root, text='采样时长(分钟)').grid(row=2, column=0, sticky='w', padx=5, pady=5)
        self.duration = Spinbox(self.root, from_=1, to=60, width=10)
        self.duration.delete(0, 'end')
        self.duration.insert(0, '1')  # ← 用 insert 代替 set
        self.duration.grid(row=2, column=1)

        # 4. 开始发布
        Button(self.root, text='开始发布', command=self.publish_once).grid(row=3, column=0, columnspan=2, pady=10)
    # ---------------- BA 不可选中 ----------------
    def on_loc_change(self, event):
        if self.loc.get() == 'BA':
            self.loc.set('DE')  # 强制回 DE
            print('【提示】BA 通道在本数据集中不存在，已自动切换为 DE')
    def publish_once(self):
        loc = self.loc.get()
        data = self.load_channel(loc)
        total = len(data)
        for seq, idx in enumerate(range(0, total, WIN)):
            window = data[idx:idx + WIN]
            if len(window) < WIN:
                window = np.concatenate([window, np.zeros(WIN - len(window))])
            tlv = self.build_tlv(window, seq)
            self.client.publish(TOPIC, tlv)
            print(f'Pub: loc={loc}  seq={seq}  len={len(tlv)}  first_val={window[0]:.3f}')
            time.sleep(INTERVAL)

        # self.client.disconnect()
        print('>>> 发布完成 <<<')

    def load_channel(self, loc):
        mat = loadmat(MAT_FILE, squeeze_me=True)
        print(f'current array : X097_{loc}_time')
        return mat[f'X097_{loc}_time']   # DE or FE

    def build_tlv(self, window, seq):
        buf = window.astype(np.float32).tobytes()
        return struct.pack('>BHH', 0x01 if self.loc.get() == 'DE' else 0x02, len(buf), seq) + buf

if __name__ == '__main__':
    PubConfig().root.mainloop()