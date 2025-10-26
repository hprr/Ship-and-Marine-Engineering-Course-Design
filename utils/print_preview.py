# print_preview.py
import scipy.io
import pathlib
import numpy as np

DIR = pathlib.Path('../data/48kHz_Normal_data')
for f in DIR.glob('*.mat'):
    print(f'\n===== {f.name} =====')
    mat = scipy.io.loadmat(f, squeeze_me=True)
    for k, v in mat.items():
        if k.endswith('_time'):
            arr = np.asarray(v)          # 兼容 tuple / ndarray
            print(f'{k:15s} | shape={str(arr.shape):10} | dtype={arr.dtype} | first 10 values:')
            print(arr[:10])
        elif k.endswith('RPM'):
            print(f'{k:15s} | rpm={v}')