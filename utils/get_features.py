import scipy.io
import h5py
import os

file = '../data/48kHz_Normal_data/N_2_(1750rpm).mat'

# ① 先按老格式试读
try:
    mat = scipy.io.loadmat(file, squeeze_me=True, struct_as_record=False)
    print('✅  老版本 .mat (<=v7.2) 读取成功')
except NotImplementedError:
    # ② 失败就按 HDF5 读
    mat = h5py.File(file, 'r')
    print('✅  新版本 .mat (v7.3+) 读取成功，本质是 HDF5')

print('\n—— 顶级变量列表 ——')
for name, obj in mat.items():
    # 跳过 MATLAB 自带的私有变量
    if name.startswith('__') and name.endswith('__'):
        continue

    if isinstance(obj, h5py.Group):
        print(f'Group: {name}')
    elif isinstance(obj, h5py.Dataset):
        print(f'Dataset: {name}  shape={obj.shape}  dtype={obj.dtype}')
    elif hasattr(obj, 'shape') and hasattr(obj, 'dtype'):   # numpy.ndarray
        print(f'array: {name}  shape={obj.shape}  dtype={obj.dtype}')
    else:                                                   # 其他（如 bytes/str）
        print(f'other: {name}  type={type(obj)}  值={obj!r}')