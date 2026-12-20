"""量出本机 3D 渲染相对数据集画面的逐像素固定偏差（仅 Reacher 这类相机与背景固定的任务适用）。

做法：随机取若干数据集行，把仿真器设到该行记录的物理状态，本机渲染一帧，
与数据集里存的同一帧相减，逐像素取中位数（机械臂只占很少像素，中位数会避开它）。
再在另一批没用过的行上检验：补回偏差后，编码器输出与数据集画面的距离应远小于相隔 5 步的距离。

用法: MUJOCO_GL=glfw python calibrate_render.py <检查点目录名> <数据集名> <输出 .npy>
"""
import os
import sys
from pathlib import Path

import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import stable_worldmodel as swm  # noqa: F401
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, os.environ['INTACT_REPO'])
from cache_latents import DATA, MEAN, STD, load_model  # noqa: E402


def main():
    name, dataset, out = sys.argv[1], sys.argv[2], sys.argv[3]
    model = load_model(name, 'cpu')

    def encode(images):
        x = torch.from_numpy(np.stack(images).astype(np.float32)).permute(0, 3, 1, 2) / 255
        x = (x - MEAN.view(1, 3, 1, 1)) / STD.view(1, 3, 1, 1)
        with torch.no_grad():
            return model.encode({'pixels': x[:, None]})['emb'][:, 0]

    norm = lambda a: round(a.norm(dim=1).mean().item(), 2)
    f = h5py.File(DATA / 'datasets' / f'{dataset}.h5', 'r')
    env = gym.make('swm/ReacherDMControl-v0', render_mode='rgb_array', task='qpos_match')
    env.reset(seed=0)
    u = env.unwrapped
    rng = np.random.default_rng(1)
    total, length = f['pixels'].shape[0], int(f['ep_len'][0])

    def pick(count):
        rows = np.sort(rng.choice(total - length, count, replace=False))
        return rows[(rows % length) < length - 30]

    def pair(rows):
        live, data = [], []
        for r in rows:
            u.set_state(qpos=f['qpos'][r], qvel=f['qvel'][r])
            u.set_target_qpos(target_qpos=f['qpos'][r + 25])
            live.append(np.asarray(env.render()).copy())
            data.append(f['pixels'][r])
        return np.stack(live).astype(np.float32), np.stack(data).astype(np.float32)

    live, data = pair(pick(300))
    offset = np.median(data - live, axis=0).astype(np.float32)
    np.save(out, offset)
    live, data = pair(pick(200))
    fixed = np.clip(np.rint(live + offset), 0, 255)
    z = encode(data)
    step5 = encode(np.stack([f['pixels'][r] for r in pick(200)][:8]))
    print(f'偏差图范围 {offset.min():.0f} 到 {offset.max():.0f}，平均绝对值 {np.abs(offset).mean():.2f}')
    print(f'校准前: 像素差 {np.abs(live - data).mean():.2f}  潜变量范数 {norm(encode(live))}  与数据集画面的距离 {norm(encode(live) - z)}')
    print(f'校准后: 像素差 {np.abs(fixed - data).mean():.2f}  潜变量范数 {norm(encode(fixed))}  与数据集画面的距离 {norm(encode(fixed) - z)}  数据集画面范数 {norm(z)}')


if __name__ == '__main__':
    main()
