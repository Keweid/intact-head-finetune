"""用官方发布的冻结编码器，把官方数据集每一帧编码成 192 维潜变量并缓存。

预处理与官方 eval.py 的 img_transform 一致：除以 255、按 ImageNet 均值方差标准化、224 像素。
可中断续跑：按块写入内存映射文件，进度记在 .done 文件里。

用法: python cache_latents.py <检查点目录名> [数据集名，默认 pusht_expert_train] [块大小]
"""
import os
import json
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  注册压缩滤镜
import numpy as np
import torch

REPO = Path(os.environ['INTACT_REPO'])
DATA = Path(os.environ['STUDY_DATA'])
sys.path.insert(0, str(REPO))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(name, device):
    from hydra.utils import instantiate
    folder = DATA / 'checkpoints' / name
    model = instantiate(json.loads((folder / 'config.json').read_text()))
    model.load_state_dict(torch.load(folder / 'weights_epoch_1.pt', map_location='cpu', weights_only=True), strict=True)
    return model.eval().requires_grad_(False).to(device)


def main():
    name = sys.argv[1]
    dataset = sys.argv[2] if len(sys.argv) > 2 else 'pusht_expert_train'
    block = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    device = 'mps'
    model = load_model(name, device)
    mean, std = MEAN.to(device), STD.to(device)
    out_dir = DATA / 'latents' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA / 'datasets' / f'{dataset}.h5', 'r') as f:
        pixels = f['pixels']
        rows = pixels.shape[0]
        path = out_dir / 'z.npy'
        done_path = out_dir / 'z.done'
        done = int(done_path.read_text()) if done_path.exists() and path.exists() else 0
        z = np.lib.format.open_memmap(path, mode='r+' if done else 'w+', dtype=np.float32, shape=(rows, 192))
        start_time = time.time()
        first = done
        for begin in range(done, rows, block):
            end = min(begin + block, rows)
            rgb = torch.from_numpy(pixels[begin:end])
            parts = []
            with torch.inference_mode():
                for chunk in rgb.split(500):
                    x = chunk.to(device).permute(0, 3, 1, 2).float().div_(255)
                    x = (x - mean) / std
                    parts.append(model.encode({'pixels': x[:, None]})['emb'][:, 0].float().cpu())
            z[begin:end] = torch.cat(parts).numpy()
            if (begin // block) % 25 == 0 or end == rows:
                z.flush()
                done_path.write_text(str(end))
                rate = (end - first) / (time.time() - start_time)
                print(f'{end}/{rows}  {rate:.0f} 帧/秒  剩余约 {(rows - end) / rate / 60:.1f} 分钟', flush=True)
        z.flush()
        done_path.write_text(str(rows))
    print('完成', path)


if __name__ == '__main__':
    main()
