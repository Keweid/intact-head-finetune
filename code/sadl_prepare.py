"""把下载的 SADL 版 INTACT 检查点整理成评测库要求的格式，并核对移植是否正确。

SADL（https://github.com/zju3dv/SADL ，权重在 Hugging Face 的 DavidSunok/SADL）放出的 INTACT 用的是另一个模型类
shared_model.SharedJEPA：预测器和动作头共用一个两层的核心，动作头自己的参数只有 intent_actor.net（约 79 万）。

整理：
  - 下载的权重文件只按“纯张量”的安全方式读入，再由本脚本另存一份（评测库载入的是这一份）；
  - 检查点自带的 config.yaml 转成评测库要读的 config.json（与 SADL 的 evaluate.py 做法相同）。
核对：
  1. 权重逐项载入模型（不允许缺项或多项），并统计各部分参数量；
  2. 微调时用的展开过程（finetune.unroll）与 SADL 部署时的不搜索规划（JEPA.get_action）在真实画面上算出的
     5 段动作逐元素相同（容差 1e-4）。只有这一条成立，“按部署方式展开来微调”才名副其实。

用法: python sadl_prepare.py 3072 3073 3074
"""
import hashlib
import json
import os
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ['STUDY_DATA'])
CODE = DATA / 'downloads' / 'sadl-code'
WEIGHTS = DATA / 'downloads' / 'sadl' / 'checkpoints' / 'intact' / 'single_task'
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import finetune as ft  # noqa: E402

# finetune.py 会把官方 INTACT 仓库放到搜索路径最前面；这里换成 SADL 的模型代码目录。
sys.path.remove(str(ft.REPO))
sys.path.insert(0, str(CODE / 'src' / 'model'))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(seed):
    source = WEIGHTS / f'seed{seed}' / 'pusht'
    target = DATA / 'checkpoints' / f'sadl_pusht_s{seed}'
    target.mkdir(parents=True, exist_ok=True)
    state = torch.load(source / 'weights_epoch_1.pt', map_location='cpu', weights_only=True)
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise SystemExit('权重文件里有张量以外的内容')
    torch.save(OrderedDict(state), target / 'weights_epoch_1.pt')
    (target / 'config.json').write_text(json.dumps(yaml.safe_load((source / 'config.yaml').read_text()), indent=2))
    commit = subprocess.run(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    (target / 'source.json').write_text(json.dumps({
        'weights_from': f'huggingface.co/DavidSunok/SADL checkpoints/intact/single_task/seed{seed}/pusht/weights_epoch_1.pt',
        'weights_sha256': sha256(source / 'weights_epoch_1.pt'),
        'training_config': json.loads((source / 'training_config.json').read_text()),
        'action_stats': json.loads((source / 'action_stats.json').read_text()),
        'code_from': 'github.com/zju3dv/SADL', 'code_commit': commit}, indent=2))
    return target.name


def check(name, clips, rows):
    model = ft.load_model(name).eval().requires_grad_(False)
    if type(model).__module__ != 'shared_model' or 'sadl-code' not in sys.modules['jepa'].__file__:
        raise SystemExit('载入的不是 SADL 的模型代码')
    groups = OrderedDict()
    for key, value in model.state_dict().items():
        groups[key.split('.')[0]] = groups.get(key.split('.')[0], 0) + value.numel()
    head = sum(p.numel() for p in model.intent_actor.parameters())
    print(f'  {name}: 逐项载入成功；各部分参数量 ' + '，'.join(f'{k} {v:,}' for k, v in groups.items()) + f'；可训练的动作头 {head:,}')

    with h5py.File(DATA / 'datasets' / 'pusht_expert_train.h5', 'r') as f:
        frame = lambda r: torch.from_numpy(np.stack([f['pixels'][int(i)] for i in r])).permute(0, 3, 1, 2).float().div(255)
        start, goal = frame(rows), frame(rows + 25)
    start, goal = (start - MEAN) / STD, (goal - MEAN) / STD
    step = torch.from_numpy(clips.step[rows])
    back = torch.arange(-ft.SKIP, 0)
    real = (step[:, None] + back[None]) >= 0
    previous = clips.action[(torch.from_numpy(rows)[:, None] + back[None]).clamp(min=0)]
    previous = torch.where(real[..., None], previous, clips.zero.expand_as(previous)).reshape(len(rows), -1)
    with torch.inference_mode():
        deployed = model.get_action({'pixels': start[:, None], 'goal': goal[:, None], 'action': previous[:, None]}, horizon=5)
        z0 = model.encode({'pixels': start[:, None]})['emb'][:, 0]
        zg = model.encode({'pixels': goal[:, None]})['emb'][:, 0]
        trained, _, imagined = ft.unroll(model, z0, zg, previous, 5)
    gap = (deployed - trained).abs().max().item()
    print(f'    部署时的规划与微调时的展开: {len(rows)} 个起点 × 5 段 × 10 维，最大差 {gap:.2e}；'
          f'动作幅度（标准化后）均方根 {deployed.square().mean().sqrt().item():.3f}；'
          f'其中起点前不足 5 步、需要补零的有 {int((~real).any(1).sum())} 个')
    if not gap < 1e-4:
        raise SystemExit('微调用的展开与部署时的规划不一致')


class Actions:
    """只读动作和步号（不需要潜变量缓存），标准化方式与 finetune.Clips 相同。"""

    def __init__(self):
        with h5py.File(DATA / 'datasets' / 'pusht_expert_train.h5', 'r') as f:
            raw = f['action'][:]
            self.step = f['step_idx'][:].astype(np.int64)
            self.episode = f['episode_idx' if 'episode_idx' in f else 'ep_idx'][:].astype(np.int64)
            self.lengths = f['ep_len'][:].astype(np.int64)
        finite = raw[~np.isnan(raw).any(axis=1)].astype(np.float64)
        mean, std = finite.mean(axis=0, keepdims=True), finite.std(axis=0, ddof=1, keepdims=True)
        self.action = torch.from_numpy(((np.nan_to_num(raw, nan=0.0) - mean) / std).astype(np.float32))
        self.zero = torch.from_numpy((-mean / std).astype(np.float32))[0]
        self.mean, self.std = mean[0], std[0]


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [3072, 3073, 3074]
    clips = Actions()
    rng = np.random.default_rng(0)
    usable = np.nonzero(clips.step + 25 < clips.lengths[clips.episode])[0]
    # 一半随机起点，一半特意取示范最开头几步（上一段动作需要补零的情形）
    early = usable[clips.step[usable] < ft.SKIP]
    rows = np.sort(np.concatenate([rng.choice(usable, 24, replace=False), rng.choice(early, 8, replace=False)]))
    print(f'动作的均值 {clips.mean.round(6).tolist()}、标准差 {clips.std.round(6).tolist()}（按全数据集、双精度）')
    for seed in seeds:
        name = prepare(seed)
        stats = json.loads((DATA / 'checkpoints' / name / 'source.json').read_text())['action_stats']
        print(f'  {name}: 发布方记录的动作均值 {np.round(stats["mean"], 6).tolist()}、标准差 {np.round(stats["std"], 6).tolist()}')
        check(name, clips, rows)


if __name__ == '__main__':
    main()
