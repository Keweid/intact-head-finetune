"""展开模仿项按动作维度加权的微调（约定见 protocol.md“六个臂”）。

与第 11 项研究的 finetune.py 完全相同，只替换展开模仿项：每个动作维度乘上环境变量 DIM_WEIGHTS 给出的权重。
权重全为 1 时与修订方案 N+R+T 的展开模仿项相同；权重为 0 的维度只受原生损失 N 和终点损失 T 约束。
用法: DIM_WEIGHTS=0,0,0,1,1 python dim_finetune.py --name ... （其余参数同 finetune.py）
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finetune as ft  # noqa: E402

WEIGHTS = [float(x) for x in os.environ['DIM_WEIGHTS'].split(',')]


def roll_terms(model, z, a, prev, horizon, k0, need_plan=False):
    z0, goal = z[:, k0], z[:, k0 + horizon]
    before = prev if k0 == 0 else a[:, k0 - 1]
    target = a[:, k0:k0 + horizon]
    mean, log_std, embeddings = ft.unroll(model, z0, goal, before, horizon, detach=ft.DETACH)
    per = 0.5 * ((target - mean).square() * torch.exp(-2 * log_std) + 2 * log_std)
    per = per.unflatten(-1, (ft.SKIP, -1))                                   # (片段, 段, 段内步, 维)
    if per.shape[-1] != len(WEIGHTS):
        raise SystemExit(f'DIM_WEIGHTS 有 {len(WEIGHTS)} 个数，动作是 {per.shape[-1]} 维')
    bc = (per * per.new_tensor(WEIGHTS)).mean()                              # 每个分量的权重 = 该维的权重；全为 1 时等于 finetune.py 的 nll
    mse = (mean - target).square().mean()
    plan = (embeddings[:, -1] - goal).square().mean()
    return bc, plan, mse


ft.roll_terms = roll_terms
print(f'展开模仿项的逐维权重 {WEIGHTS}', flush=True)
ft.main()
