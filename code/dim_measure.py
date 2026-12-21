"""规则的测量部分（约定见 protocol.md“规则本身”）。只读训练片段，不碰评测题目。

对 Cube 的原始模型，在 2,048 个训练片段上、沿模型自己的 25 步计划量两样东西：
  s_d  想象的终点潜变量对第 d 个动作维度的敏感度（随机方向探针估计的雅可比列范数，对段、步取平均）
  v_d  原始动作头在部署式展开中给第 d 维的预测方差（对段、步、片段取平均）
由 s_d 得到“看不清”的维度（相对敏感度 < TAU），由 v_d 得到数据判据的逐维权重。结果写成 JSON，供微调流程读取。
用法: python dim_measure.py <输出 JSON>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

DEV = 'mps'
BASE, DATASET = 'intact_goal_cube_s0_p77_v1', 'ogbench/cube_single_expert'
HOLD = (0, 1, 42) + tuple(range(100, 110)) + tuple(range(200, 210)) + tuple(range(300, 310)) + tuple(range(400, 410))
TAU = 0.25
BATCHES, BATCH, PROBES = 2, 1024, 8


def imagine(model, z0, prev, blocks):
    embeddings, actions = z0[:, None], prev[:, None]
    history = model.predictor.pos_embedding.size(1)
    for k in range(blocks.size(1)):
        embeddings, actions = model.rollout_one_step(embeddings, blocks[:, k], actions, history)
    return embeddings[:, -1]


def main():
    out = Path(sys.argv[1])
    clips = ft.Clips(BASE, None, HOLD, DATASET)
    dims = clips.action.shape[1]
    model = ft.load_model(BASE).to(DEV).eval().requires_grad_(False)
    rng = np.random.default_rng(777)
    torch.manual_seed(777)
    jac, var = [], []
    for _ in range(BATCHES):
        z, a, prev = (t.to(DEV) for t in clips.sample(rng, BATCH, clips.train_eps))
        z0, goal = z[:, 0], z[:, 5]
        with torch.no_grad():
            plan, log_std, _ = ft.unroll(model, z0, goal, prev, 5)
        var.append(torch.exp(2 * log_std).unflatten(-1, (-1, dims)).mean(0).cpu())              # (段, 步, 维)
        sq = 0
        for _ in range(PROBES):
            blocks = plan.clone().requires_grad_(True)
            z_end = imagine(model, z0, prev, blocks)
            v = torch.randn_like(z_end)
            (z_end * v).sum().backward()                                                           # E_v[(v·J)^2] = 这一列的范数平方
            sq = sq + blocks.grad.unflatten(-1, (-1, dims)).square().mean(0).cpu()
        jac.append((sq / PROBES).sqrt())
    s = torch.stack(jac).mean(0).numpy().mean((0, 1))
    v = torch.stack(var).mean(0).numpy().mean((0, 1))
    r = s / s.max()
    blind = [d for d in range(dims) if r[d] < TAU]
    seen = [d for d in range(dims) if d not in blind]
    data_w = (v.min() / v)
    data_set = sorted(int(d) for d in np.argsort(v)[:len(blind)])
    mask = lambda chosen: [1.0 if d in chosen else 0.0 for d in range(dims)]
    result = {
        'base': BASE, 'dataset': DATASET, 'holdout_seeds': list(HOLD), 'train_demos': int(len(clips.train_eps)),
        'clips': BATCHES * BATCH, 'probes': PROBES, 'tau': TAU,
        'sensitivity': s.tolist(), 'relative_sensitivity': r.tolist(), 'blind_dims': blind, 'seen_dims': seen,
        'head_variance': v.tolist(), 'data_set_same_size': data_set, 'data_set_equals_blind': data_set == blind,
        'weights': {'rule': mask(blind), 'hand': mask([dims - 1]), 'mirror': mask(seen), 'dataw': [round(float(x), 6) for x in data_w]},
    }
    out.write_text(json.dumps(result, indent=1))
    fmt = lambda x: '  '.join(f'{t:.3g}' for t in x)
    print(f'训练示范 {len(clips.train_eps)} 条，片段 {BATCHES * BATCH} 个，动作 {dims} 维')
    print('敏感度 s_d:        ' + fmt(s))
    print('相对敏感度 r_d:    ' + fmt(r))
    print(f'看不清的维度（r < {TAU}）: {blind}；其余: {seen}')
    print('动作头预测方差 v_d: ' + fmt(v))
    print('数据判据的权重 w_d: ' + fmt(data_w))
    print(f'数据判据取同样多的维度: {data_set}；与模型判据相同: {data_set == blind}')


if __name__ == '__main__':
    if not sys.argv[1:]:
        raise SystemExit(__doc__)
    main()
