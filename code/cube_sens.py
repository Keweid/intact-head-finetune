"""想象里的终点损失对夹爪通道有多敏感（约定见 protocol_confirm.md“Cube：全新确认集与夹爪互换”第四部分；只作描述）。

留出示范上的片段，抽样方式同 cube_diag.py。两项测量：
  梯度    对模型自己的 25 步计划，求终点损失对每一步每一维动作的梯度，按通道比较幅度
  反事实  原始模型的计划、微调模型的计划，以及两者按通道拼成的两种计划，分别交给冻结的预测器按官方方式展开，比较终点损失
“闭合片段”事先定义为：示范的夹爪指令最后 5 步的均值减最初 5 步的均值超过 1 个标准差。
用法: python cube_sens.py [微调检查点名，默认 cubeconf_main_u2000]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

BASE = 'intact_goal_cube_s0_p77_v1'
HOLD = (0, 1, 42) + tuple(range(100, 110)) + tuple(range(200, 210)) + tuple(range(300, 310))
DEV = 'mps'


def imagine(model, z0, prev, blocks):
    """把给定的 5 段动作交给冻结的预测器，按官方 Direct 的方式展开，返回想象出的终点潜变量。"""
    embeddings, actions = z0[:, None], prev[:, None]
    history = model.predictor.pos_embedding.size(1)
    for k in range(blocks.size(1)):
        embeddings, actions = model.rollout_one_step(embeddings, blocks[:, k], actions, history)
    return embeddings[:, -1]


def term(model, z0, goal, prev, blocks):
    return (imagine(model, z0, prev, blocks) - goal).square().mean(-1)          # 每个片段一个值


def mix(body, grip, dims):
    out = body.clone().unflatten(-1, (-1, dims))
    out[..., -1] = grip.unflatten(-1, (-1, dims))[..., -1]
    return out.flatten(-2)


def main():
    tuned_name = sys.argv[1] if len(sys.argv) > 1 else 'cubeconf_main_u2000'
    clips = ft.Clips(BASE, None, HOLD, 'ogbench/cube_single_expert')
    rng = np.random.default_rng(777)
    batches = [clips.sample(rng, 1024, clips.held_eps) for _ in range(8)]
    dims = clips.action.shape[1]
    base = ft.load_model(BASE).to(DEV).eval().requires_grad_(False)
    tuned = ft.load_model(tuned_name).to(DEV).eval().requires_grad_(False)

    closing, grads, losses = [], [], {k: [] for k in ('demo', 'base', 'tuned', 'tuned_body_base_grip', 'base_body_tuned_grip')}
    for z, a, prev in batches:
        z, a, prev = z.to(DEV), a.to(DEV), prev.to(DEV)
        z0, goal, demo = z[:, 0], z[:, 5], a[:, :5]
        grip = demo.unflatten(-1, (-1, dims))[..., -1].reshape(len(z), -1)          # (N, 25)，标准化单位
        closing.append((grip[:, -5:].mean(1) - grip[:, :5].mean(1) > 1.0).cpu())
        with torch.no_grad():
            plan_base = ft.unroll(base, z0, goal, prev, 5)[0]
            plan_tuned = ft.unroll(tuned, z0, goal, prev, 5)[0]
            for key, blocks in (('demo', demo), ('base', plan_base), ('tuned', plan_tuned),
                                ('tuned_body_base_grip', mix(plan_tuned, plan_base, dims)),
                                ('base_body_tuned_grip', mix(plan_base, plan_tuned, dims))):
                losses[key].append(term(base, z0, goal, prev, blocks).cpu())
        blocks = plan_base.clone().requires_grad_(True)
        term(base, z0, goal, prev, blocks).sum().backward()
        grads.append(blocks.grad.unflatten(-1, (-1, dims)).abs().mean((1, 2)).cpu())  # (N, 通道)
    closing = torch.cat(closing)
    grads = torch.cat(grads)
    losses = {k: torch.cat(v) for k, v in losses.items()}
    print(f'留出示范 {len(clips.held_eps)} 条，片段 {len(closing)} 个；闭合片段 {int(closing.sum())} 个（{100 * closing.float().mean():.1f}%）；微调模型 {tuned_name}')
    for label, mask in (('闭合片段', closing), ('其他片段', ~closing), ('全部片段', torch.ones_like(closing))):
        g = grads[mask].mean(0)
        print(f'== {label}（{int(mask.sum())} 个）')
        print('  终点损失对动作的平均梯度幅度（×1e3，标准化单位）: ' + '  '.join(f'第{i + 1}维 {1e3 * v:.3f}' for i, v in enumerate(g.tolist()))
              + f'   夹爪 / 其余 4 维的平均 = {g[-1] / g[:-1].mean():.2f}')
        m = {k: v[mask].mean().item() for k, v in losses.items()}
        print('  想象的终点损失: ' + '  '.join(f'{k} {v:.4f}' for k, v in m.items()))
        drop = m['base'] - m['tuned']
        if abs(drop) > 1e-9:
            print(f'  微调使终点损失下降 {drop:.4f}；只换夹爪通道下降 {m["base"] - m["base_body_tuned_grip"]:.4f}（占 {100 * (m["base"] - m["base_body_tuned_grip"]) / drop:.0f}%），'
                  f'只换其余 4 维下降 {m["base"] - m["tuned_body_base_grip"]:.4f}（占 {100 * (m["base"] - m["tuned_body_base_grip"]) / drop:.0f}%）')


if __name__ == '__main__':
    main()
