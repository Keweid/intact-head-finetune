"""微调后的计划在想象里是否比专家示范还接近目标（只作描述，2026-12-17；为下一步的方法设计做的测量）。

留出示范上的片段，抽样方式同 cube_sens.py。把三种 5 段动作交给冻结的预测器按官方 Direct 的方式展开，
比较想象出的终点潜变量与目标潜变量的均方误差：示范动作、原始动作头的计划、微调动作头的计划。

留出示范的取法（2026-12-18 改正）：只取“每一个被测动作头微调时都排除了”的示范，排除名单从各自的训练记录里读。
最初的版本用了一份固定的 23 个评测种子名单，而 TwoRoom 的微调只排除了其中 13 个，结果 8,192 个片段里有
四成来自微调用过的示范。外部审稿指出后改正；改正前后的数字都记在 README.md。
用法: python term_vs_demo.py <数据集名> <原始检查点> <微调检查点> [更多微调检查点...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

DEV = 'mps'


def holdout_of(name):
    """这个动作头微调时排除了哪些评测种子背后的示范。训练记录里没写的（最早的几次开发运行）不接受。"""
    args = json.loads((ft.DATA / 'checkpoints' / name / 'train_log.json').read_text())['args']
    if not args.get('holdout_seeds'):
        raise SystemExit(f'{name} 的训练记录里没有留出种子，无法保证片段没有进过它的微调')
    return set(args['holdout_seeds'])


def imagine(model, z0, prev, blocks):
    embeddings, actions = z0[:, None], prev[:, None]
    history = model.predictor.pos_embedding.size(1)
    for k in range(blocks.size(1)):
        embeddings, actions = model.rollout_one_step(embeddings, blocks[:, k], actions, history)
    return embeddings[:, -1]


def term(model, z0, goal, prev, blocks):
    return (imagine(model, z0, prev, blocks) - goal).square().mean(-1)


def main():
    dataset, base_name, tuned_names = sys.argv[1], sys.argv[2], sys.argv[3:]
    hold = tuple(sorted(set.intersection(*[holdout_of(n) for n in tuned_names])))
    clips = ft.Clips(base_name, None, hold, dataset)
    rng = np.random.default_rng(777)
    batches = [clips.sample(rng, 1024, clips.held_eps) for _ in range(8)]
    base = ft.load_model(base_name).to(DEV).eval().requires_grad_(False)
    tuned = {n: ft.load_model(n).to(DEV).eval().requires_grad_(False) for n in tuned_names}
    out = {k: [] for k in ['demo', 'base', *tuned_names]}
    act = {k: [] for k in ['base', *tuned_names]}
    with torch.no_grad():
        for z, a, prev in batches:
            z, a, prev = z.to(DEV), a.to(DEV), prev.to(DEV)
            z0, goal, demo = z[:, 0], z[:, 5], a[:, :5]
            out['demo'].append(term(base, z0, goal, prev, demo).cpu())
            for key, model in [('base', base), *tuned.items()]:
                plan = ft.unroll(model, z0, goal, prev, 5)[0]
                out[key].append(term(base, z0, goal, prev, plan).cpu())
                act[key].append((plan - demo).square().mean((1, 2)).cpu())
    out = {k: torch.cat(v) for k, v in out.items()}
    act = {k: torch.cat(v) for k, v in act.items()}
    n = len(out['demo'])
    print(f'{dataset}  留出示范 {len(clips.held_eps)} 条，片段 {n} 个，原始检查点 {base_name}')
    print(f'  留出种子（各被测动作头微调时排除名单的交集，共 {len(hold)} 个）: {list(hold)}')
    print(f'  示范动作: 想象的终点误差 均值 {out["demo"].mean():.4f}  中位数 {out["demo"].median():.4f}')
    for key in ['base', *tuned_names]:
        v = out[key]
        print(f'  {key}: 均值 {v.mean():.4f}  中位数 {v.median():.4f}  比示范更低的片段占 {100 * (v < out["demo"]).float().mean():.1f}%'
              f'  与示范之比（均值） {v.mean() / out["demo"].mean():.2f}  动作误差 {act[key].mean():.4f}')


if __name__ == '__main__':
    main()
