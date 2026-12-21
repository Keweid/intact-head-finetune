"""Cube 下降的诊断（约定见 protocol_confirm.md“Cube 下降的排查与补救”）。

在留出的示范上，从片段起点开环展开 5 段（与评测时的第一次规划相同），按动作维度比较模型动作与示范动作的误差，
并按“这 25 步里示范的夹爪指令有没有明显变化”分组。
“明显变化”事先定为：夹爪维在这 25 步里的最大值减最小值超过该维的 1 个标准差。

留出示范的取法（2026-12-20 改正）：只取“每一个被测动作头微调时都排除了”的示范，排除名单从各自的训练记录里读。
最初的版本用了一份固定的 23 个评测种子名单，而第一轮动作头 ft_cube_s0 只排除了其中 13 个，
8,192 个片段里约四成来自它微调用过的示范。外部评审指出后改正；改正前后的数字都记在 README.md。
用法: python cube_diag.py <检查点名...>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

BASE = 'intact_goal_cube_s0_p77_v1'


def holdout_of(name):
    """这个动作头微调时排除了哪些评测种子背后的示范；官方底座没有训练记录，不设限。"""
    record = ft.DATA / 'checkpoints' / name / 'train_log.json'
    if not record.exists():
        return None
    args = json.loads(record.read_text())['args']
    if not args.get('holdout_seeds'):
        raise SystemExit(f'{name} 的训练记录里没有留出种子，无法保证片段没有进过它的微调')
    return set(args['holdout_seeds'])


@torch.no_grad()
def main():
    names = sys.argv[1:] or [BASE, 'ft_cube_s0_u2000']
    hold = tuple(sorted(set.intersection(*[h for h in map(holdout_of, names) if h is not None])))
    clips = ft.Clips(BASE, None, hold, 'ogbench/cube_single_expert')
    print(f'被测动作头共同排除的评测种子: {list(hold)}')
    rng = np.random.default_rng(777)
    batches = [clips.sample(rng, 1024, clips.held_eps) for _ in range(8)]
    dims = clips.action.shape[1]
    target = torch.cat([a[:, :5].reshape(len(a), 25, dims) for _, a, _ in batches])        # (N, 25 步, 5 维)，标准化单位
    grip = target[..., -1]
    moved = (grip.max(1).values - grip.min(1).values) > 1.0
    print(f'留出示范 {len(clips.held_eps)} 条，片段 {len(target)} 个；夹爪有明显变化的占 {100 * moved.float().mean():.1f}%')
    print(f'夹爪维的均值 {clips.mean[0, -1]:.4f} 标准差 {clips.std[0, -1]:.4f}（原始单位）')
    rows = {}
    for name in names:
        model = ft.load_model(name).to('mps').eval()
        means, plans = [], []
        for z, a, prev in batches:
            z, prev = z.to('mps'), prev.to('mps')
            mean, _, emb = ft.unroll(model, z[:, 0], z[:, 5], prev, 5)
            means.append(mean.reshape(len(z), 25, dims).cpu())
            plans.append((emb[:, -1] - z[:, 5]).square().mean(-1).cpu())
        mean, plan = torch.cat(means), torch.cat(plans)
        err = (mean - target).square()                                                      # (N, 25, 5)
        rows[name] = (err, mean, plan)
        for label, mask in (('全部片段', torch.ones_like(moved)), ('夹爪有变化', moved), ('夹爪无变化', ~moved)):
            e = err[mask]
            pred_range = (mean[mask][..., -1].max(1).values - mean[mask][..., -1].min(1).values).mean()
            true_range = (target[mask][..., -1].max(1).values - target[mask][..., -1].min(1).values).mean()
            print(f'  {name[:22]:22s} {label}: 位置三维误差 {e[..., :3].mean():.4f}  第四维 {e[..., 3].mean():.4f}  夹爪维 {e[..., 4].mean():.4f}  '
                  f'夹爪摆幅 模型 {pred_range:.2f} / 示范 {true_range:.2f}  终点潜变量误差 {plan[mask].mean():.4f}')
    if len(names) >= 2:
        e0, e1 = rows[names[0]][0], rows[names[1]][0]
        total = (e1 - e0).sum()
        share_grip = (e1 - e0)[..., 4].sum() / total
        share_moved = (e1 - e0)[moved].sum() / total
        print(f'{names[1]} 相对 {names[0]} 增加的误差里：夹爪维占 {100 * share_grip:.0f}%（如果各维均摊是 {100 / dims:.0f}%），'
              f'夹爪有变化的片段占 {100 * share_moved:.0f}%（这些片段占全部的 {100 * moved.float().mean():.0f}%）')


if __name__ == '__main__':
    main()
