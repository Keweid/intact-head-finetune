"""Cube：规划后半段要开始闭合夹爪时，各动作头的夹爪指令闭合到什么程度（论文表 11；探索性分析）。

取留出示范上“起点在闭合开始之前 12 到 15 步”的片段（示范第 7 到 10 步和第 96 到 100 步起），从起点开环展开 5 段，
看这次规划最后 5 步（第 21 到 25 步）的夹爪指令均值；低于 0.2 记为闭合不到位。另取一组别的起点作对照。

留出示范的取法（2026-12-20 改正）：只取“每一个被比较的动作头微调时都排除了”的示范，排除名单从各自的训练记录里读。
这张表最初是用一段没有存成文件的代码算的，取的是固定 23 个评测种子背后的示范；而第一轮动作头 ft_cube_s0 只排除了其中 13 个，
所以当时的 18,549 个片段里约四成来自它微调用过的示范。外部评审指出后改正；约定见 protocol_confirm.md。
用法: python cube_gripper.py [检查点名...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

BASE = 'intact_goal_cube_s0_p77_v1'
HEADS = ('ft_cube_s0_u2000', 'cubefix_ref_u2000', 'cubefix_w025_u2000', 'cubefix_roll_u2000')
NEAR = (7, 8, 9, 10, 96, 97, 98, 99, 100)                                   # 闭合开始之前 12 到 15 步
OTHER = tuple(range(40, 61, 5)) + tuple(range(130, 151, 5))                 # 对照：别的起点
DEV = 'mps'


def holdout_of(name):
    args = json.loads((ft.DATA / 'checkpoints' / name / 'train_log.json').read_text())['args']
    if not args.get('holdout_seeds'):
        raise SystemExit(f'{name} 的训练记录里没有留出种子，无法保证片段没有进过它的微调')
    return set(args['holdout_seeds'])


@torch.no_grad()
def main():
    heads = tuple(sys.argv[1:]) or HEADS
    hold = tuple(sorted(set.intersection(*[holdout_of(n) for n in heads])))
    clips = ft.Clips(BASE, None, hold, 'ogbench/cube_single_expert')
    std, mean = float(clips.std[0, -1]), float(clips.mean[0, -1])
    episodes = clips.held_eps
    print(f'被比较的动作头共同排除的评测种子: {list(hold)}；这些种子抽到的留出示范 {len(episodes)} 条')
    print('夹爪指令为原始单位；“末 5 步”指这次规划的第 21 到 25 步；闭合不到位 = 末 5 步均值低于 0.2')
    models = {name: ft.load_model(name).to(DEV).eval() for name in (BASE,) + heads}
    for label, starts in (('起点在闭合开始之前 12 到 15 步（示范第 7–10、96–100 步）', NEAR), ('对照：其他起点（第 40–60、130–150 步，每 5 步取一个）', OTHER)):
        e, s = np.repeat(episodes, len(starts)), np.tile(np.array(starts), len(episodes))
        z, a, prev = clips.take(e, s)
        demo = a[:, :5].reshape(len(a), 25, -1)[..., -1] * std + mean
        low_demo = int((demo[:, 20:].mean(1) < 0.2).sum())
        print(f'{label}: {len(a)} 个片段；示范末 5 步夹爪均值 {demo[:, 20:].mean():.3f}，示范自己低于 0.2 的 {low_demo} 个（{100 * low_demo / len(a):.1f}%）')
        for name, model in models.items():
            outs = []
            for i in range(0, len(z), 4096):
                m, _, _ = ft.unroll(model, z[i:i + 4096, 0].to(DEV), z[i:i + 4096, 5].to(DEV), prev[i:i + 4096].to(DEV), 5)
                outs.append(m.reshape(-1, 25, m.shape[-1] // 5)[..., -1].cpu())
            g = torch.cat(outs) * std + mean
            low = int((g[:, 20:].mean(1) < 0.2).sum())
            print(f'   {name:28s} 末 5 步夹爪均值 {g[:, 20:].mean():.3f}   闭合不到位 {low} / {len(g)}（{100 * low / len(g):.1f}%）')


if __name__ == '__main__':
    main()
