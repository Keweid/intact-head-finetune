"""PushT：把官方判定拆成“T 块到位”和“推杆到位”两部分，看提升来自哪一部分（探索性，事后加的分析）。

官方判定（CLEAR 宽松档沿用）要求推杆和 T 块的位置合在一起的误差小于 20 像素，且 T 块角度误差小于 20 度。
“只看 T 块”（位置小于 20 像素、角度小于 20 度）和“只看推杆”（位置小于 20 像素）都比它宽，
官方判定成立时这两个一定已经成立，所以能在同一批轨迹上准确重算（只看到官方判定首次成功为止，之后环境已重置）。

只依赖 numpy。读官方评测的 data/runs/<标签>/trace_s<种子>.npz 和 CLEAR 的 data/runs/clear/<标签>/trace-moderate-s<种子>.npz。
"""
import os
from pathlib import Path

import numpy as np

RUNS = Path(os.environ['STUDY_DATA']) / 'runs'
SEEDS = (0, 1, 42) + tuple(range(200, 210))
CONFIRM = tuple(range(200, 210))
BASES = (0, 42, 3072)
KEYS = ('官方判定（推杆和 T 块一起算）', '只看 T 块（20 像素 / 20 度）', '只看推杆（20 像素）')


def split(paths):
    out = {k: [] for k in KEYS}
    reached = {'block_end': [], 'pusher_end': []}
    for path in paths:
        t = np.load(path)
        state, goal, term = t['state'], t['goal_state'], t['terminated']
        joint = np.linalg.norm(state[:, :, 0:4] - goal[None, :, 0:4], axis=-1)
        block = np.linalg.norm(state[:, :, 2:4] - goal[None, :, 2:4], axis=-1)
        pusher = np.linalg.norm(state[:, :, 0:2] - goal[None, :, 0:2], axis=-1)
        angle = np.abs(state[:, :, 4] - goal[None, :, 4])
        angle = np.degrees(np.minimum(angle, 2 * np.pi - angle))
        first = np.where(term.any(0), term.argmax(0), term.shape[0])
        valid = np.arange(term.shape[0])[:, None] <= first[None, :]
        if not ((((joint < 20) & (angle < 20) & valid).any(0)) == term.any(0)).all():
            raise SystemExit(f'{path}: 从轨迹重算的官方判定与记录不一致')
        out[KEYS[0]].append(term.any(0))
        out[KEYS[1]].append(((block < 20) & (angle < 20) & valid).any(0))
        out[KEYS[2]].append(((pusher < 20) & valid).any(0))
        reached['block_end'].append((block[-1] < 20) & (angle[-1] < 20))
        reached['pusher_end'].append(pusher[-1] < 20)
    return {k: np.concatenate(v) for k, v in {**out, **reached}.items()}


def table(title, cells):
    """cells: {名称: [每个底座的轨迹路径列表]}，第一项是对照。"""
    print(f'== {title} ==')
    rng = np.random.default_rng(0)
    data = {name: [split(paths) for paths in groups] for name, groups in cells.items()}
    reference = next(iter(data))
    for key in KEYS:
        a = np.stack([g[key] for g in data[reference]])
        row = [f'{reference} {100 * a.mean():.1f}']
        for name, groups in data.items():
            if name == reference:
                continue
            h = np.stack([g[key] for g in groups])
            d = (h.astype(float) - a.astype(float)).mean(0)
            means = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
            row.append(f'{name} {100 * h.mean():.1f}（{100 * d.mean():+.2f} [{100 * np.percentile(means, 2.5):+.2f}, {100 * np.percentile(means, 97.5):+.2f}]，'
                       f'转胜 {int((~a & h).sum())}、转败 {int((a & ~h).sum())}）')
        print(f'  {key}: ' + '；'.join(row))
    for name, groups in data.items():
        full, block, pusher = (np.concatenate([g[k] for g in groups]) for k in KEYS)
        block_end, pusher_end = (np.concatenate([g[k] for g in groups]) for k in ('block_end', 'pusher_end'))
        failed = ~full
        print(f'  {name}失败 {int(failed.sum())} 局: T 块曾到位 {int((failed & block).sum())}，T 块从未到位 {int((failed & ~block).sum())}；'
              f'预算结束时 T 块在位而推杆不在位 {int((failed & block_end & ~pusher_end).sum())}')


def main():
    official = lambda tag: [[RUNS / tag / f'trace_s{s}.npz' for s in CONFIRM]]
    table('官方评测确认集，三个底座 × 1,000 局，论文表 1 的动作头', {
        '原始': [official(t)[0] for t in ('base_rh5', 'base_s42', 'base_s3072')],
        '微调后': [official(t)[0] for t in ('ft_confirm', 'ft_s42', 'ft_s3072')]})
    table('官方评测确认集，底座种子 0，1,000 局，与带搜索比较', {
        '原始不搜索': official('base_rh5'), '微调不搜索': official('ft_confirm'),
        '原始加搜索': official('guarded_base'), '微调加搜索': official('guarded_ft')})
    clear = lambda pattern: [[RUNS / 'clear' / pattern.format(b) / f'trace-moderate-s{s}.npz' for s in SEEDS] for b in BASES]
    table('CLEAR 宽松档，三个底座 × 1,300 题，重新微调的动作头', {
        '原始不搜索': clear('base_s{}'), '微调不搜索': clear('clear_s{}'),
        '原始加搜索': clear('base_s{}_ga'), '微调加搜索': clear('clear_s{}_ga')})


if __name__ == '__main__':
    main()
