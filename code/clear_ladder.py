"""PushT：从 CLEAR 严格档的轨迹上，逐级放宽判定，看提升在哪一级消失（探索性，事后加的分析）。

严格档的评测一直跑到“严格判定成功”或预算用完为止，而控制器的行为与用哪种判定无关，
所以在同一批轨迹上可以准确地重算任何更宽的、只看 T 块的判定（更宽的判定一定不晚于严格判定触发）。
带推杆位置的官方判定不在此列：严格判定不约束推杆，成功后环境被重置，官方判定之后会不会触发无从得知。

只依赖 numpy。读 data/runs/clear/<标签>/trace-strict-s<种子>.npz。
"""
import os
from pathlib import Path

import numpy as np

RUNS = Path(os.environ['STUDY_DATA']) / 'runs' / 'clear'
SEEDS = (0, 1, 42) + tuple(range(200, 210))
BASES = (0, 42, 3072)
# （名称，位置容差，角度容差，需要连续保持的步数）
RUNGS = (('只看 T 块，20 像素 / 20 度，到过一次', 20, 20, 1),
         ('只看 T 块，10 像素 / 20 度，到过一次', 10, 20, 1),
         ('只看 T 块，20 像素 / 10 度，到过一次', 20, 10, 1),
         ('只看 T 块，10 像素 / 10 度，到过一次', 10, 10, 1),
         ('只看 T 块，10 像素 / 10 度，保持 2 步', 10, 10, 2),
         ('只看 T 块，10 像素 / 10 度，保持 3 步（即严格档）', 10, 10, 3))


def rung_outcomes(tag, suffix=''):
    out = {name: [] for name, *_ in RUNGS}
    for seed in SEEDS:
        t = np.load(RUNS / f'{tag}{suffix}' / f'trace-strict-s{seed}.npz')
        state, goal, term = t['state'], t['goal_state'], t['terminated']
        pos = np.linalg.norm(state[:, :, 2:4] - goal[None, :, 2:4], axis=-1)
        ang = np.abs(state[:, :, 4] - goal[None, :, 4])
        ang = np.degrees(np.minimum(ang, 2 * np.pi - ang))
        first = np.where(term.any(0), term.argmax(0), term.shape[0])     # 严格判定首次成功的步；之后环境已重置
        valid = np.arange(term.shape[0])[:, None] <= first[None, :]
        for name, p, a, hold in RUNGS:
            inside = (pos < p) & (ang < a) & valid
            run = np.zeros(inside.shape[1], dtype=int)
            hit = np.zeros(inside.shape[1], dtype=bool)
            for step in range(inside.shape[0]):
                run = np.where(inside[step], run + 1, 0)
                hit |= run >= hold
            out[name].append(hit)
        if not (out[RUNGS[-1][0]][-1] == term.any(0)).all():
            raise SystemExit(f'{tag} 种子 {seed}: 重算的严格判定与记录不一致')
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    for suffix, label in (('', '第一遍'), ('_r2', '第二遍')):
        rng = np.random.default_rng(0)
        base = [rung_outcomes(f'base_s{b}', suffix) for b in BASES]
        head = [rung_outcomes(f'clear_s{b}', suffix) for b in BASES]
        print(f'== {label}：严格档的 1,300 题 × 三个底座，同一批轨迹，判定逐级收紧 ==')
        for name, *_ in RUNGS:
            a, b = np.stack([x[name] for x in base]), np.stack([x[name] for x in head])
            d = (b.astype(float) - a.astype(float)).mean(0)
            means = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
            print(f'  {name:<32} 原始 {100 * a.mean():5.1f} → 微调后 {100 * b.mean():5.1f}   差 {100 * d.mean():+5.2f} '
                  f'[{100 * np.percentile(means, 2.5):+5.2f}, {100 * np.percentile(means, 97.5):+5.2f}]   由败转胜 {int((~a & b).sum())}，由胜转败 {int((a & ~b).sum())}')


if __name__ == '__main__':
    main()
