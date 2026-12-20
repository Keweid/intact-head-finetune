"""比较两组官方评测结果。同一评测种子抽到的是同一批起点和目标，所以按局配对。

用法: python compare.py <基线标签> <对比标签> [种子...]
"""
import os
import sys
from pathlib import Path

import numpy as np

RUNS = Path(os.environ['STUDY_DATA']) / 'runs'


def load(tag, seeds):
    ok, used = [], []
    for seed in seeds:
        path = RUNS / tag / f'trace_s{seed}.npz'
        if path.exists():
            z = np.load(path)
            ok.append(z['terminated'].any(0))
            used.append(seed)
    return ok, used


def main():
    base_tag, new_tag = sys.argv[1:3]
    seeds = [int(s) for s in sys.argv[3:]] or [0, 1, 42]
    base, used_a = load(base_tag, seeds)
    new, used_b = load(new_tag, seeds)
    common = [s for s in used_a if s in used_b]
    if not common:
        print('没有共同的评测种子')
        return
    a = np.concatenate([base[used_a.index(s)] for s in common]).astype(float)
    b = np.concatenate([new[used_b.index(s)] for s in common]).astype(float)
    rng = np.random.default_rng(0)
    draw = rng.integers(0, len(a), size=(10000, len(a)))
    diff = (b[draw] - a[draw]).mean(1) * 100
    lo, hi = np.percentile(diff, [2.5, 97.5])
    per = ' '.join(f'{s}:{100 * base[used_a.index(s)].mean():.0f}→{100 * new[used_b.index(s)].mean():.0f}' for s in common)
    print(f'{base_tag} {100 * a.mean():.1f}%  →  {new_tag} {100 * b.mean():.1f}%   差 {100 * (b.mean() - a.mean()):+.1f} 点 '
          f'[95% {lo:+.1f}, {hi:+.1f}]   {len(a)} 局   由败转胜 {int(((a == 0) & (b == 1)).sum())}  由胜转败 {int(((a == 1) & (b == 0)).sum())}')
    print('  各种子:', per)


if __name__ == '__main__':
    main()
