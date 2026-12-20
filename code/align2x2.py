"""动作历史对齐的 2×2 对照的汇总与判定（约定见 protocol_confirm.md“动作历史对齐的 2×2 对照”）。

A 原始权重 + 官方展开，B 原始权重 + 对齐展开，C 官方展开上微调 + 官方展开评测，D 对齐展开上微调 + 对齐展开评测。
全部按局配对；交互项 (C − A) − (D − B) 也按局重抽。
用法: python align2x2.py
"""
import os
from pathlib import Path

import numpy as np

RUNS = Path(os.environ['STUDY_DATA']) / 'runs'
MAIN = list(range(200, 210))
ALL = MAIN + [0, 1, 42]
TAGS = {'A': 'base_rh5', 'B': 'base_align', 'C': 'ft_fixed', 'D': 'ft_align', 'E': 'ft_fixed_evalalign', 'F': 'ft_align_off'}


def load(tag, seeds):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'].any(0) for s in seeds]).astype(float)


def boot(x, draws=10000):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    return np.percentile(x[idx].mean(1) * 100, [2.5, 97.5])


def line(name, a, b):
    lo, hi = boot(b - a)
    print(f'  {name}: {100 * a.mean():.1f}% → {100 * b.mean():.1f}%  差 {100 * (b - a).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  '
          f'由败转胜 {int(((a == 0) & (b == 1)).sum())}  由胜转败 {int(((a == 1) & (b == 0)).sum())}')
    return 100 * (b - a).mean(), lo, hi


def block(title, seeds, judge):
    r = {k: load(t, seeds) for k, t in TAGS.items()}
    print(f'== {title}，{len(r["A"])} 局')
    print('  成功率  ' + '  '.join(f'{k}={100 * v.mean():.1f}%' for k, v in r.items()))
    line('B − A  对齐本身（原始权重）', r['A'], r['B'])
    gain_off = line('C − A  官方展开下微调的提升', r['A'], r['C'])
    gain_al = line('D − B  对齐展开下微调的提升', r['B'], r['D'])
    inter = (r['C'] - r['A']) - (r['D'] - r['B'])
    lo, hi = boot(inter)
    print(f'  交互项 (C − A) − (D − B): {100 * inter.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]')
    line('D − C  两种做法的终点', r['C'], r['D'])
    line('E − C  官方展开上微调的权重，换成对齐展开评测', r['C'], r['E'])
    line('F − D  对齐展开上微调的权重，换成官方展开评测', r['D'], r['F'])
    if judge:
        v1 = '仍然有效' if gain_al[1] > 0 else '修正后不成立'
        v2 = '部分提升来自补偿' if lo > 0 else ('对齐后提升更大' if hi < 0 else '没有证据表明提升来自补偿')
        share = f'；(D − B) 占 (C − A) 的 {100 * gain_al[0] / gain_off[0]:.0f}%' if gain_off[0] else ''
        print(f'  判定 1（修正历史后微调是否仍然有效）: {v1}')
        print(f'  判定 2（提升是否来自补偿实现偏差）: {v2}{share}')


def main():
    block('评测种子 200 到 209（主要）', MAIN, True)
    block('加上官方评测种子 0、1、42', ALL, False)
    print('== 每走 1 段就重新规划，评测种子 200 到 209（只作描述）')
    base, fixed, aligned = (load(t, MAIN) for t in ('base_rh1', 'ft_fixed_rh1', 'ft_align_rh1'))
    line('ft_fixed_rh1 − base_rh1', base, fixed)
    line('ft_align_rh1 − base_rh1', base, aligned)
    line('ft_align_rh1 − ft_fixed_rh1', fixed, aligned)


if __name__ == '__main__':
    main()
