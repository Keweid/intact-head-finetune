"""PushT 确认集上，成功出现在第几步，以及“第一次规划内成功”的增加有多少是真正由败转胜（描述性，2026-12-18，外部审稿建议后补做）。

评测预算 50 步，每 25 步重新规划一次：第 1 到 25 步执行第一次规划的 5 段，第 26 到 50 步执行第二次规划。
用法: python first_plan.py
"""
import os
from pathlib import Path

import numpy as np

RUNS = Path(os.environ['STUDY_DATA']) / 'runs'
SEEDS = range(200, 210)
NEVER = 10 ** 6


def first_success(tag):
    out = []
    for s in SEEDS:
        t = np.load(RUNS / tag / f'trace_s{s}.npz')['terminated']          # 步 × 局
        out.append(np.where(t.any(0), t.argmax(0) + 1, NEVER))             # 首次成功所在的步，从 1 数
    return np.concatenate(out)


def cumulative(label, a_tag, b_tag, marks):
    a, b = first_success(a_tag), first_success(b_tag)
    print(f'{label}（{a_tag} 对 {b_tag}，{len(a)} 局）到第 N 步为止已成功的局数')
    for k in marks:
        print(f'  前 {k:>2} 步: 原始 {int((a <= k).sum()):>3}  微调 {int((b <= k).sum()):>3}  差 {int((b <= k).sum()) - int((a <= k).sum()):+d}')
    return a, b


def main():
    a, b = cumulative('每 5 段重新规划', 'base_rh5', 'ft_confirm', (5, 10, 15, 20, 25, 30, 50))
    phase = lambda f: np.where(f <= 25, 0, np.where(f <= 50, 1, 2))
    pa, pb = phase(a), phase(b)
    names = ['第一次规划内成功', '第二次规划内成功', '失败']
    print('转移表（行: 原始模型，列: 微调后）  ' + ' / '.join(names))
    for i in range(3):
        print(f'  {names[i]}: {[int(((pa == i) & (pb == j)).sum()) for j in range(3)]}')
    new_first = (pb == 0) & (pa != 0)
    print(f'微调后新增的“第一次规划内成功” {int(new_first.sum())} 局：其中原始模型第二次规划也能成功的 {int((new_first & (pa == 1)).sum())} 局，原始模型失败的 {int((new_first & (pa == 2)).sum())} 局')
    gained, lost = (pa == 2) & (pb != 2), (pa != 2) & (pb == 2)
    print(f'由败转胜 {int(gained.sum())} 局：微调后在第一次规划内完成的 {int((gained & (pb == 0)).sum())} 局，第二次规划内完成的 {int((gained & (pb == 1)).sum())} 局')
    print(f'由胜转败 {int(lost.sum())} 局：原始模型在第一次规划内完成的 {int((lost & (pa == 0)).sum())} 局，第二次规划内完成的 {int((lost & (pa == 1)).sum())} 局')
    cumulative('每 1 段重新规划', 'base_rh1', 'ft_fixed_rh1', (5, 10, 15, 20, 25, 30, 50))


if __name__ == '__main__':
    main()
