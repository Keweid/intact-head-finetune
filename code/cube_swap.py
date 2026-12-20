"""Cube 全新确认与夹爪互换的汇总和判定（约定见 protocol_confirm.md“Cube：全新确认集与夹爪互换”）。

A 原始模型；C 微调模型；R 其余 4 维来自微调模型、夹爪来自原始模型；I 其余 4 维来自原始模型、夹爪来自微调模型。
全部按局配对，自助法 10,000 次。
用法: python cube_swap.py
"""
import os
from pathlib import Path

import numpy as np

RUNS = Path(os.environ['STUDY_DATA']) / 'runs'
SETS = {
    '全新题目（评测种子 300 到 309，cubeconf_main）': (range(300, 310), 'cubeconf_base', 'cubeconf_main', 'cubeswap_rescue', 'cubeswap_induce'),
    '开发题目（评测种子 100 到 109，cubefix_ref）': (range(100, 110), 'cube_base_dev', 'cubefix_ref', 'cubeswap_rescue_dev', 'cubeswap_induce_dev'),
    '原确认题目（评测种子 200 到 209，ft_cube_s0）': (range(200, 210), 'cube_base_s0', 'cube_ft_s0', 'cubeswap_rescue_orig', 'cubeswap_induce_orig'),
}


def load(tag, seeds):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'].any(0) for s in seeds]).astype(float)


def solved_at_start(tag, seeds):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'][0] for s in seeds]).astype(bool)


def diff(name, a, b):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), size=(10000, len(a)))
    lo, hi = np.percentile((b - a)[idx].mean(1) * 100, [2.5, 97.5])
    print(f'  {name}: {100 * a.mean():.1f}% → {100 * b.mean():.1f}%  差 {100 * (b - a).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  '
          f'由败转胜 {int(((a == 0) & (b == 1)).sum())}  由胜转败 {int(((a == 1) & (b == 0)).sum())}')
    return lo, hi


def swap_block(a, c, r, i, judge):
    print(f'  成功率  A={100 * a.mean():.1f}%  C={100 * c.mean():.1f}%  R={100 * r.mean():.1f}%  I={100 * i.mean():.1f}%   {len(a)} 局')
    diff('C − A  微调模型', a, c)
    rc = diff('R − C  把夹爪换回原始模型', c, r)
    ra = diff('R − A', a, r)
    ia = diff('I − A  只把夹爪换成微调模型的', a, i)
    diff('I − C', c, i)
    lost = (a == 1) & (c == 0)
    print(f'  C 相对 A 丢掉的 {int(lost.sum())} 局里：R 成功 {int(r[lost].sum())} 局，I 成功 {int(i[lost].sum())} 局')
    if judge:
        if rc[0] > 0 and ra[0] <= 0 <= ra[1]:
            v4 = '把夹爪通道换回原始模型即可消除下降'
        elif rc[0] > 0 and ra[1] < 0:
            v4 = f'部分消除（救回 {int(r[lost].sum())}/{int(lost.sum())} 局）'
        elif rc[0] > 0:
            v4 = '换回夹爪后高于原始模型（约定之外的情况，如实报告）'
        else:
            v4 = '夹爪通道不能解释下降'
        v5 = '只换夹爪就足以造成下降' if ia[1] < 0 else ('只换夹爪不足以造成下降' if ia[0] <= 0 else '只换夹爪后反而更高（约定之外的情况，如实报告）')
        print(f'  判定 4（换回夹爪能否消除下降）: {v4}')
        print(f'  判定 5（只换夹爪能否造成下降）: {v5}')


def main():
    fresh = list(range(300, 310))
    a, c, roll = (load(t, fresh) for t in ('cubeconf_base', 'cubeconf_main', 'cubeconf_roll'))
    print('== 第一部分：全新确认（评测种子 300 到 309）')
    ca = diff('cubeconf_main − 原始', a, c)
    ra = diff('cubeconf_roll − 原始', a, roll)
    diff('cubeconf_roll − cubeconf_main', c, roll)
    print(f'  判定 1（失败是否重现）: {"下降在全新题目上重现" if ca[1] < 0 else ("未重现" if ca[0] <= 0 else "反而更高（约定之外的情况，如实报告）")}')
    print(f'  判定 2（修订设置是否消除了下降）: {"下降仍在" if ra[1] < 0 else "没有下降"}')
    start = solved_at_start('cubeconf_base', fresh)
    print(f'  开局即成功的局占 {100 * start.mean():.1f}%；去掉之后 {int((~start).sum())} 局：'
          f'原始 {100 * a[~start].mean():.1f}%  原设置 {100 * c[~start].mean():.1f}%  修订设置 {100 * roll[~start].mean():.1f}%')

    pooled = [[], [], [], []]
    for part, (title, (seeds, ta, tc, tr, ti)) in enumerate(SETS.items()):
        seeds = list(seeds)
        if not all((RUNS / t / f'trace_s{s}.npz').exists() for t in (tr, ti) for s in seeds):
            print(f'== {title}: 互换评测尚未完成，跳过')
            continue
        print(f'== {"第二部分：夹爪互换，" if part == 0 else "第三部分（只作描述，不独立）："}{title}')
        rows = [load(t, seeds) for t in (ta, tc, tr, ti)]
        swap_block(*rows, judge=part == 0)
        for bucket, row in zip(pooled, rows):
            bucket.append(row)
    if len(pooled[0]) == len(SETS):
        print('== 三批合并（只作描述；每批用各自的微调模型）')
        swap_block(*(np.concatenate(b) for b in pooled), judge=False)


if __name__ == '__main__':
    main()
