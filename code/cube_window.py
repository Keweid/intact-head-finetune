"""Cube 的丢局集中在哪些起点（探索性分析，2026-12-18，外部审稿建议后补做）。

窗口只用最初那批评测（评测种子 200 到 209，ft_cube_s0）的 10 个丢局来定：把它们的起点步分成前后两簇，
各取最小到最大，得到第 7 到 10 步和第 96 到 100 步。之后原样用到另外两批评测上（各自是一次独立的微调）。
起点步取自官方评测自己写下的记录；记录里的逐局成败与轨迹文件逐局相同（verify.py 第 10 部分核对）。
用法: python cube_window.py
"""
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
RUNS = DATA / 'runs'
BASE = 'intact_goal_cube_s0_p77_v1'
WINDOWS = ((7, 10), (96, 100))
# 名称, 种子, 原始模型的评测, 微调检查点, 微调模型的评测, 改进设置的评测, 夹爪换回原始(R), 只换夹爪(I)
SETS = [('最初那批（评测种子 200 到 209，ft_cube_s0；窗口由它定）', range(200, 210), 'cube_base_s0', 'ft_cube_s0_u2000', 'cube_ft_s0', 'cubefix_roll', 'cubeswap_rescue_orig', 'cubeswap_induce_orig'),
        ('开发那批（评测种子 100 到 109，cubefix_ref）', range(100, 110), 'cube_base_dev', 'cubefix_ref_u2000', 'cubefix_ref', 'cubefix_roll', 'cubeswap_rescue_dev', 'cubeswap_induce_dev'),
        ('全新那批（评测种子 300 到 309，cubeconf_main）', range(300, 310), 'cubeconf_base', 'cubeconf_main_u2000', 'cubeconf_main', 'cubeconf_roll', 'cubeswap_rescue', 'cubeswap_induce')]


def record(checkpoint, tag, seed):
    (path,) = (DATA / checkpoint / 'runs' / tag).glob(f'*_s{seed}.txt.json')
    d = json.loads(path.read_text())
    return np.array(d['eval_episodes']), np.array(d['eval_start_steps']), np.array(d['metrics']['episode_successes'], bool)


def success(tag, seeds):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'].any(0) for s in seeds])


def load(seeds, base_tag, checkpoint, tuned_tag):
    start = []
    for s in seeds:
        e1, s1, ok1 = record(BASE, base_tag, s)
        e2, s2, ok2 = record(checkpoint, tuned_tag, s)
        assert (e1 == e2).all() and (s1 == s2).all(), '两组评测不是同一批题'
        assert (ok1 == success(base_tag, [s])).all() and (ok2 == success(tuned_tag, [s])).all(), '记录与轨迹的逐局顺序不一致'
        start.append(s1)
    return np.concatenate(start), success(base_tag, seeds), success(tuned_tag, seeds)


def inside(start, windows=WINDOWS):
    out = np.zeros(len(start), bool)
    for lo, hi in windows:
        out |= (start >= lo) & (start <= hi)
    return out


def fisher(a, b, c, d):
    try:
        from scipy.stats import fisher_exact
        return f'{fisher_exact([[a, b], [c, d]])[1]:.1e}'
    except ImportError:
        return '（未装 scipy）'


def main():
    every_start, every_lost = [], []
    for i, (name, seeds, base_tag, checkpoint, tuned_tag, revised_tag, r_tag, i_tag) in enumerate(SETS):
        start, base, tuned = load(seeds, base_tag, checkpoint, tuned_tag)
        lost = base & ~tuned
        if i == 0:
            s = np.sort(start[lost]); cut = np.argmax(np.diff(s)) + 1
            found = ((int(s[:cut].min()), int(s[:cut].max())), (int(s[cut:].min()), int(s[cut:].max())))
            assert found == WINDOWS, found
            print(f'窗口的来历：最初那批 {int(lost.sum())} 个丢局的起点步是 {s.tolist()} → 窗口 {found}（含两端）')
            print(f'可用的起点步是第 0 到 175 步共 176 个，窗口占其中 {sum(hi - lo + 1 for lo, hi in WINDOWS)} 个')
        w = inside(start)
        print(name)
        print(f'  共 {len(start)} 局，由胜转败 {int(lost.sum())}，由败转胜 {int((~base & tuned).sum())}；窗口内的局占 {100 * w.mean():.1f}%')
        print(f'  窗口内丢 {int(lost[w].sum())}/{int(w.sum())}（{100 * lost[w].mean():.2f}%）  窗口外丢 {int(lost[~w].sum())}/{int((~w).sum())}（{100 * lost[~w].mean():.2f}%）'
              f'  丢局中落在窗口内的占 {100 * lost[w].sum() / lost.sum():.2f}%  费希尔精确检验 p={fisher(int(lost[w].sum()), int((w & ~lost).sum()), int(lost[~w].sum()), int((~w & ~lost).sum()))}')
        print(f'  窗口外的丢局起点步: {sorted(start[lost & ~w].tolist())}')
        revised = success(revised_tag, seeds)
        print(f'  改进设置（{revised_tag}）: 窗口内成功 {int(revised[w].sum())}/{int(w.sum())}，窗口外成功 {int(revised[~w].sum())}/{int((~w).sum())}（原始模型 {int(base[w].sum())}/{int(w.sum())}、{int(base[~w].sum())}/{int((~w).sum())}）')
        r, ii = success(r_tag, seeds), success(i_tag, seeds)
        print(f'  夹爪换回原始模型后: 窗口内丢 {int((base & ~r)[w].sum())}，窗口外丢 {int((base & ~r)[~w].sum())}；只换上微调的夹爪: 窗口内丢 {int((base & ~ii)[w].sum())}，窗口外丢 {int((base & ~ii)[~w].sum())}')
        every_start.append(start); every_lost.append(lost)
    start, lost = np.concatenate(every_start), np.concatenate(every_lost)
    print('三批合并（3,000 局）')
    print('  各起点步的 丢局/局数（只列出现过丢局的步）: ' + '  '.join(f'第{v}步 {int(lost[start == v].sum())}/{int((start == v).sum())}' for v in np.unique(start[lost])))
    wide = inside(start, ((7, 12), (95, 100)))
    print(f'  全部 {int(lost.sum())} 个丢局的起点都在第 7 到 12 步或第 95 到 100 步: 这 12 个起点步上丢 {int(lost[wide].sum())}/{int(wide.sum())}（{100 * lost[wide].mean():.1f}%），其余 {int((~wide).sum())} 局丢 {int(lost[~wide].sum())}')
    print('  （这个放宽的范围是看过三批之后才定的，只作描述；预先固定的是上面的窗口）')

    # 第二轮复审（2026-12-20）之后加的事后敏感性分析：全新那批（评测种子 300 到 309）里，有些局的示范也出现在更早的评测中
    # （评测种子 0、1、42、100 到 109、200 到 209）。被评测的动作头微调时已排除这些示范，所以这不是训练泄漏；
    # 这里只看去掉这些局以后，窗口内外的对比变不变。
    earlier_demo, earlier_pair = set(), set()
    for tag, seeds in (('cube_base_s0', (0, 1, 42) + tuple(range(200, 210))), ('cube_base_dev', tuple(range(100, 110)))):
        for seed in seeds:
            e, st, _ = record(BASE, tag, seed)
            earlier_demo.update(e.tolist()); earlier_pair.update(zip(e.tolist(), st.tolist()))
    name, seeds, base_tag, checkpoint, tuned_tag = SETS[2][:5]
    start, base, tuned = load(seeds, base_tag, checkpoint, tuned_tag)
    demo = np.concatenate([record(BASE, base_tag, seed)[0] for seed in seeds])
    shared = np.array([d in earlier_demo for d in demo.tolist()])
    same = sum((d, t) in earlier_pair for d, t in zip(demo.tolist(), start.tolist()))
    lost, w = base & ~tuned, inside(start)
    print('全新那批与更早评测共用示范的局（事后敏感性分析）')
    print(f'  1,000 局里示范也出现在更早评测中的 {int(shared.sum())} 局，其中起点也相同的 {same} 局；1,000 局对应 {len(set(zip(demo.tolist(), start.tolist())))} 个不同的（示范，起点）组合')
    for label, keep in (('全部', np.ones(len(start), bool)), ('去掉共用示范的局', ~shared)):
        a, b, c, d = int((lost & w & keep).sum()), int((w & keep).sum()), int((lost & ~w & keep).sum()), int((~w & keep).sum())
        print(f'  {label}（{int(keep.sum())} 局）: 窗口内丢 {a}/{b}（{100 * a / b:.2f}%）  窗口外丢 {c}/{d}（{100 * c / d:.2f}%）  风险差 {100 * (a / b - c / d):+.2f} 个百分点  费希尔精确检验 p={fisher(a, b - a, c, d - c)}')


if __name__ == '__main__':
    main()
