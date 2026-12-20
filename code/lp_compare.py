"""与 LePlanner 的同题比较（判定标准见 protocol_confirm.md“与 LePlanner 同题比较”）。

INTACT 一侧读官方评测脚本自己写下的记录（抽到的示范、起点、逐局成败）；
LePlanner 一侧读 leplanner_eval.py 写下的记录。先核对两边是同一批题、同样的顺序，再逐局配对。
用法: python lp_compare.py
"""
import os
import json
from pathlib import Path

import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
MAIN = list(range(200, 210))
ALL = MAIN + [0, 1, 42]
INTACT = {'原始 INTACT，5 段': ('intact_goal_pusht_s0_p77_v1', 'base_rh5'), '微调后，5 段': ('ft_fixed_u2000', 'ft_fixed'),
          '原始 INTACT，1 段': ('intact_goal_pusht_s0_p77_v1', 'base_rh1'), '微调后，1 段': ('ft_fixed_u2000', 'ft_fixed_rh1')}
LEPLANNER = {'LePlanner，5 段': 'lp_rh5', 'LePlanner，1 段': 'lp_rh1'}


def load(name, seeds):
    keys, wins, extra = [], [], []
    for s in seeds:
        if name in INTACT:
            folder, tag = INTACT[name]
            f = DATA / folder / 'runs' / tag / f'pusht_direct_s{s}.txt.json'
            if not f.exists():
                return None
            d = json.loads(f.read_text())
            assert d['receding_horizon'] == (5 if '5 段' in name else 1), (name, d['receding_horizon'])
            wins += d['metrics']['episode_successes']
            t = d['metrics']['solver_timing']
            extra.append((t['num_solves'], t['forward_calls_mean'], d['metrics']['cem_time_per_episode']))
        else:
            f = DATA / 'runs' / LEPLANNER[name] / f's{s}.json'
            if not f.exists():
                return None
            d = json.loads(f.read_text())
            assert d['receding_horizon'] == (5 if '5 段' in name else 1) and d['pairs'] == 'intact'
            wins += d['episode_successes']
            extra.append((d['solver_calls'], d['predictor_rows_per_episode'], d['solve_seconds_per_episode']))
        keys += [(s, e, t) for e, t in zip(d['eval_episodes'], d['eval_start_steps'])]
    return keys, np.array(wins, dtype=float), np.array(extra, dtype=float).mean(0)


def paired(a, b, rng, draws=10000):
    d = a - b
    pick = rng.integers(0, len(d), size=(draws, len(d)))
    lo, hi = np.percentile(d[pick].mean(1) * 100, [2.5, 97.5])
    verdict = '我们更高' if lo > 0 else 'LePlanner 更高' if hi < 0 else '没有显著差异'
    return f'{100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  我们胜对方败 {int((d > 0).sum())}  我们败对方胜 {int((d < 0).sum())}', verdict


def main():
    rng = np.random.default_rng(0)
    for label, seeds in (('评测种子 200 到 209，1,000 局（主要）', MAIN), ('加上官方评测种子，1,300 局', ALL)):
        print(f'== {label}')
        got = {n: load(n, seeds) for n in list(INTACT) + list(LEPLANNER)}
        ref = got['原始 INTACT，5 段'][0]
        for n, g in got.items():
            if g is None:
                print(f'  {n}: 尚未跑完')
                continue
            assert g[0] == ref, f'{n} 的题目或顺序与参照不一致'
            print(f'  {n}: {100 * g[1].mean():.1f}%   每局规划 {g[2][0]:.0f} 次  ' + ('每次规划调用预测器 %.0f 次' % g[2][1] if n in INTACT else '每局预测器处理 %.1f 行' % g[2][1]) + f'  每局规划耗时 {g[2][2]:.3f} 秒')
        for cond in ('5 段', '1 段'):
            lp = got[f'LePlanner，{cond}']
            for ours in (f'微调后，{cond}', f'原始 INTACT，{cond}'):
                if lp is None or got[ours] is None:
                    continue
                text, verdict = paired(got[ours][1], lp[1], rng)
                print(f'  条件{"A" if cond == "5 段" else "B"}  {ours} 减 LePlanner: {text}' + (f'  → {verdict}' if ours.startswith('微调后') else ''))
        if got['LePlanner，1 段'] is not None:
            text, _ = paired(got['微调后，5 段'][1], got['LePlanner，1 段'][1], rng)
            print(f'  跨条件（只作描述）  微调后 5 段 减 LePlanner 1 段: {text}')
        if got['微调后，1 段'] is not None and got['原始 INTACT，1 段'] is not None:
            d = got['微调后，1 段'][1] - got['原始 INTACT，1 段'][1]
            pick = rng.integers(0, len(d), size=(10000, len(d)))
            lo, hi = np.percentile(d[pick].mean(1) * 100, [2.5, 97.5])
            print(f'  附：每走 1 段重新规划时，微调后 减 原始 INTACT: {100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]')


if __name__ == '__main__':
    main()
