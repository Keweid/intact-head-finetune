"""按 protocol.md 的读法汇总确认实验。本脚本写于评测开始之前。

用法: python dim_score.py [微调种子 ...]   （默认 0 1 2；只给一部分种子时门槛按种子数折算，结论以三个种子齐全时为准）
只依赖 numpy。
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

D = Path(os.environ['STUDY_DATA'])
RUNS = D / 'pilot_runs'
BASE = 'intact_goal_cube_s0_p77_v1'
FRESH = list(range(400, 410))
ARMS = ['main', 'uniform', 'rule', 'hand', 'mirror', 'dataw']
WINDOWS = ((7, 10), (96, 100))
BUDGET = 50
DRAWS = 10000
rng = np.random.default_rng(0)


def record(ckpt, tag, seed):
    (path,) = (D / ckpt / 'pilot_runs' / tag).glob(f'*_s{seed}.txt.json')
    d = json.loads(path.read_text())
    return np.array(d['eval_episodes']), np.array(d['eval_start_steps']), np.array(d['metrics']['episode_successes'], bool)


def load(ckpt, tag):
    """每局第一次达到成功判定的步（从 0 数；没成功记一个很大的数）、示范编号、起点步。"""
    first, eps, starts = [], [], []
    for s in FRESH:
        t = np.load(RUNS / tag / f'trace_s{s}.npz')['terminated']
        assert t.shape[0] <= BUDGET, (tag, s, t.shape)
        won = t.any(0)
        e, st, ok = record(ckpt, tag, s)
        assert (ok == won).all(), f'{tag} 评测种子 {s}: 官方记录与轨迹的逐局成败不一致'
        first.append(np.where(won, t.argmax(0), 10 ** 6)); eps.append(e); starts.append(st)
    return np.concatenate(first), np.concatenate(eps), np.concatenate(starts)


def ci(d):
    d = np.asarray(d, float)
    b = d[rng.integers(0, len(d), (DRAWS, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)


def show(v):
    return f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]'


def check_head(name, seed):
    """训练记录：排除名单包含全新题目，微调种子、损失权重符合约定；逐维权重取自微调日志的第一行。"""
    folder = next(p for p in (D / 'checkpoints' / name, D / 'pilot_checkpoints' / name) if p.exists())
    args = json.loads((folder / 'train_log.json').read_text())['args']
    assert set(FRESH) <= set(args['holdout_seeds']) and args['seed'] == seed and args['updates'] == 2000, (name, args)
    assert args['base'] == BASE and args['w_native'] == 1 and args['w_plan'] == 1, (name, args)
    log = (RUNS / 'ft_logs' / f'{name[:-6]}.log').read_text().splitlines()
    head = [l for l in log if l.startswith('展开模仿项的逐维权重')]
    return (head[0].split('权重', 1)[1].strip() if head else ('全 1（finetune.py）' if args['w_roll'] == 1 else '无')), args['w_roll']


def main():
    seeds = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
    n_seeds = len(seeds)
    measure = json.loads((RUNS / 'dimA_measure.json').read_text())
    print('一、规则的测量（训练片段）')
    print('   相对敏感度 r_d: ' + '  '.join(f'{x:.3f}' for x in measure['relative_sensitivity']) + f'；阈值 {measure["tau"]}；看不清的维度 {measure["blind_dims"]}')
    print('   动作头预测方差 v_d: ' + '  '.join(f'{x:.4f}' for x in measure['head_variance'])
          + f'；数据判据取同样多的维度 {measure["data_set_same_size"]}，与模型判据相同: {measure["data_set_equals_blind"]}')

    fb, eb, sb = load(BASE, 'dimA_base')
    n = len(fb)
    wb = fb < BUDGET
    F = {}
    print(f'\n二、各臂的设置核对（{n_seeds} 个微调种子 {seeds}，每个 {n} 局；评测种子 {FRESH[0]} 到 {FRESH[-1]}）')
    for arm in ARMS:
        rows = []
        for f in seeds:
            name = f'dimA_{arm}_f{f}_u2000'
            w, w_roll = check_head(name, f)
            fx, ex, sx = load(name, f'dimA_{arm}_f{f}')
            assert (ex == eb).all() and (sx == sb).all(), f'{name} 与原始模型不是同一批题'
            rows.append(fx)
        F[arm] = np.stack(rows)
        print(f'   {arm:8s} 展开模仿项逐维权重 {w}')

    by = lambda f, k: (f < k).astype(float)
    wait = lambda f: np.minimum(f + 1, BUDGET).astype(float)
    gain = lambda arm, k: ci(by(F[arm], k).mean(0) - by(fb, k))
    diff = lambda a, b, k: ci((by(F[a], k) - by(F[b], k)).mean(0))
    lost = {arm: int((wb[None] & ~(F[arm] < BUDGET)).sum()) for arm in ARMS}
    gained = {arm: int((~wb[None] & (F[arm] < BUDGET)).sum()) for arm in ARMS}

    print(f'\n三、相对原始模型（原始: 到第 50 步 {100 * wb.mean():.1f}%，到第 20 步 {100 * by(fb, 20).mean():.1f}%，到第 15 步 {100 * by(fb, 15).mean():.1f}%）')
    print('   臂        丢局/多出的局（合计）   到第 50 步            到第 20 步            到第 15 步            到第 25 步            平均提前（步）')
    g20 = {}
    for arm in ARMS:
        g20[arm] = gain(arm, 20)
        early = ci((wait(fb)[None] - wait(F[arm])).mean(0))
        print(f'   {arm:8s} {lost[arm]:4d} / {gained[arm]:<4d}             {show(gain(arm, BUDGET)):20s}  {show(g20[arm]):20s}  {show(gain(arm, 15)):20s}  {show(gain(arm, 25)):20s}  '
              f'{early[0] / 100:+.2f} [{early[1] / 100:+.2f}, {early[2] / 100:+.2f}]')
    print('   每个微调种子单独（丢局数；到第 20 步的增量）:')
    for arm in ARMS:
        cells = [f'f{f}: {int((wb & ~(F[arm][i] < BUDGET)).sum())} 局, {100 * (by(F[arm][i], 20) - by(fb, 20)).mean():+.1f}' for i, f in enumerate(seeds)]
        print(f'   {arm:8s} ' + '；'.join(cells))

    inside = np.zeros(n, bool)
    for a, b in WINDOWS:
        inside |= (sb >= a) & (sb <= b)
    print(f'   丢局的起点是否落在窗口（第 7–10 步、第 96–100 步）内；窗口内共 {int(inside.sum())} 局，窗口外 {int((~inside).sum())} 局:')
    for arm in ARMS:
        l = wb[None] & ~(F[arm] < BUDGET)
        print(f'   {arm:8s} 窗口内 {int(l[:, inside].sum())} 局次，窗口外 {int(l[:, ~inside].sum())} 局次')

    print('\n四、判定（读法见 protocol.md）')
    m50 = gain('main', BUDGET)
    print(f'   前提检查: main 减原始到第 50 步 {show(m50)} → ' + ('这批题目上主方案确实丢局' if m50[2] < 0 else '区间上沿不小于 0，“不丢局”这一半无从检验'))
    print(f'             uniform 合计丢 {lost["uniform"]} 局')

    def p1(arm):
        return '通过' if lost[arm] <= 2 * n_seeds else ('不通过' if lost[arm] >= 8 * n_seeds else '不清楚')

    def p2(arm):
        d = diff(arm, 'uniform', 20)
        mid = (g20['main'][0] + g20['uniform'][0]) / 2
        verdict = '通过' if (d[1] > 0 and g20[arm][0] >= mid) else ('不通过' if g20[arm][0] <= g20['uniform'][0] else '不清楚')
        return verdict, d, mid

    for arm, label in (('rule', '主要判定（rule）'), ('mirror', 'S3 对照（mirror）')):
        v2, d, mid = p2(arm)
        print(f'   {label}: P1 不丢局 = {p1(arm)}（合计丢 {lost[arm]} 局；通过门槛 ≤ {2 * n_seeds}，不通过门槛 ≥ {8 * n_seeds}）')
        print(f'   {" " * len(label)}  P2 保住提前量 = {v2}（{arm} 减 uniform 到第 20 步 {show(d)}；g({arm}) = {g20[arm][0]:+.1f}，中点 {mid:+.1f}，g(main) = {g20["main"][0]:+.1f}，g(uniform) = {g20["uniform"][0]:+.1f}）')

    def duel(a, b):
        d50, d20 = diff(a, b, BUDGET), diff(a, b, 20)
        if (d50[1] > 0 and d20[2] >= 0) or (d20[1] > 0 and d50[2] >= 0):
            verdict = f'{a} 胜'
        elif (d50[2] < 0 and d20[1] <= 0) or (d20[2] < 0 and d50[1] <= 0):
            verdict = f'{b} 胜'
        else:
            verdict = '打平'
        return verdict, d50, d20

    for name, other in (('S1 对手工规则', 'hand'), ('S2 对数据判据', 'dataw')):
        verdict, d50, d20 = duel('rule', other)
        print(f'   {name}: {verdict}（rule 减 {other}: 到第 50 步 {show(d50)}，到第 20 步 {show(d20)}；丢局 {lost["rule"]} 对 {lost[other]}）')
    print('   其余成对比较（只作描述）:')
    for a, b in (('rule', 'main'), ('rule', 'mirror'), ('hand', 'uniform'), ('dataw', 'uniform'), ('hand', 'main')):
        print(f'     {a} 减 {b}: 到第 50 步 {show(diff(a, b, BUDGET))}，到第 20 步 {show(diff(a, b, 20))}')
    if n_seeds < 3:
        print('\n   注意: 微调种子不齐，以上只是中间读数，结论以三个种子齐全时为准。')


if __name__ == '__main__':
    main()
