"""CLEAR-LeWM v0.8 评测下 PushT 的结果汇总。

约定见 protocol_confirm.md“CLEAR-LeWM v0.8 评测下的 PushT”及其补充。这里只照约定计算，不做任何挑选：
主检验是新微调的动作头与原始模型在不搜索时的成功率之差，moderate、strict 两档分别给出，三个底座、13 份清单合并，
以题为单位重抽 10,000 次取 95% 区间。其余各项都是描述性的。

只依赖 numpy。读 data/runs/clear/<标签>/ 下的结果和轨迹，以及官方评测下的 data/runs/<标签>/trace_s<种子>.npz。
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
RUNS = DATA / 'runs'
CLEAR_COMMIT = 'ea27f4d6f469242e451ad30c93958fabdc45d129'
LEVELS = ('moderate', 'strict')
CANON, EXTRA = (0, 1, 42), tuple(range(200, 210))
SEEDS = CANON + EXTRA
BASES = (0, 42, 3072)
PAPER = {0: 'ft_fixed', 42: 'ft_s42', 3072: 'ft_s3072'}
CRITERION = {'moderate': (20, 20, False, 1), 'strict': (10, 10, True, 3)}
OFFICIAL_BASE = {0: 'base_rh5', 42: 'base_s42', 3072: 'base_s3072'}
N_BOOT = 10000


def result(tag, level, seed):
    path = RUNS / 'clear' / tag / f'pusht-{level}-seed{seed}.json'
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    c = r['criterion']
    got = (c['pusht_position_threshold'], c['pusht_angle_threshold_deg'], c['pusht_block_only'], c['sustained_steps'])
    checks = {
        '评测版本': r['benchmark_version'] == 'v0.8' and r['evaluation_protocol'] == 'clear-lewm-v0.8',
        'CLEAR 代码提交': r['clear_lewm_source']['commit'] == CLEAR_COMMIT,
        '档位': r['protocol']['name'] == level and got == CRITERION[level],
        '清单种子': r['policy_seed'] == seed and len(r['episode_successes']) == 100,
        '评测库未改动': r['runtime']['modified_stable_worldmodel_allowed'] is False,
        '线程数': r['runtime']['cpu_threads'] == 1,
        '检查点逐项核对': r['checkpoint']['state_dict_audit']['strict_required'] and not r['checkpoint']['state_dict_audit']['missing_keys']
        and not r['checkpoint']['state_dict_audit']['unexpected_keys'],
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f'{path} 的记录与约定不符: {bad}')
    return r


def outcomes(tag, level, seeds=SEEDS):
    """一个标签在一档上的逐题成败，按清单种子顺序拼接；有任何一份缺失就返回 None。"""
    rows = [result(tag, level, s) for s in seeds]
    if any(r is None for r in rows):
        return None
    return np.concatenate([np.asarray(r['episode_successes'], dtype=bool) for r in rows])


def interval(diff, rng):
    """diff: 每题的差值（已对底座取平均）。以题为单位重抽。"""
    n = len(diff)
    means = diff[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    return 100 * diff.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def line(label, a, b, rng):
    """a, b: 形状 (底座数, 题数) 的成败。输出 b 相对 a 的配对差值。"""
    d, lo, hi = interval((b.astype(float) - a.astype(float)).mean(axis=0), rng)
    gained, lost = int((~a & b).sum()), int((a & ~b).sum())
    print(f'  {label:<34} {100 * a.mean():5.1f} → {100 * b.mean():5.1f}   差 {d:+5.2f} [{lo:+5.2f}, {hi:+5.2f}]   '
          f'由败转胜 {gained:3d}，由胜转败 {lost:3d}   （{a.shape[0]} × {a.shape[1]} 局）')
    return d, lo, hi


def stack(tags, level, seeds=SEEDS):
    rows = [outcomes(t, level, seeds) for t in tags]
    return None if any(r is None for r in rows) else np.stack(rows)


def verdict(lo, hi):
    return '提升在该档下成立' if lo > 0 else '在该档下变差' if hi < 0 else '分辨不出差别'


def primary(level, suffix=''):
    rng = np.random.default_rng(0)
    base = stack([f'base_s{b}{suffix}' for b in BASES], level)
    head = stack([f'clear_s{b}{suffix}' for b in BASES], level)
    if base is None or head is None:
        print('  结果不全，跳过')
        return None
    d, lo, hi = line('三个底座合并，全部 1,300 题', base, head, rng)
    print(f'  判定：{verdict(lo, hi)}')
    canon, extra = slice(0, 100 * len(CANON)), slice(100 * len(CANON), None)
    line('  其中官方清单 300 题', base[:, canon], head[:, canon], rng)
    line('  其中额外清单 1,000 题', base[:, extra], head[:, extra], rng)
    for i, b in enumerate(BASES):
        line(f'  底座训练种子 {b}', base[i:i + 1], head[i:i + 1], rng)
    return base, head


def strict_detail(tag, level='strict'):
    """从轨迹重算严格档的判定，并给出失败局在预算结束时差在哪里。"""
    pos_tol, ang_tol, block_only, hold = CRITERION[level]
    fails = {'位置和角度都到过容差内但没保持住 3 步': 0, '只差位置': 0, '只差角度': 0, '位置和角度都差': 0}
    agree = total = 0
    for seed in SEEDS:
        path = RUNS / 'clear' / tag / f'trace-{level}-s{seed}.npz'
        r = result(tag, level, seed)
        if r is None or not path.is_file():
            return None
        t = np.load(path)
        state, goal = t['state'], t['goal_state']
        sl = slice(2, 4) if block_only else slice(0, 4)
        pos = np.linalg.norm(state[:, :, sl] - goal[None, :, sl], axis=-1)
        ang = np.abs(state[:, :, 4] - goal[None, :, 4])
        ang = np.degrees(np.minimum(ang, 2 * np.pi - ang))
        inside = (pos < pos_tol) & (ang < ang_tol)
        run = np.zeros(inside.shape[1], dtype=int)
        hit = np.zeros(inside.shape[1], dtype=bool)
        for step in range(inside.shape[0]):
            run = np.where(inside[step], run + 1, 0)
            hit |= run >= hold
            # 一旦判成功，环境会被重置，之后的状态与这道题无关；重算时只看到首次成功为止
            inside[step + 1:, hit] = False
        success = np.asarray(r['episode_successes'], dtype=bool)
        agree += int((hit == success).sum())
        total += len(success)
        for e in np.nonzero(~success)[0]:
            if inside[:, e].any():
                fails['位置和角度都到过容差内但没保持住 3 步'] += 1
            elif pos[-1, e] >= pos_tol and ang[-1, e] >= ang_tol:
                fails['位置和角度都差'] += 1
            elif pos[-1, e] >= pos_tol:
                fails['只差位置'] += 1
            else:
                fails['只差角度'] += 1
    return agree, total, fails


def official_outcomes(tag, seeds=EXTRA):
    rows = []
    for s in seeds:
        path = RUNS / tag / f'trace_s{s}.npz'
        if not path.is_file():
            return None
        rows.append(np.load(path)['terminated'].any(axis=0))
    return np.concatenate(rows)


def main():
    listed = json.loads((DATA / 'clear_manifests' / 'pusht' / 'holdout_episodes.json').read_text())
    print('== 被评测的动作头没有见过题目所在的示范 ==')
    for name in [f'clear_s{b}' for b in BASES] + ['clearroll_s0']:
        log_path = DATA / 'checkpoints' / f'{name}_u2000' / 'train_log.json'
        if not log_path.is_file():
            print(f'  {name}: 还没有微调')
            continue
        log = json.loads(log_path.read_text())
        missing = set(listed['episodes']) - set(log['holdout_episode_ids'])
        a = log['args']
        print(f'  {name}: 底座 {a["base"]}，原生 {a["w_native"]:g}、终点 {a["w_plan"]:g}、模仿 {a["w_roll"]:g}，{a["updates"]} 步，微调种子 {a["seed"]}；'
              f'按编号排除 {len(log["holdout_episode_ids"])} 条示范，清单用到的 {len(listed["episodes"])} 条中未排除的有 {len(missing)} 条；'
              f'另排除 {len(a["holdout_seeds"])} 个官方评测种子抽到的示范')
        if missing:
            raise SystemExit('有题目所在的示范进了微调数据')
    for b in BASES:
        ids = set(json.loads((DATA / 'checkpoints' / f'{PAPER[b]}_u2000' / 'train_log.json').read_text()).get('holdout_episode_ids', []))
        print(f'  论文里的 {PAPER[b]}: 清单用到的 {len(listed["episodes"])} 条示范中，按编号排除了 {len(ids & set(listed["episodes"]))} 条（它只排除了官方抽样用到的示范）')

    kept = {}
    for level in LEVELS:
        print(f'\n== 主检验，{level} 档：新微调的动作头对原始模型，不搜索 ==')
        kept[level] = primary(level)
    for level in LEVELS:
        print(f'\n== 第二遍（同样的配置原样重跑），{level} 档 ==')
        second = primary(level, '_r2')
        if kept[level] is not None and second is not None:
            for label, first, again in (('原始模型', kept[level][0], second[0]), ('新动作头', kept[level][1], second[1])):
                flips = int((first != again).sum())
                print(f'  {label}两遍之间逐题不一致: {flips} / {first.size}（{100 * flips / first.size:.1f}%），成功率 {100 * first.mean():.1f} 对 {100 * again.mean():.1f}')

    rng = np.random.default_rng(1)
    for level in LEVELS:
        print(f'\n== 描述性比较，{level} 档 ==')
        base0, roll = stack(['base_s0'], level), stack(['clearroll_s0'], level)
        if base0 is not None and roll is not None:
            line('改进设置（底座种子 0）对原始模型', base0, roll, rng)
            head0 = stack(['clear_s0'], level)
            if head0 is not None:
                line('改进设置对原设置（底座种子 0）', head0, roll, rng)
        cells = {k: stack([f'{k}_s{b}{sfx}' for b in BASES], level) for k, sfx in (('base', ''), ('clear', ''))}
        cells['base_ga'] = stack([f'base_s{b}_ga' for b in BASES], level)
        cells['clear_ga'] = stack([f'clear_s{b}_ga' for b in BASES], level)
        if all(v is not None for v in cells.values()):
            print('  四个格子（三个底座合并）: ' + '，'.join(f'{name} {100 * cells[key].mean():.1f}' for name, key in (
                ('原始不搜索', 'base'), ('微调不搜索', 'clear'), ('原始加搜索', 'base_ga'), ('微调加搜索', 'clear_ga'))))
            line('原始模型：加搜索对不搜索', cells['base'], cells['base_ga'], rng)
            line('微调不搜索 对 原始加搜索', cells['base_ga'], cells['clear'], rng)
            line('微调后：加搜索对不搜索', cells['clear'], cells['clear_ga'], rng)
        paper = stack([f'paper_s{b}' for b in BASES], level)
        if paper is not None and cells['base'] is not None and cells['clear'] is not None:
            line('论文里的动作头对原始模型', cells['base'], paper, rng)
            line('新动作头对论文里的动作头', paper, cells['clear'], rng)

    print('\n== 每份清单的成功率（三个底座平均；原始 / 新动作头，不搜索）==')
    for level in LEVELS:
        cols = []
        for seed in SEEDS:
            a, b = stack([f'base_s{x}' for x in BASES], level, (seed,)), stack([f'clear_s{x}' for x in BASES], level, (seed,))
            cols.append('缺' if a is None or b is None else f'{seed}: {100 * a.mean():.1f}/{100 * b.mean():.1f}')
        print(f'  {level}: ' + '  '.join(cols))

    print('\n== 严格档：从轨迹重算判定，以及失败局差在哪里 ==')
    for label, tags in (('原始模型', [f'base_s{b}' for b in BASES]), ('新动作头', [f'clear_s{b}' for b in BASES])):
        parts = [strict_detail(t) for t in tags]
        if any(p is None for p in parts):
            print(f'  {label}: 结果不全，跳过')
            continue
        agree, total = sum(p[0] for p in parts), sum(p[1] for p in parts)
        fails = {k: sum(p[2][k] for p in parts) for k in parts[0][2]}
        print(f'  {label}: 重算的判定与 CLEAR 记录一致 {agree} / {total}；失败 {sum(fails.values())} 局，其中 ' + '，'.join(f'{k} {v}' for k, v in fails.items()))

    print('\n== 官方评测下的对照（确认集评测种子 200 到 209，1,000 局）==')
    rng = np.random.default_rng(2)
    base = [official_outcomes(OFFICIAL_BASE[b]) for b in BASES]
    head = [official_outcomes(f'clearoff_s{b}') for b in BASES]
    if all(x is not None for x in base + head):
        line('新动作头对原始模型，三个底座合并', np.stack(base), np.stack(head), rng)
        for i, b in enumerate(BASES):
            line(f'  底座训练种子 {b}', base[i][None], head[i][None], rng)
    else:
        print('  新动作头在官方评测下的结果不全，跳过')
    roll = official_outcomes('clearoffroll_s0')
    if roll is not None and base[0] is not None:
        line('改进设置（底座种子 0）对原始模型', base[0][None], roll[None], rng)
    again = official_outcomes('base_retest')
    if again is not None and base[0] is not None:
        flips = int((again != base[0]).sum())
        print(f'  原始模型（底座种子 0）原样重跑一遍: 成功率 {100 * base[0].mean():.1f} 对 {100 * again.mean():.1f}，逐局不一致 {flips} / {again.size}（{100 * flips / again.size:.1f}%）')

    digest = hashlib.sha256()
    for path in sorted((RUNS / 'clear').glob('*/pusht-*.json')):
        digest.update(json.dumps(json.loads(path.read_text())['episode_successes']).encode())
    print(f'\n所有 CLEAR 结果的逐题成败合并后的校验和: {digest.hexdigest()[:16]}（{len(list((RUNS / "clear").glob("*/pusht-*.json")))} 份结果）')


if __name__ == '__main__':
    main()
