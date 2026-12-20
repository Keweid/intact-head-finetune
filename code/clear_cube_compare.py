"""CLEAR-LeWM v0.8 评测下 Cube 的结果汇总。

约定见 protocol_confirm.md“CLEAR-LeWM v0.8 评测下的 Cube”。这里只照约定计算：
1. 原设置减原始模型：下降是否重现；
2. 改进设置减原始模型：是否没有下降；
3. 丢掉的局是否集中在论文里固定的两段起始步（7 到 10、96 到 100）。
两档分别给出，按题配对，以题为单位重抽 10,000 次取 95% 区间。其余各项是描述性的。

只依赖 numpy。读 data/runs/clear/<标签>/cube-<档>-seed<种子>.json 和题目清单。
"""
import hashlib
import json
import os
from math import comb
from pathlib import Path

import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
CLEAR = Path(os.environ.get('CLEAR_ROOT', DATA / 'downloads' / 'clear-lewm-v0.8'))
RUNS = DATA / 'runs' / 'clear'
CLEAR_COMMIT = 'ea27f4d6f469242e451ad30c93958fabdc45d129'
LEVELS = ('moderate', 'strict')
CANON, EXTRA = (0, 1, 42), tuple(range(200, 210))
SEEDS = CANON + EXTRA
CRITERION = {'moderate': (0.04, None, False, 1), 'strict': (0.03, 15, True, 3)}
WINDOWS = ((7, 10), (96, 100))
BASE, MAIN, ROLL = 'cube_base', 'cubeclear_main', 'cubeclear_roll'
N_BOOT = 10000


def manifest_path(level, seed):
    root = CLEAR / 'manifests' / 'v0.8' / 'cube' if seed in CANON else DATA / 'clear_manifests' / 'cube'
    return root / f'{level}-seed{seed}-n100.json'


def result(tag, level, seed):
    path = RUNS / tag / f'cube-{level}-seed{seed}.json'
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    c = r['criterion']
    got = (c['cube_position_threshold_m'], c['cube_orientation_threshold_deg'], c['cube_symmetry_aware'], c['sustained_steps'])
    checks = {
        '评测版本': r['benchmark_version'] == 'v0.8',
        '任务与档位': r['task'] == 'cube' and r['protocol']['name'] == level and got == CRITERION[level],
        '清单': r['manifest_sha256'] == hashlib.sha256(manifest_path(level, seed).read_bytes()).hexdigest(),
        '清单种子': r['policy_seed'] == seed and len(r['episode_successes']) == 100,
        '评测库未改动': r['runtime']['modified_stable_worldmodel_allowed'] is False,
        '线程数': r['runtime']['cpu_threads'] == 1,
    }
    if r['policy'] != 'random':
        audit = r['checkpoint']['state_dict_audit']
        checks['CLEAR 协议与代码提交'] = r['evaluation_protocol'] == 'clear-lewm-v0.8' and r['clear_lewm_source']['commit'] == CLEAR_COMMIT
        checks['检查点逐项核对'] = audit['strict_required'] and not audit['missing_keys'] and not audit['unexpected_keys']
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f'{path} 的记录与约定不符: {bad}')
    return r


def outcomes(tag, level, seeds=SEEDS):
    rows = [result(tag, level, s) for s in seeds]
    if any(r is None for r in rows):
        return None
    return np.concatenate([np.asarray(r['episode_successes'], dtype=bool) for r in rows])


def start_steps(level, seeds=SEEDS):
    return np.concatenate([[p['start_step'] for p in json.loads(manifest_path(level, s).read_text())['pairs']] for s in seeds])


def interval(diff, rng):
    n = len(diff)
    means = diff[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    return 100 * diff.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def line(label, a, b, rng):
    if len(a) == 0:
        print(f'  {label:<30} 没有题目')
        return None
    d, lo, hi = interval(b.astype(float) - a.astype(float), rng)
    print(f'  {label:<30} {100 * a.mean():5.1f} → {100 * b.mean():5.1f}   差 {d:+5.2f} [{lo:+5.2f}, {hi:+5.2f}]   '
          f'由败转胜 {int((~a & b).sum()):3d}，由胜转败 {int((a & ~b).sum()):3d}   （{len(a)} 局）')
    return d, lo, hi


def fisher(a, b, c, d):
    """2×2 表 [[a, b], [c, d]] 的双侧 Fisher 精确检验。"""
    row, col, n = a + b, a + c, a + b + c + d
    prob = lambda x: comb(col, x) * comb(n - col, row - x) / comb(n, row)
    observed = prob(a)
    return sum(prob(x) for x in range(max(0, row - (n - col)), min(row, col) + 1) if prob(x) <= observed * (1 + 1e-9))


def report(level, suffix='', seeds=SEEDS, verbose=True):
    rng = np.random.default_rng(0)
    base, main, roll = (outcomes(t + suffix, level, seeds) for t in (BASE, MAIN, ROLL))
    if base is None or main is None or roll is None:
        print('  结果不全，跳过')
        return None
    q1 = line('1. 原设置对原始模型', base, main, rng)
    print('     判定：' + ('下降在该档下重现' if q1[2] < 0 else '在该档下是提升' if q1[1] > 0 else '未重现'))
    q2 = line('2. 改进设置对原始模型', base, roll, rng)
    print('     判定：' + ('下降仍在' if q2[2] < 0 else '没有下降'))
    steps = start_steps(level, seeds)
    inside = np.zeros(len(steps), dtype=bool)
    for lo, hi in WINDOWS:
        inside |= (steps >= lo) & (steps <= hi)
    lost = base & ~main
    a, b = int((lost & inside).sum()), int((base & ~lost & inside).sum())
    c, d = int((lost & ~inside).sum()), int((base & ~lost & ~inside).sum())
    print(f'  3. 原始模型做对的题里，原设置做错的: 窗口内 {a} / {a + b}，窗口外 {c} / {c + d}（窗口内共 {int(inside.sum())} 题）')
    if q1[2] >= 0 and lost.sum() < 5:
        print('     判定：无法检验（下降未重现且丢掉的局少于 5 局）')
    else:
        p = fisher(a, b, c, d)
        higher = (a + b) > 0 and (c + d) > 0 and a / (a + b) > c / (c + d)
        print(f'     Fisher 精确检验双侧 p = {p:.2g}；判定：' + ('集中现象在该档下重现' if higher and p < 0.05 else '未重现'))
    if verbose:
        line('   改进设置对原设置', main, roll, rng)
        line('   窗口内：原设置对原始模型', base[inside], main[inside], rng)
        line('   窗口外：原设置对原始模型', base[~inside], main[~inside], rng)
        line('   窗口内：改进设置对原始模型', base[inside], roll[inside], rng)
        lost_steps = sorted(steps[lost].tolist())
        print(f'   原设置丢掉的 {len(lost_steps)} 局的起始步: {lost_steps}')
        gained_steps = sorted(steps[~base & main].tolist())
        print(f'   原设置多做对的 {len(gained_steps)} 局的起始步: {gained_steps}')
    return base, main, roll


def main():
    print('== 本机环境核对：随机策略对 CLEAR 仓库的参考结果 ==')
    for level in LEVELS:
        for seed in CANON:
            mine = result('cube_random', level, seed)
            ref = json.loads((CLEAR / 'results' / 'v0.5' / f'cube-{level}-random-seed{seed}-n100.json').read_text())
            if mine is None:
                print(f'  {level} 种子 {seed}: 还没有跑')
                continue
            a, b = np.asarray(ref['episode_successes'], dtype=bool), np.asarray(mine['episode_successes'], dtype=bool)
            print(f'  {level} 种子 {seed}: 参考 {int(a.sum())}，本机 {int(b.sum())}，逐局一致 {int((a == b).sum())} / 100，'
                  f'清单相同 {ref["manifest_sha256"] == mine["manifest_sha256"]}')

    print('\n== 被评测的动作头没有见过题目所在的示范 ==')
    listed = json.loads((DATA / 'clear_manifests' / 'cube' / 'holdout_episodes.json').read_text())['episodes']
    for name in (MAIN, ROLL):
        log_path = DATA / 'checkpoints' / f'{name}_u2000' / 'train_log.json'
        if not log_path.is_file():
            print(f'  {name}: 还没有微调')
            continue
        log = json.loads(log_path.read_text())
        missing = set(listed) - set(log['holdout_episode_ids'])
        a = log['args']
        print(f'  {name}: 原生 {a["w_native"]:g}、终点 {a["w_plan"]:g}、模仿 {a["w_roll"]:g}，{a["updates"]} 步，微调种子 {a["seed"]}；'
              f'清单用到的 {len(listed)} 条示范中未排除的有 {len(missing)} 条；另排除 {len(a["holdout_seeds"])} 个官方评测种子抽到的示范')
        if missing:
            raise SystemExit('有题目所在的示范进了微调数据')

    first = {}
    for level in LEVELS:
        print(f'\n== {level} 档，全部 1,300 题（第一遍）==')
        first[level] = report(level)
        print(f'  -- 只用官方清单 300 题（描述性）--')
        report(level, seeds=CANON, verbose=False)

    print('\n== 运行间噪声：第二遍 ==')
    for level in LEVELS:
        for label, tag in (('原始模型', BASE), ('原设置', MAIN), ('改进设置', ROLL)):
            for name, seeds in (('官方清单', CANON), ('全部清单', SEEDS)):
                a, b = outcomes(tag, level, seeds), outcomes(tag + '_r2', level, seeds)
                if a is not None and b is not None:
                    flips = int((a != b).sum())
                    print(f'  {level} {label}，{name}: 两遍逐题不一致 {flips} / {len(a)}（{100 * flips / len(a):.2f}%），成功率 {100 * a.mean():.1f} 对 {100 * b.mean():.1f}')
    for level in LEVELS:
        if all(outcomes(t + '_r2', level) is not None for t in (BASE, MAIN, ROLL)):
            print(f'\n== {level} 档，全部 1,300 题（第二遍）==')
            report(level, '_r2', verbose=False)

    print('\n== 每份清单的成功率（原始 / 原设置 / 改进设置）==')
    for level in LEVELS:
        cols = []
        for seed in SEEDS:
            rows = [outcomes(t, level, (seed,)) for t in (BASE, MAIN, ROLL)]
            cols.append(f'{seed}: 缺' if any(r is None for r in rows) else f'{seed}: ' + '/'.join(f'{100 * r.mean():.0f}' for r in rows))
        print(f'  {level}: ' + '  '.join(cols))

    digest = hashlib.sha256()
    files = sorted(RUNS.glob('*/cube-*.json'))
    for path in files:
        digest.update(json.dumps(json.loads(path.read_text())['episode_successes']).encode())
    print(f'\n所有 Cube 的 CLEAR 结果逐题成败合并后的校验和: {digest.hexdigest()[:16]}（{len(files)} 份结果）')


if __name__ == '__main__':
    main()
