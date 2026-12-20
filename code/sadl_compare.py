"""SADL 版 INTACT 上的重复检验：结果汇总。

约定见 protocol_confirm.md“SADL 版 INTACT 上的重复检验”。这里只照约定计算：
两道关（复现发布成绩；微调只改了动作头），主检验（确认集，三个底座合并，两遍），其余为描述性。

只依赖 numpy 和 h5py。读 data/runs/<标签>/s<种子>/evaluation.txt.json 和 trace.npz。
"""
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
RUNS = DATA / 'runs'
BASES = (3072, 3073, 3074)
PUBLISHED_SEEDS, CONFIRM = (0, 1, 42), tuple(range(200, 210))
PUBLISHED = {'direct': {3072: 256, 3073: 254, 3074: 256}, 'guarded_a': {3072: 270, 3073: 269, 3074: 269}}  # SADL RESULTS.md，单任务，每个 300 局
WORLD_SHA = '39318b81ed151d8556d8540f460a63eedaed0ce4b2211ce0af9f8200e7d83bde'
N_BOOT = 10000
base_tag = lambda b, suffix='': f'sadl_base_s{b}{suffix}'
head_tag = lambda b, suffix='': f'sadlft_s{b}{suffix}'


def load(tag, seed, planner='direct'):
    """一次评测的逐局成败、题目和轨迹；同时核对它确实按约定的规程跑的。"""
    work = RUNS / tag / f's{seed}'
    path = work / 'evaluation.txt.json'
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    wins = np.asarray([bool(x) for x in r['metrics']['episode_successes']])
    trace = np.load(work / 'trace.npz')
    calls = r['solver_trace']['get_cost_calls']
    checks = {
        '规程': r['rule'] == 'lewm-goal25-budget50' and r['goal_offset_steps'] == 25 and r['eval_budget'] == 50,
        '规划设置': (r['horizon'], r['receding_horizon'], r['action_block'], r['solver_batch_size']) == (5, 5, 5, 1),
        '动作历史': r['history_spec'] == {'n_blocks': 1, 'block_size': 5} and r['action_history_protocol']['mode'] == 'expert_continuation',
        '局数与种子': r['num_eval'] == 100 and len(wins) == 100 and r['seed'] == seed,
        '评测库': r['process']['world_py_sha256'] == WORLD_SHA,
        '模型代码': any(k.endswith('sadl-code/src/model/shared_model.py') for k in r['imported_sources']),
        '搜索': (calls == 0 and r['num_samples'] in (None, 300)) if planner == 'direct' else (calls > 0 and (r['num_samples'], r['n_steps'], r['topk']) == (128, 3, 16)),
        '轨迹': (trace['terminated'].any(0) == wins).all(),
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f'{path} 的记录与约定不符: {bad}')
    return {'wins': wins, 'episodes': np.asarray(r['eval_episodes']), 'starts': np.asarray(r['eval_start_steps']), 'trace': trace, 'policy': r['policy']}


def stack(tag_of, seeds, planner='direct', key='wins'):
    """[底座, 局] 的成败矩阵；任何一份缺失则返回 None。"""
    rows = []
    for b in BASES:
        parts = [load(tag_of(b), s, planner) for s in seeds]
        if any(p is None for p in parts):
            return None
        rows.append(np.concatenate([split(p['trace'])[key] if key != 'wins' else p['wins'] for p in parts]))
    return np.stack(rows)


def split(t):
    """官方判定之外，两个更宽的判定：只看 T 块（20 像素 / 20 度）、只看推杆（20 像素）。只看到官方判定首次成功为止。"""
    state, goal, term = t['state'], t['goal_state'], t['terminated']
    block = np.linalg.norm(state[:, :, 2:4] - goal[None, :, 2:4], axis=-1)
    pusher = np.linalg.norm(state[:, :, 0:2] - goal[None, :, 0:2], axis=-1)
    joint = np.linalg.norm(state[:, :, 0:4] - goal[None, :, 0:4], axis=-1)
    angle = np.abs(state[:, :, 4] - goal[None, :, 4])
    angle = np.degrees(np.minimum(angle, 2 * np.pi - angle))
    first = np.where(term.any(0), term.argmax(0), term.shape[0])
    valid = np.arange(term.shape[0])[:, None] <= first[None, :]
    if not ((((joint < 20) & (angle < 20) & valid).any(0)) == term.any(0)).all():
        raise SystemExit('从轨迹重算的官方判定与记录不一致')
    return {'block': ((block < 20) & (angle < 20) & valid).any(0), 'pusher': ((pusher < 20) & valid).any(0)}


def interval(a, b, rng):
    d = (b.astype(float) - a.astype(float)).mean(0)
    means = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def line(label, a, b, rng):
    if a is None or b is None:
        print(f'  {label:<26} 结果不全')
        return None
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    d, lo, hi = interval(a, b, rng)
    print(f'  {label:<26} {100 * a.mean():5.1f} → {100 * b.mean():5.1f}   差 {d:+5.2f} [{lo:+5.2f}, {hi:+5.2f}]   '
          f'由败转胜 {int((~a & b).sum()):3d}，由胜转败 {int((a & ~b).sum()):3d}   （{a.shape[0]} × {a.shape[1]} 局）')
    return d, lo, hi


def verdict(result):
    if result is None:
        return None
    return '提升在 SADL 版上重现' if result[1] > 0 else '变差' if result[2] < 0 else '分辨不出差别'


def held_out(log):
    """这个动作头微调时排除的示范：评测种子抽到的，加上按编号列出的。"""
    with h5py.File(DATA / 'datasets' / 'pusht_expert_train.h5', 'r') as f:
        step, episode, lengths = f['step_idx'][:], f['episode_idx' if 'episode_idx' in f else 'ep_idx'][:], f['ep_len'][:].astype(np.int64)
    held = set(log['holdout_episode_ids'])
    for seed in log['args']['holdout_seeds']:
        g = np.random.default_rng(seed)
        valid = np.nonzero(step <= lengths[episode] - 25 - 1)[0]
        held.update(episode[np.sort(valid[g.choice(len(valid) - 1, size=100, replace=False)])].tolist())
    return held


def main():
    rng = np.random.default_rng(0)
    for planner, suffix, title in (('direct', '', '== 第一关：本机复现 SADL 公布的原始成绩（不搜索；评测种子 0、1、42，各 100 局）=='),
                                   ('guarded_a', '_ga', '\n== 事后补的环境核对：带搜索的发布成绩（同样的 300 局；不属于预先约定的两道关）==')):
        print(title)
        for b in BASES:
            parts = [load(base_tag(b, suffix), s, planner) for s in PUBLISHED_SEEDS]
            if any(p is None for p in parts):
                print(f'  底座 {b}: 还没有跑')
                continue
            got, want = sum(int(p['wins'].sum()) for p in parts), PUBLISHED[planner][b]
            print(f'  底座 {b}: 本机 {got} / 300，公布 {want} / 300，相差 {got - want:+d} 局' + (' → ' + ('通过' if abs(got - want) <= 9 else '未通过') if planner == 'direct' else ''))

    print('\n== 第二关：微调只改了动作头；被评测的动作头没有见过评测用的示范 ==')
    for b in BASES:
        path = DATA / 'checkpoints' / f'{head_tag(b)}_u2000' / 'train_log.json'
        if not path.is_file():
            print(f'  底座 {b}: 还没有微调')
            continue
        log = json.loads(path.read_text())
        a = log['args']
        held = held_out(log)
        used = set()
        for seeds in (PUBLISHED_SEEDS, CONFIRM):
            for s in seeds:
                r = load(head_tag(b), s)
                if r is not None:
                    used.update(r['episodes'].tolist())
                    if r['policy'] != f'{head_tag(b)}_u2000/weights_epoch_1.pt':
                        raise SystemExit('评测的不是这个动作头')
        print(f'  底座 {b}: 原生 {a["w_native"]:g}、终点 {a["w_plan"]:g}、模仿 {a["w_roll"]:g}，{a["updates"]} 步，批 {a["batch"]}，学习率 {a["lr"]:g}，微调种子 {a["seed"]}；'
              f'只训练 {log["trained_parameters"]}，有变化的张量 {log["changed_tensors"]} 个；'
              f'评测用到的 {len(used)} 条示范中没有被排除的有 {len(used - held)} 条')
        if used - held or (a['w_native'], a['w_plan'], a['w_roll'], a['updates'], a['batch'], a['lr'], a['seed']) != (1.0, 1.0, 0.0, 2000, 256, 1e-4, 0):
            raise SystemExit('微调设置或排除名单与约定不符')

    results = {}
    for name, suffix in (('第一遍', ''), ('第二遍', '_r2')):
        print(f'\n== 主检验：确认集（评测种子 200 到 209），不搜索，{name} ==')
        base, head = stack(lambda b: base_tag(b, suffix), CONFIRM), stack(lambda b: head_tag(b, suffix), CONFIRM)
        results[name] = line('三个底座合并', base, head, rng)
        if results[name]:
            print(f'  判定：{verdict(results[name])}')
            for i, b in enumerate(BASES):
                line(f'  底座训练种子 {b}', base[i], head[i], rng)
    if all(results.values()):
        final = verdict(results['第一遍']) if verdict(results['第一遍']) == verdict(results['第二遍']) else '分辨不出差别（两遍判定不同）'
        print(f'\n  ** 最终判定：{final} **')
        for label, tag_of in (('原始模型', base_tag), ('微调后', head_tag)):
            a, b = stack(tag_of, CONFIRM), stack(lambda x: tag_of(x, '_r2'), CONFIRM)
            print(f'  {label}两遍之间逐局不一致: {int((a != b).sum())} / {a.size}（{100 * (a != b).mean():.2f}%）')

    print('\n== 描述性：SADL 公布成绩用的那一组（评测种子 0、1、42）==')
    line('三个底座合并', stack(base_tag, PUBLISHED_SEEDS), stack(head_tag, PUBLISHED_SEEDS), rng)

    print('\n== 描述性：把官方判定拆开看（确认集，第一遍）==')
    for key, label in (('wins', '官方判定（推杆和 T 块一起算）'), ('block', '只看 T 块（20 像素 / 20 度）'), ('pusher', '只看推杆（20 像素）')):
        line(label, stack(base_tag, CONFIRM, key=key), stack(head_tag, CONFIRM, key=key), rng)

    print('\n== 描述性：与带搜索比较（确认集；带搜索的只跑一遍）==')
    cells = {'原始不搜索': stack(base_tag, CONFIRM), '微调不搜索': stack(head_tag, CONFIRM),
             '原始加搜索': stack(lambda b: base_tag(b, '_ga'), CONFIRM, 'guarded_a'), '微调加搜索': stack(lambda b: head_tag(b, '_ga'), CONFIRM, 'guarded_a')}
    print('  四个格子: ' + '，'.join(f'{k} {100 * v.mean():.1f}' if v is not None else f'{k} 缺' for k, v in cells.items()))
    line('原始：加搜索对不搜索', cells['原始不搜索'], cells['原始加搜索'], rng)
    line('微调不搜索 对 原始加搜索', cells['原始加搜索'], cells['微调不搜索'], rng)
    line('微调加搜索 对 原始加搜索', cells['原始加搜索'], cells['微调加搜索'], rng)
    for key, label in (('block', '只看 T 块'), ('pusher', '只看推杆')):
        line(f'{label}：原始加搜索对不搜索', stack(base_tag, CONFIRM, key=key), stack(lambda b: base_tag(b, '_ga'), CONFIRM, 'guarded_a', key), rng)

    print('\n== 每个评测种子的成功局数（原始 / 微调后，不搜索，第一遍）==')
    for b in BASES:
        cols = []
        for s in PUBLISHED_SEEDS + CONFIRM:
            x, y = load(base_tag(b), s), load(head_tag(b), s)
            cols.append(f'{s}: ' + ('缺' if x is None or y is None else f'{int(x["wins"].sum())}/{int(y["wins"].sum())}'))
        print(f'  底座 {b}: ' + '  '.join(cols))

    digest = hashlib.sha256()
    files = sorted(RUNS.glob('sadl*/s*/evaluation.txt.json'))
    for path in files:
        digest.update(json.dumps(json.loads(path.read_text())['metrics']['episode_successes']).encode())
    print(f'\n所有 SADL 评测逐局成败合并后的校验和: {digest.hexdigest()[:16]}（{len(files)} 份结果）')


if __name__ == '__main__':
    main()
