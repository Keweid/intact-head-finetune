"""PushT 的事后描述性分析（第三份外部评审之后加的；约定见 protocol_confirm.md 末尾一节）。

全部从已有的逐步轨迹重算，不跑任何模型：
  一、转移表：每一局在微调前后各属于哪一类（官方判定成功 / 失败但 T 块曾到位 / T 块从未到位）；
  二、按截止步数读成功率：到第 k 步为止成功的比例，官方判定和“只看 T 块”各一条；
  三、带搜索与不带搜索时，微调带来的增量之差；
  四、CLEAR 严格档下按截止步数读四种配置；
  五、“展开模仿 R × 终点损失 T”的 2×2：开发题目和确认题目各一份；
  六、确认题目里与开发题目共用示范的局；
  七、第二轮复审（2026-12-20）之后加的读数：按步的增量曲线及其峰值、两种展开损失在第 25 步与第 50 步的差之差、
      严格档下“进入容差一次”与“保持三步”两种计分。
除第五项的确认题目部分有事先写下的判定外，其余都只作描述。

“第 k 步”从 1 数起：轨迹数组下标 i 对应第 i+1 步。区间都是按局配对、以局为单位重抽 10,000 次的 95% 区间；
多个底座共用同一批局时，同一局的几个底座一起重抽。

只依赖 numpy。用法: python posthoc.py [--curves] [--one-decimal]
（--curves 另外打印画图用的逐步数据；--one-decimal 把差值和区间直接保留一位小数，论文里引用的一位小数都取自这种输出，不对两位小数再四舍五入）
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
RUNS = DATA / 'runs'
OFFICIAL, DEV_ONLY, CONFIRM = (0, 1, 42), tuple(range(100, 110)), tuple(range(200, 210))
DEV = OFFICIAL + DEV_ONLY
CLEAR_SEEDS = OFFICIAL + CONFIRM            # CLEAR 的 13 份题目清单沿用这 13 个编号
BUDGET = 50
DIGITS = 1 if '--one-decimal' in sys.argv else 2


def one(path):
    """一份轨迹（100 局）→ 每局的几个量。只看到官方判定首次成功为止，之后环境已重置。"""
    t = np.load(path)
    state, goal, term = t['state'], t['goal_state'], t['terminated']
    steps = term.shape[0]
    first = np.where(term.any(0), term.argmax(0), steps)                 # 判定首次成立的下标；始终不成立记为 steps
    valid = np.arange(steps)[:, None] <= first[None, :]
    out = {'win': term.any(0), 'first': first}
    if state.ndim == 3 and state.shape[-1] >= 5:                         # PushT：状态前 5 维是推杆 xy、T 块 xy、T 块角度
        block = np.linalg.norm(state[:, :, 2:4] - goal[None, :, 2:4], axis=-1)
        pusher = np.linalg.norm(state[:, :, 0:2] - goal[None, :, 0:2], axis=-1)
        angle = np.abs(state[:, :, 4] - goal[None, :, 4])
        angle = np.degrees(np.minimum(angle, 2 * np.pi - angle))
        b_ok, p_ok = (block < 20) & (angle < 20) & valid, (pusher < 20) & valid
        out.update(block=b_ok.any(0), bfirst=np.where(b_ok.any(0), b_ok.argmax(0), steps),
                   pusher=p_ok.any(0), both=(b_ok & p_ok).any(0))
    return out


def group(paths_per_base):
    """[[底座 1 的各份轨迹], [底座 2 的…], …] → {量: 数组(底座数, 局数)}"""
    parts = [[one(p) for p in paths] for paths in paths_per_base]
    return {k: np.stack([np.concatenate([q[k] for q in base]) for base in parts]) for k in parts[0][0]}


def official(tags, seeds=CONFIRM):
    return group([[RUNS / t / f'trace_s{s}.npz' for s in seeds] for t in tags])


def clear(pattern, tier):
    return group([[RUNS / 'clear' / pattern.format(b) / f'trace-{tier}-s{s}.npz' for s in CLEAR_SEEDS] for b in (0, 42, 3072)])


def sadl(pattern):
    return group([[RUNS / pattern.format(b) / f's{s}' / 'trace.npz' for s in CONFIRM] for b in (3072, 3073, 3074)])


def ci(per_episode, scale=100.0, digits=None):
    """per_episode: 每局一个数（多个底座时已对底座取平均）。返回“均值 [下沿, 上沿]”。"""
    d = np.asarray(per_episode, dtype=float)
    digits = DIGITS if digits is None else digits
    means = d[np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f'{scale * d.mean():+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]'


def diff(b, a):
    """两组结果（底座数, 局数）之差，按局给出。"""
    return (b.astype(float) - a.astype(float)).mean(0)


def kind(g):
    """0 = 官方判定成功(J)；1 = 失败但 T 块曾到位(B)；2 = T 块从未到位(F)"""
    return np.where(g['win'], 0, np.where(g['block'], 1, 2))


def transitions(name, a, h):
    ka, kh = kind(a), kind(h)
    m = np.array([[int(((ka == i) & (kh == j)).sum()) for j in range(3)] for i in range(3)])
    gained, lost = m[1, 0] + m[2, 0], m[0, 1] + m[0, 2]
    print(f'  {name}')
    for i, label in enumerate(('J', 'B', 'F')):
        print(f'     微调前 {label}（{m[i].sum():5d} 局）→ 微调后 J {m[i, 0]:5d}  B {m[i, 1]:4d}  F {m[i, 2]:4d}')
    print(f'     由败转胜 {gained} 局，其中微调前属 B（T 块已到位过）的 {m[1, 0]} 局，占 {100 * m[1, 0] / gained:.1f}%；由胜转败 {lost} 局；净增 {gained - lost} 局')
    episodes = a['win'].shape[1]
    draw = np.random.default_rng(0).integers(0, episodes, size=(10000, episodes))
    num, den = ((ka == 1) & (kh == 0)).sum(0), ((ka != 0) & (kh == 0)).sum(0)
    share = num[draw].sum(1) / den[draw].sum(1)
    print(f'       这个比例的 95% 区间 {100 * np.percentile(share, 2.5):.1f}% 到 {100 * np.percentile(share, 97.5):.1f}%（以局为单位重抽）')
    bj = (ka == 1) & (kh == 0)
    pusher, both = a['pusher'][bj], a['both'][bj]
    print(f'       这 {int(bj.sum())} 局微调前的轨迹里：推杆从未单独到位 {int((~pusher).sum())}；推杆和 T 块都到位过但不在同一步 {int((pusher & ~both).sum())}；'
          f'曾在同一步各自到位、但四个坐标合起来的距离没有过线 {int(both.sum())}')
    print(f'     净变化的拆法：B 类失败由 {m[1].sum()} 变为 {m[:, 1].sum()}（减少 {m[1].sum() - m[:, 1].sum()}），F 类由 {m[2].sum()} 变为 {m[:, 2].sum()}（减少 {m[2].sum() - m[:, 2].sum()}）。'
          f'这是两类失败各自的净变化，不是“转胜的局里有多少原属 B”。')
    print(f'     只看 T 块：{100 * a["block"].mean():.1f}% → {100 * h["block"].mean():.1f}%，差 {ci(diff(h["block"], a["block"]))}；'
          f'官方判定的增量减去只看 T 块的增量 {ci(diff(h["win"], a["win"]) - diff(h["block"], a["block"]))}')


def by_step(name, a, h, cutoffs=(25, 50)):
    print(f'  {name}')
    for k in cutoffs:
        ja, jh, ba, bh = a['first'] < k, h['first'] < k, a['bfirst'] < k, h['bfirst'] < k
        print(f'     到第 {k} 步为止：官方判定 {100 * ja.mean():.1f}% → {100 * jh.mean():.1f}%，差 {ci(diff(jh, ja))}；'
              f'只看 T 块 {100 * ba.mean():.1f}% → {100 * bh.mean():.1f}%，差 {ci(diff(bh, ba))}')
    early = ~(a['first'] < 25) & (h['first'] < 25)
    print(f'     微调后在前 25 步内新成功的 {int(early.sum())} 条里，原始模型在第 26 到 50 步也成功的 {int((early & a["win"]).sum())} 条，始终失败的 {int((early & ~a["win"]).sum())} 条；'
          f'反过来（原始前 25 步成功、微调后没有）{int(((a["first"] < 25) & ~(h["first"] < 25)).sum())} 条')
    wait = lambda g: np.minimum(g['first'] + 1, BUDGET).astype(float)
    print(f'     首次成功平均提前 {ci((wait(a) - wait(h)).mean(0), scale=1.0)} 步（失败按 {BUDGET} 步计）')


def search(name, base, ft, base_s, ft_s, key='win'):
    b, f, bs, fs = (g[key].astype(float) for g in (base, ft, base_s, ft_s))
    print(f'  {name}: 不搜索 {100 * b.mean():.1f}% → {100 * f.mean():.1f}%，带搜索 {100 * bs.mean():.1f}% → {100 * fs.mean():.1f}%')
    print(f'     微调的增量：不搜索时 {ci((f - b).mean(0))}，带搜索时 {ci((fs - bs).mean(0))}，两者之差（带搜索减不搜索）{ci(((fs - bs) - (f - b)).mean(0))}')
    print(f'     微调不搜索 减 原始加搜索 {ci((f - bs).mean(0))}')


def two_by_two(name, base, cells):
    """cells: {'N':…, 'N+R':…, 'N+T':…, 'N+R+T':…}，每项是每局成败的数组。"""
    b = base.astype(float)
    print(f'  {name}（{len(b)} 局，原始模型 {100 * b.mean():.1f}%）')
    for label, w in cells.items():
        print(f'     {label:6s} {100 * w.mean():5.1f}%  减原始 {ci(w.astype(float) - b)}  由败转胜 {int((~base & w).sum())} 由胜转败 {int((base & ~w).sum())}')
    n, nr, nt, nrt = (cells[k].astype(float) for k in ('N', 'N+R', 'N+T', 'N+R+T'))
    print(f'     没有 R 时加 T（N+T 减 N）{ci(nt - n)}；有 R 时加 T（N+R+T 减 N+R）{ci(nrt - nr)}')
    print(f'     没有 T 时加 R（N+R 减 N）{ci(nr - n)}；有 T 时加 R（N+R+T 减 N+T）{ci(nrt - nt)}')
    print(f'     交互 =（N+R+T 减 N+R）减（N+T 减 N）{ci((nrt - nr) - (nt - n))}')


def cells_in_detail(name, seeds, tags, logs=None):
    """2×2 的四个格子再读几个量：到第 25 步（第一次规划结束）的成功率、只看 T 块、首次成功提前的步数。
    这些读数是看过 2×2 的结果之后加的，只作事后描述。tags: {'原始':…, 'N':…, 'N+R':…, 'N+T':…, 'N+R+T':…}。"""
    g = {k: official((t,), seeds) for k, t in tags.items()}
    b = g['原始']
    first25, full, block = (lambda x: x['first'] < 25), (lambda x: x['win']), (lambda x: x['block'])
    wait = lambda x: np.minimum(x['first'] + 1, BUDGET).astype(float)
    print(f'  {name}：各格子再读几个量（事后）')
    for k, x in g.items():
        line = f'     {k:6s} 到第 25 步 {100 * first25(x).mean():.1f}%  到第 50 步 {100 * full(x).mean():.1f}%  只看 T 块 {100 * block(x).mean():.1f}%'
        if k != '原始':
            line += (f'  减原始: 到第 25 步 {ci(diff(first25(x), first25(b)))}  只看 T 块 {ci(diff(block(x), block(b)))}'
                     f'  首次成功平均提前 {ci((wait(b) - wait(x)).mean(0), scale=1.0)} 步')
        print(line)
    pair = lambda a, c, key: ci(diff(key(g[a]), key(g[c])))
    print(f'     N+T 减 N+R: 到第 50 步 {pair("N+T", "N+R", full)}  到第 25 步 {pair("N+T", "N+R", first25)}  只看 T 块 {pair("N+T", "N+R", block)}')
    print(f'     N+R+T 减 N+R: 到第 25 步 {pair("N+R+T", "N+R", first25)}；N+R+T 减 N+T: 到第 25 步 {pair("N+R+T", "N+T", first25)}')
    for k, log in (logs or {}).items():
        path = RUNS / 'ft_logs' / f'{log}.log'
        if not path.exists():
            continue
        held = [json.loads(line[line.index('{'):])['held'] for line in path.read_text().splitlines() if '"held"' in line]
        if held:
            print(f'     {k:6s} 微调结束时留出片段上：开环动作误差 {held[-1]["roll_mse"]:.3f}  想象终点的误差 {held[-1]["plan"]:.3f}')


def wins(tag, seeds):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'].any(0) for s in seeds])


def curve(g, key='first'):
    """到第 1、2、…、50 步为止成功的百分比。"""
    return [100 * float((g[key] < k).mean()) for k in range(1, BUDGET + 1)]


def boot_curve(d, draws=10000):
    """d: (截止步数, 局数) 的逐局差值。返回各截止步的均值，以及同一组重抽下各截止步的重抽均值 (截止步数, 重抽次数)。"""
    n = d.shape[1]
    pick = np.random.default_rng(0).integers(0, n, size=(draws, n))
    return d.mean(1), np.stack([row[pick].mean(1) for row in d])


def peak(name, a, h):
    """微调减原始的增量随截止步数怎样变：峰值在哪一步、多大；峰值是看过曲线后挑的，所以另给整条曲线的同时置信带。"""
    print(f'  {name}')
    for key, label in (('first', '官方判定'), ('bfirst', '只看 T 块')):
        d = np.stack([diff(h[key] < k, a[key] < k) for k in range(1, BUDGET + 1)])
        mean, boot = boot_curve(d)
        k = int(mean.argmax())
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        band = np.percentile(np.abs(boot - mean[:, None]).max(0), 95)            # 整条曲线上最大偏差的 95% 分位
        better, worse = int(((h[key] < k + 1) & ~(a[key] < k + 1)).sum()), int((~(h[key] < k + 1) & (a[key] < k + 1)).sum())
        print(f'     {label}: 增量最大在第 {k + 1} 步，{100 * mean[k]:+.{DIGITS}f} [{100 * lo:+.{DIGITS}f}, {100 * hi:+.{DIGITS}f}]（逐点区间）；'
              f'原始 {int((a[key] < k + 1).sum())}/{a[key].size} → 微调 {int((h[key] < k + 1).sum())}/{h[key].size}，转好 {better} 转差 {worse}；'
              f'同时置信带下沿 {100 * (mean[k] - band):+.{DIGITS}f}；到第 25 步 {100 * mean[24]:+.{DIGITS}f}，到第 50 步 {100 * mean[49]:+.{DIGITS}f}')
    wait = lambda g: np.minimum(g['bfirst'] + 1, BUDGET).astype(float)
    print(f'     只看 T 块，首次到位平均提前 {ci((wait(a) - wait(h)).mean(0), scale=1.0)} 步（未到位按 {BUDGET} 步计）')


def did(name, seeds, t_tag, r_tag):
    """终点损失 N+T 相对展开模仿 N+R 的优势，到第 25 步与到第 50 步相差多少：每局先算差之差，再按局重抽。"""
    t, r = official((t_tag,), seeds), official((r_tag,), seeds)
    for key, label in (('first', '官方判定'), ('bfirst', '只看 T 块')):
        at25 = diff(t[key] < 25, r[key] < 25)
        at50 = diff(t[key] < BUDGET, r[key] < BUDGET)
        print(f'  {name}，{label}: N+T 减 N+R 到第 25 步 {ci(at25)}，到第 50 步 {ci(at50)}，两者之差 {ci(at25 - at50)}')


def strict_hits(pattern):
    """严格档的轨迹：每局“保持三步”首次完成的下标（即记录的成功）和“进入 10 像素、10 度的容差”首次发生的下标。"""
    first, hit = [], []
    for b in (0, 42, 3072):
        f, h = [], []
        for s in CLEAR_SEEDS:
            t = np.load(RUNS / 'clear' / pattern.format(b) / f'trace-strict-s{s}.npz')
            state, goal, term = t['state'], t['goal_state'], t['terminated']
            steps = term.shape[0]
            done = np.where(term.any(0), term.argmax(0), steps)
            valid = np.arange(steps)[:, None] <= done[None, :]
            pos = np.linalg.norm(state[:, :, 2:4] - goal[None, :, 2:4], axis=-1)
            ang = np.abs(state[:, :, 4] - goal[None, :, 4])
            ang = np.degrees(np.minimum(ang, 2 * np.pi - ang))
            inside = (pos < 10) & (ang < 10) & valid
            f.append(done); h.append(np.where(inside.any(0), inside.argmax(0), steps))
        first.append(np.concatenate(f)); hit.append(np.concatenate(h))
    return {'first': np.stack(first), 'hit': np.stack(hit)}


def main():
    off_base, off_ft = official(('base_rh5', 'base_s42', 'base_s3072')), official(('ft_confirm', 'ft_s42', 'ft_s3072'))
    mod_base, mod_ft = clear('base_s{}', 'moderate'), clear('clear_s{}', 'moderate')
    sadl_base, sadl_ft = sadl('sadl_base_s{}'), sadl('sadlft_s{}')
    settings = (('官方规程，确认集，三个底座 × 1,000 局', off_base, off_ft),
                ('CLEAR 宽松档，三个底座 × 1,300 题', mod_base, mod_ft),
                ('SADL 的模型，官方规程，三个底座 × 1,000 局', sadl_base, sadl_ft))

    print('一、转移表（J 官方判定成功；B 失败，但 T 块曾在某一步到位；F T 块从未到位）')
    for name, a, h in settings:
        transitions(name, a, h)

    print('\n二、按截止步数读成功率（前 25 步是第一次规划，开环执行；第 26 步起是第二次规划）')
    for name, a, h in settings:
        by_step(name, a, h)
    b0, f0 = official(('base_rh5',)), official(('ft_confirm',))
    part = lambda g: np.where(g['first'][0] < 25, 0, np.where(g['first'][0] < BUDGET, 1, 2))
    table = [[int(((part(b0) == i) & (part(f0) == j)).sum()) for j in range(3)] for i in range(3)]
    print(f'  底座 0 的交叉表（行：原始模型首次成功在第 1–25 步 / 第 26–50 步 / 始终失败；列：微调后）{table}')

    print('\n三、带搜索与不带搜索时微调的增量（搜索各只跑了一遍）')
    search('官方规程，底座 0，1,000 局', b0, f0, official(('guarded_base',)), official(('guarded_ft',)))
    mod_base_s, mod_ft_s = clear('base_s{}_ga', 'moderate'), clear('clear_s{}_ga', 'moderate')
    search('CLEAR 宽松档，3 × 1,300', mod_base, mod_ft, mod_base_s, mod_ft_s)
    strict = {n: clear(p, 'strict') for n, p in (('原始不搜索', 'base_s{}'), ('微调不搜索', 'clear_s{}'), ('原始加搜索', 'base_s{}_ga'), ('微调加搜索', 'clear_s{}_ga'))}
    search('CLEAR 严格档，3 × 1,300', *strict.values())
    sadl_base_s, sadl_ft_s = sadl('sadl_base_s{}_ga'), sadl('sadlft_s{}_ga')
    search('SADL 的模型，3 × 1,000', sadl_base, sadl_ft, sadl_base_s, sadl_ft_s)

    print('\n四、CLEAR 严格档下按截止步数读数（3 × 1,300 题，第一遍；严格档要求连续三步成立，记的是第三步）')
    for k in (20, 25, 26, 27, 30, 40, 50):
        rate = {n: g['first'] < k for n, g in strict.items()}
        print(f'  到第 {k:2d} 步: ' + '  '.join(f'{n} {100 * r.mean():.1f}%' for n, r in rate.items())
              + f'  微调不搜索 减 原始加搜索 {ci(diff(rate["微调不搜索"], rate["原始加搜索"]))}')
    second = {n: clear(p, 'strict') for n, p in (('原始不搜索', 'base_s{}_r2'), ('微调不搜索', 'clear_s{}_r2'))}
    for k in (25, 27, 50):
        print(f'  第二遍（只有不搜索的两种配置重复过）到第 {k} 步: 原始 {100 * (second["原始不搜索"]["first"] < k).mean():.1f}%  微调 {100 * (second["微调不搜索"]["first"] < k).mean():.1f}%')

    print('\n五、“展开模仿 R × 终点损失 T”的 2×2（PushT，底座种子 0，都含原生损失 N）')
    two_by_two('开发题目，评测种子 0、1、42、100–109（用来挑方案的那批题）', wins('base_rh5', DEV),
               {'N': wins('ft_native', DEV), 'N+R': wins('ft_roll', DEV), 'N+T': wins('ft_planonly', DEV), 'N+R+T': wins('ft_plan', DEV)})
    if all((RUNS / t / f'trace_s{s}.npz').exists() for t in ('c2x2_n', 'c2x2_nr') for s in CONFIRM):
        two_by_two('确认题目，评测种子 200–209（没有参与任何挑选；事先写下判定）', wins('base_rh5', CONFIRM),
                   {'N': wins('c2x2_n', CONFIRM), 'N+R': wins('c2x2_nr', CONFIRM), 'N+T': wins('ft_fixed', CONFIRM), 'N+R+T': wins('ftroll_pusht', CONFIRM)})
        cells_in_detail('确认题目', CONFIRM, {'原始': 'base_rh5', 'N': 'c2x2_n', 'N+R': 'c2x2_nr', 'N+T': 'ft_fixed', 'N+R+T': 'ftroll_pusht'},
                        logs={'N': 'c2x2_n', 'N+R': 'c2x2_nr', 'N+T': 'ft_fixed', 'N+R+T': 'ftroll_pusht'})
    else:
        print('  确认题目上的两个新动作头还没有评测完')
    cells_in_detail('开发题目', DEV, {'原始': 'base_rh5', 'N': 'ft_native', 'N+R': 'ft_roll', 'N+T': 'ft_planonly', 'N+R+T': 'ft_plan'})

    print('\n六、确认题目里与开发题目共用示范的局')
    record = lambda s: json.loads((DATA / 'intact_goal_pusht_s0_p77_v1' / 'runs' / 'base_rh5' / f'pusht_direct_s{s}.txt.json').read_text())
    dev_pairs = {(int(e), int(st)): s for s in DEV for r in [record(s)] for e, st in zip(r['eval_episodes'], r['eval_start_steps'])}
    dev_demos = {e for e, _ in dev_pairs}
    shared = np.array([int(e) in dev_demos for s in CONFIRM for e in record(s)['eval_episodes']])
    same = [(s, int(e), int(st), dev_pairs[(int(e), int(st))]) for s in CONFIRM for r in [record(s)]
            for e, st in zip(r['eval_episodes'], r['eval_start_steps']) if (int(e), int(st)) in dev_pairs]
    print(f'  1,000 个确认局里，示范也出现在开发题目中的有 {int(shared.sum())} 局；其中起点也相同（完全相同的一题）的 {len(same)} 局: '
          + '；'.join(f'确认种子 {s} 的示范 {e} 第 {st} 步，同开发种子 {d}' for s, e, st, d in same))
    print(f'  去掉这 {int(shared.sum())} 局后，三个底座合并的提升 {ci(diff(off_ft["win"], off_base["win"])[~shared])}（{int((~shared).sum())} 局）')

    print('\n七、第二轮复审之后加的读数（全部事后，只作描述）')
    print(' 7.1 微调减原始的增量随截止步数的变化（不搜索）')
    for name, a, h in settings:
        peak(name, a, h)
    print(' 7.2 两种展开损失的差别随截止步数的变化（PushT，底座种子 0）')
    did('确认题目（复用过的 1,000 局）', CONFIRM, 'ft_fixed', 'c2x2_nr')
    did('开发题目（挑过方案的 1,300 局）', DEV, 'ft_planonly', 'ft_roll')
    print(' 7.3 CLEAR 严格档：进入容差一次与保持三步（3 × 1,300 题，第一遍；搜索只跑了一遍）')
    ns, bs = strict_hits('clear_s{}'), strict_hits('base_s{}_ga')
    for k in (25, 27, 50):
        hold = diff(ns['first'] < k, bs['first'] < k)
        once = diff(ns['hit'] < k, bs['hit'] < k)
        print(f'  到第 {k} 步，微调不搜索 减 原始加搜索: 按保持三步 {ci(hold)}，按进入容差一次 {ci(once)}，两种计分之差 {ci(hold - once)}')
    for label, g in (('原始加搜索', bs), ('微调不搜索', ns)):
        late = (g['first'] == 25) | (g['first'] == 26)                           # 第 26 或 27 步才完成保持
        print(f'  {label}: 第 26 或 27 步才首次完成保持的 {int(late.sum())} 条；其中在第 24 或 25 步首次进入容差的 {int((late & ((g["hit"] == 23) | (g["hit"] == 24))).sum())} 条')

    if '--curves' in sys.argv:
        print('\n画图用：到第 k 步为止成功的百分比，k = 1…50')
        for label, g, key in (('官方 原始 官方判定', off_base, 'first'), ('官方 微调 官方判定', off_ft, 'first'),
                              ('官方 原始 只看T块', off_base, 'bfirst'), ('官方 微调 只看T块', off_ft, 'bfirst')):
            print(f'  {label}: ' + ' '.join(f'({k},{v:.2f})' for k, v in enumerate(curve(g, key), 1)))
        for label, g in strict.items():
            print(f'  严格档 {label}: ' + ' '.join(f'({k},{v:.2f})' for k, v in enumerate(curve(g), 1)))
        print('\n画图用：差值曲线（均值, 下沿, 上沿），k = 1…50，百分点')
        def band(d):
            mean, boot = boot_curve(d)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=1)
            return ' '.join(f'({k},{100 * m:.2f},{100 * a:.2f},{100 * b:.2f})' for k, (m, a, b) in enumerate(zip(mean, lo, hi), 1))
        for label, key in (('官方 微调减原始 官方判定', 'first'), ('官方 微调减原始 只看T块', 'bfirst')):
            print(f'  {label}: ' + band(np.stack([diff(off_ft[key] < k, off_base[key] < k) for k in range(1, BUDGET + 1)])))
        for label, key in (('严格档 微调不搜索减原始加搜索 保持三步', 'first'), ('严格档 微调不搜索减原始加搜索 进入容差一次', 'hit')):
            print(f'  {label}: ' + band(np.stack([diff(ns[key] < k, bs[key] < k) for k in range(1, BUDGET + 1)])))
        cell = {k: official((t,), CONFIRM) for k, t in (('原始', 'base_rh5'), ('N+R', 'c2x2_nr'), ('N+T', 'ft_fixed'))}
        for label, x, y in (('确认题目 N+T减原始 官方判定', 'N+T', '原始'), ('确认题目 N+R减原始 官方判定', 'N+R', '原始'), ('确认题目 N+T减N+R 官方判定', 'N+T', 'N+R')):
            print(f'  {label}: ' + band(np.stack([diff(cell[x]['first'] < k, cell[y]['first'] < k) for k in range(1, BUDGET + 1)])))


if __name__ == '__main__':
    main()
