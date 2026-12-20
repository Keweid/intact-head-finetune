"""PushT 的换底座、换微调种子结果，只用确认集（评测种子 200 到 209，1,000 局）重算（2026-12-18，外部审稿建议后补做）。

预先约定的评测集是 1,300 局（确认集加官方评测种子 0、1、42，见 protocol_confirm.md），pool.py 和 ftseeds.py 按它算。
但官方种子的 300 局在挑方案阶段用过（底座 0 直接用过；另外两个底座的逐局结果与底座 0 相关），所以这里给出不含它们的版本。
另外按示范聚类重抽，并去掉与挑方案阶段共用示范的题目。
用法: python confirm_only.py
"""
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ['STUDY_DATA'])
RUNS = DATA / 'runs'
CONFIRM = list(range(200, 210))
DEVELOP = [0, 1, 42] + list(range(100, 110))
BASES = [('训练种子 0', 'base_rh5', 'ft_confirm'), ('训练种子 42', 'base_s42', 'ft_s42'), ('训练种子 3072', 'base_s3072', 'ft_s3072')]
REPEATS = [('训练种子 0', 'base_rh5', ['ft_fixed', 'ft_s0_r1', 'ft_s0_r2']),
           ('训练种子 42', 'base_s42', ['ft_s42', 'ft_s42_r1', 'ft_s42_r2']),
           ('训练种子 3072', 'base_s3072', ['ft_s3072', 'ft_s3072_r1', 'ft_s3072_r2'])]


def outcomes(tag):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'].any(0) for s in CONFIRM]).astype(float)


def interval(diff, rng, clusters=None, draws=10000):
    """diff: (局数, 列数)。按局重抽；给了 clusters 就按示范整条重抽。"""
    if clusters is None:
        pick = rng.integers(0, len(diff), size=(draws, len(diff)))
        return np.percentile(diff[pick].mean(axis=(1, 2)) * 100, [2.5, 97.5])
    ids, inv = np.unique(clusters, return_inverse=True)
    total, count = np.bincount(inv, weights=diff.mean(1)), np.bincount(inv)
    pick = rng.integers(0, len(ids), size=(draws, len(ids)))
    return np.percentile(100 * total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def eval_rows(seed, step, episode, lengths, count=100, goal_offset=25):
    """与 finetune.eval_rows 相同：复现官方评测对起点的抽样。轨迹文件里的局按数据行号升序排列（verify.py 核对过）。"""
    g = np.random.default_rng(seed)
    valid = np.nonzero(step <= lengths[episode] - goal_offset - 1)[0]
    return np.sort(valid[g.choice(len(valid) - 1, size=count, replace=False)])


def main():
    rng = np.random.default_rng(0)
    print('三个底座（各微调一次），确认集 1,000 局')
    base = np.stack([outcomes(b) for _, b, _ in BASES], 1)
    new = np.stack([outcomes(t) for _, _, t in BASES], 1)
    for k, (label, _, tag) in enumerate(BASES):
        d = new[:, k] - base[:, k]
        lo, hi = interval(d[:, None], rng)
        print(f'  {label}  {tag}: {100 * base[:, k].mean():.1f}% → {100 * new[:, k].mean():.1f}%  差 {100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  '
              f'由败转胜 {int((d > 0).sum())}  由胜转败 {int((d < 0).sum())}')
    lo, hi = interval(new - base, rng)
    print(f'  合并: {100 * base.mean():.2f}% → {100 * new.mean():.2f}%  差 {100 * (new - base).mean():+.2f}  按局重抽 [{lo:+.2f}, {hi:+.2f}]  '
          f'由败转胜 {int((new > base).sum())}  由胜转败 {int((new < base).sum())}')

    print('九次微调（每个底座三次），确认集 1,000 局')
    diffs, bases, news, low = [], [], [], []
    for label, base_tag, tags in REPEATS:
        b = outcomes(base_tag)
        for i, tag in enumerate(tags):
            t = outcomes(tag)
            lo, hi = interval((t - b)[:, None], rng)
            print(f'  {label}  微调种子 {i}  {tag}: {100 * b.mean():.1f}% → {100 * t.mean():.1f}%  差 {100 * (t - b).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]')
            diffs.append(t - b); bases.append(b); news.append(t); low.append(lo)
        three = np.stack(news[-3:], 1)
        rates = 100 * three.mean(0)
        print(f'    三次微调: 均值 {rates.mean():.1f}%  标准差 {rates.std(ddof=1):.2f}  最高减最低 {rates.max() - rates.min():.1f}  '
              f'三次结果完全相同的局占 {100 * (three.min(1) == three.max(1)).mean():.1f}%')
    diff = np.stack(diffs, 1)
    lo, hi = interval(diff, rng)
    gains = 100 * diff.mean(0)
    print(f'  合并: {100 * np.mean(bases):.2f}% → {100 * np.mean(news):.2f}%  平均提升 {100 * diff.mean():+.2f}  按局重抽 [{lo:+.2f}, {hi:+.2f}]')
    print(f'  九次的提升在 {gains.min():+.1f} 到 {gains.max():+.1f} 之间；区间下界最小的是 {min(low):+.1f}，下界大于 0 的有 {sum(x > 0 for x in low)}/9 次')

    z = np.load(DATA / 'calib' / 'index_pusht_expert_train.npz')
    step, episode, lengths = z['step'], z['episode'], z['lengths']
    used = set()
    for seed in DEVELOP:
        used.update(episode[eval_rows(seed, step, episode, lengths)].tolist())
    demo = np.concatenate([episode[eval_rows(seed, step, episode, lengths)] for seed in CONFIRM])
    keep = ~np.isin(demo, list(used))
    print(f'按示范聚类：确认集 1,000 局来自 {len(np.unique(demo))} 条示范；其中 {int((~keep).sum())} 局的示范在挑方案阶段的评测里也出现过')
    lo, hi = interval(diff, rng, clusters=demo)
    print(f'  九次微调，按示范重抽: 平均提升 {100 * diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')
    lo, hi = interval(diff[keep], rng, clusters=demo[keep])
    print(f'  九次微调，去掉那 {int((~keep).sum())} 局后（{int(keep.sum())} 局，{len(np.unique(demo[keep]))} 条示范），按示范重抽: 平均提升 {100 * diff[keep].mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')
    d3 = (new - base)
    lo, hi = interval(d3[keep], rng, clusters=demo[keep])
    print(f'  三个底座，去掉那 {int((~keep).sum())} 局后，按示范重抽: 平均提升 {100 * d3[keep].mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')


if __name__ == '__main__':
    main()
