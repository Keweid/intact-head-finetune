"""两项补充统计，回应代码审查：

1. 三个底座合并的区间。三个底座评测的是同一批 1,300 局，逐局差值在底座之间相关，
   所以自助法要按“局”重抽（同一局在三个底座上的结果一起进出），不能把 3,900 个结果当成相互独立。
2. 确认性检验去掉与挑方案阶段共用的示范之后的结果。

用法: python pool.py
"""
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

RUNS = ft.DATA / 'runs'
SEEDS = list(range(200, 210)) + [0, 1, 42]
PAIRS = [('base_rh5', 'ft_confirm'), ('base_s42', 'ft_s42'), ('base_s3072', 'ft_s3072')]


def outcomes(tag, seeds):
    return np.concatenate([np.load(RUNS / tag / f'trace_s{s}.npz')['terminated'].any(0) for s in seeds]).astype(float)


def interval(diff, rng, draws=10000):
    """diff: (局数, 底座数)。按局重抽。"""
    pick = rng.integers(0, len(diff), size=(draws, len(diff)))
    means = diff[pick].mean(axis=(1, 2)) * 100
    return np.percentile(means, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    for label, seeds in (('1,300 局（含三个官方评测种子）', SEEDS), ('1,000 局（只含评测种子 200 到 209）', SEEDS[:10])):
        base = np.stack([outcomes(a, seeds) for a, _ in PAIRS], 1)
        new = np.stack([outcomes(b, seeds) for _, b in PAIRS], 1)
        diff = new - base
        lo, hi = interval(diff, rng)
        naive = diff.reshape(-1, 1)
        nlo, nhi = interval(naive, rng)
        corr = np.corrcoef(diff.T)[np.triu_indices(3, 1)]
        print(f'{label}: {100 * base.mean():.2f}% → {100 * new.mean():.2f}%  差 {100 * diff.mean():+.2f}  按局重抽 [{lo:+.2f}, {hi:+.2f}]  '
              f'（当作独立时 [{nlo:+.2f}, {nhi:+.2f}]；底座间逐局差值的相关 {corr.min():.2f} 到 {corr.max():.2f}）')

    with h5py.File(ft.DATA / 'datasets' / 'pusht_expert_train.h5', 'r') as f:
        step, episode, lengths = f['step_idx'][:], f['episode_idx'][:], f['ep_len'][:].astype(np.int64)
    selection = set()
    for seed in ft.OFFICIAL_SEEDS + ft.DEV_SEEDS:
        selection.update(episode[ft.eval_rows(seed, step, episode, lengths)].tolist())
    keep, a, b = [], [], []
    for seed in range(200, 210):
        rows = ft.eval_rows(seed, step, episode, lengths)
        ta, tb = np.load(RUNS / 'base_rh5' / f'trace_s{seed}.npz'), np.load(RUNS / 'ft_confirm' / f'trace_s{seed}.npz')
        state = h5py.File(ft.DATA / 'datasets' / 'pusht_expert_train.h5', 'r')['state'][rows]
        order = np.abs(ta['start_state'][:, None].astype(np.float64) - state[None]).max(-1).argmin(1)   # 环境顺序 → 数据行
        keep.append(~np.isin(episode[rows[order]], list(selection)))
        a.append(ta['terminated'].any(0))
        b.append(tb['terminated'].any(0))
    keep, a, b = np.concatenate(keep), np.concatenate(a).astype(float), np.concatenate(b).astype(float)
    d = (b - a)[keep][:, None]
    lo, hi = interval(d, rng)
    print(f'确认性检验去掉与挑方案阶段共用示范的 {int((~keep).sum())} 局后: {int(keep.sum())} 局  '
          f'{100 * a[keep].mean():.2f}% → {100 * b[keep].mean():.2f}%  差 {100 * d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')


if __name__ == '__main__':
    main()
