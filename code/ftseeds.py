"""换微调随机种子重复的汇总（判定标准见 protocol_confirm.md“换微调随机种子重复”）。

每个底座三次微调（微调种子 0、1、2），都在同样的 1,300 局上与各自底座的原始模型逐局配对。
用法: python ftseeds.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

RUNS = ft.DATA / 'runs'
SEEDS = list(range(200, 210)) + [0, 1, 42]
GROUPS = [('训练种子 0', 'base_rh5', ['ft_fixed', 'ft_s0_r1', 'ft_s0_r2']),
          ('训练种子 42', 'base_s42', ['ft_s42', 'ft_s42_r1', 'ft_s42_r2']),
          ('训练种子 3072', 'base_s3072', ['ft_s3072', 'ft_s3072_r1', 'ft_s3072_r2'])]


def outcomes(tag):
    files = [RUNS / tag / f'trace_s{s}.npz' for s in SEEDS]
    if not all(f.exists() for f in files):
        return None
    return np.concatenate([np.load(f)['terminated'].any(0) for f in files]).astype(float)


def interval(diff, rng, draws=10000):
    """diff: (局数, 列数)。按局重抽，同一局的各列一起进出。"""
    pick = rng.integers(0, len(diff), size=(draws, len(diff)))
    return np.percentile(diff[pick].mean(axis=(1, 2)) * 100, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    all_diff, new_ok, new_total = [], 0, 0
    for label, base_tag, tags in GROUPS:
        base = outcomes(base_tag)
        rates, diffs = [], []
        print(f'{label}  原始 {100 * base.mean():.1f}%')
        for i, tag in enumerate(tags):
            out = outcomes(tag)
            if out is None:
                print(f'  微调种子 {i}  {tag}: 尚未跑完')
                continue
            d = out - base
            lo, hi = interval(d[:, None], rng)
            print(f'  微调种子 {i}  {tag}: {100 * out.mean():.1f}%  差 {100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  '
                  f'由败转胜 {int((d > 0).sum())}  由胜转败 {int((d < 0).sum())}')
            rates.append(100 * out.mean()); diffs.append(d); all_diff.append(d)
            if i > 0:
                new_total += 1; new_ok += lo > 0
        if len(rates) == 3:
            outs = np.stack([base + d for d in diffs], 1)
            agree = (outs.min(1) == outs.max(1)).mean()
            print(f'  三次微调: 均值 {np.mean(rates):.1f}%  标准差 {np.std(rates, ddof=1):.2f}  最高减最低 {max(rates) - min(rates):.1f}  '
                  f'三次结果完全相同的局占 {100 * agree:.1f}%')
    if len(all_diff) == 9:
        diff = np.stack(all_diff, 1)
        lo, hi = interval(diff, rng)
        per_base = diff.reshape(len(diff), 3, 3).mean(0).mean(1) * 100
        print(f'九次合并: 平均提升 {100 * diff.mean():+.2f} 点  按局重抽 [{lo:+.2f}, {hi:+.2f}]  各底座平均 {np.round(per_base, 2).tolist()}')
        print(f'判定: 六次新微调中区间下界大于 0 的有 {new_ok}/{new_total} 次 → ' + ('对微调随机种子稳健' if new_ok == new_total == 6 else '提升依赖微调种子'))


if __name__ == '__main__':
    main()
