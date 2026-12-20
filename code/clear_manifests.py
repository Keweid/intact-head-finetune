"""CLEAR-LeWM v0.8 的题目清单（PushT 或 Cube）：复现官方六份，并用它自己的出题函数按同样的规则多出几份。

官方清单每档只有 3 份（评测种子 0、1、42，每份 100 题），合计 300 题，统计上分辨不出几个点的差别。
这里调用 CLEAR 的 generate_manifest（不改它的代码），先确认从本机数据集生成的种子 0、1、42 清单与官方清单的
题目完全相同，再用同一个函数为另外的种子各出 100 题。多出的清单不是 CLEAR 的官方清单，报告时分开列出。

同时写出所有清单用到的示范编号，微调时把这些示范排除在外。

用法：python clear_manifests.py <pusht|cube> <额外的种子...>
"""
import json
import os
import sys
from pathlib import Path

DATA = Path(os.environ['STUDY_DATA'])
CLEAR = Path(os.environ.get('CLEAR_ROOT', DATA / 'downloads' / 'clear-lewm-v0.8'))
DATASETS = {'pusht': 'pusht_expert_train.h5', 'cube': 'ogbench/cube_single_expert.h5'}
MODES = ('moderate', 'strict')
CANONICAL = (0, 1, 42)

sys.dont_write_bytecode = True
sys.path.insert(0, str(CLEAR))
from clear_lewm.manifests import generate_manifest, save_manifest  # noqa: E402


def same_pairs(mine, official, tolerance=1e-9):
    """逐题比较。题目本身（示范、起止步、行号、是否起始已达成等）必须完全相同；
    清单里附带的说明性浮点数（难度、距离）不参与评测，不同处理器上会有 1e-14 量级的浮点差别，允许 tolerance 以内的误差。"""
    if len(mine) != len(official):
        return False, 0.0
    drift = 0.0
    for a, b in zip(mine, official):
        if set(a) != set(b):
            return False, drift
        for key in a:
            if isinstance(a[key], float) and isinstance(b[key], float):
                drift = max(drift, abs(a[key] - b[key]))
            elif a[key] != b[key]:
                return False, drift
    return drift <= tolerance, drift


def main():
    task = sys.argv[1]
    if task not in DATASETS:
        raise SystemExit('第一个参数是任务名：pusht 或 cube')
    OUT, DATASET = DATA / 'clear_manifests' / task, DATA / 'datasets' / DATASETS[task]
    extra = [int(s) for s in sys.argv[2:]]
    if set(extra) & set(CANONICAL):
        raise SystemExit('额外的种子不能与官方种子重复')
    OUT.mkdir(parents=True, exist_ok=True)
    episodes = {}
    for mode in MODES:
        for seed in CANONICAL:
            official = json.loads((CLEAR / 'manifests' / 'v0.8' / task / f'{mode}-seed{seed}-n100.json').read_text())
            mine = generate_manifest(DATASET, task, mode, 100, seed)
            # 判定参数只比官方清单里写了的那些：官方的 moderate 种子 42 清单生成得较早，
            # 缺 3 个只与 Reacher、TwoRoom 有关的字段，与 PushT、Cube 无关。
            absent = sorted(set(mine['protocol']) - set(official['protocol']))
            pairs_same, drift = same_pairs(mine['pairs'], official['pairs'])
            same = (pairs_same and mine['statistics'] == official['statistics']
                    and all(mine['protocol'][k] == v for k, v in official['protocol'].items())
                    and all(task not in k for k in absent))
            print(f'官方清单 {mode} 种子 {seed}: 本机重新生成的题目（逐题逐字段）、判定参数、统计与官方一致 = {same}'
                  + (f'；说明性浮点字段的最大差 {drift:.1e}' if drift else '')
                  + (f'；官方清单未写的字段 {absent}' if absent else ''))
            if not same:
                raise SystemExit('本机生成的清单与官方清单不一致，不能用同一个函数出新题')
            episodes[f'{mode}-seed{seed}'] = sorted({p['episode_id'] for p in official['pairs']})
        for seed in extra:
            path = OUT / f'{mode}-seed{seed}-n100.json'
            if path.exists():
                manifest = json.loads(path.read_text())
                print(f'额外清单 {mode} 种子 {seed}: 已存在，沿用')
            else:
                manifest = generate_manifest(DATASET, task, mode, 100, seed)
                save_manifest(manifest, path)
                print(f'额外清单 {mode} 种子 {seed}: 新生成 {len(manifest["pairs"])} 题，'
                      f'起始已达成的题占候选的 {manifest["statistics"]["initial_success_rate_percent"]:.2f}%（已剔除）')
            episodes[f'{mode}-seed{seed}'] = sorted({p['episode_id'] for p in manifest['pairs']})
    union = sorted(set().union(*episodes.values()))
    (OUT / 'holdout_episodes.json').write_text(json.dumps({'episodes': union, 'by_manifest': episodes}, indent=1) + '\n')
    total = sum(len(v) for v in episodes.values())
    print(f'共 {len(episodes)} 份清单、{total} 题，涉及 {len(union)} 条不同的示范；编号写入 {OUT / "holdout_episodes.json"}')


if __name__ == '__main__':
    main()
