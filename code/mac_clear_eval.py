"""在 Mac 上原样运行 CLEAR-LeWM v0.8 评测（经由官方 INTACT 仓库自带的 clear_eval.py）。

CLEAR 的评测程序写死了 model.to("cuda")，求解器配置里的设备也是 "cuda"。这里不改 CLEAR 的代码，
也不改官方 INTACT 仓库，只在运行时把设备换成本机设备；题目清单、历史动作约定、成功判定全部是它们的原样代码。
clear_eval.py 会核对 CLEAR 代码是否正是 v0.8 指定的那一次提交、且没有被改动过，所以这里也不往那个目录里写任何文件。

用法：
    python mac_clear_eval.py --manifest <清单.json> --policy <检查点目录>/weights_epoch_1.pt --output <结果.json> --mode direct
    python mac_clear_eval.py --manifest <清单.json> --policy random --output <结果.json>     # 随机策略，用来核对本机环境
环境变量：CLEAR_ROOT（CLEAR 代码目录）、STABLEWM_HOME（数据目录）、INTACT_DEVICE（默认 cpu）、
INTACT_TRACE（可选，旁路记录每一步的状态和判定）、CLEAR_LEWM_CPU_THREADS（CLEAR 自己读取，默认 1）。
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

REPO = Path(os.environ['INTACT_REPO'])
DATA = Path(os.environ['STABLEWM_HOME'])
CLEAR = Path(os.environ.get('CLEAR_ROOT', DATA / 'downloads' / 'clear-lewm-v0.8'))
DEVICE = os.environ.get('INTACT_DEVICE', 'cpu')

os.environ.setdefault('MUJOCO_GL', 'glfw')
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
sys.dont_write_bytecode = True

import torch  # noqa: E402

_module_to = torch.nn.Module.to


def _to(self, *args, **kwargs):
    args = tuple(DEVICE if isinstance(a, str) and a.startswith('cuda') else a for a in args)
    if isinstance(kwargs.get('device'), str) and kwargs['device'].startswith('cuda'):
        kwargs['device'] = DEVICE
    return _module_to(self, *args, **kwargs)


torch.nn.Module.to = _to

sys.path.insert(0, str(CLEAR))
sys.path.insert(0, str(REPO))

from clear_lewm import runner  # noqa: E402

_compose = runner._compose_config


def _compose_on_device(*args, **kwargs):
    from omegaconf import open_dict

    cfg = _compose(*args, **kwargs)
    with open_dict(cfg.solver):
        cfg.solver.device = DEVICE
    return cfg


runner._compose_config = _compose_on_device

TRACE = os.environ.get('INTACT_TRACE')
if TRACE:
    # 只旁路记录每一步的状态和 CLEAR 的判定，不改变评测流程（与 mac_eval.py 相同）
    import numpy as np
    import stable_worldmodel as swm

    _run = swm.World._run

    def _traced(self, *args, on_step=None, **kwargs):
        first = lambda key: np.asarray(self.infos[key])[:, -1].copy()
        key = 'state' if 'state' in self.infos else 'proprio'
        log = {'state': [], 'action': [], 'terminated': []}
        if key in self.infos and f'goal_{key}' in self.infos:
            log['goal_state'], log['start_state'] = first(f'goal_{key}'), first(key)

        def hook(world):
            if on_step:
                on_step(world)
            if key in world.infos:
                log['state'].append(np.asarray(world.infos[key])[:, -1].copy())
            log['action'].append(np.asarray(world.infos['action'])[:, -1].copy())
            log['terminated'].append(np.asarray(world.terminateds).copy())

        out = _run(self, *args, on_step=hook, **kwargs)
        np.savez_compressed(TRACE, **{k: np.asarray(v) for k, v in log.items()})
        return out

    swm.World._run = _traced

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--policy', required=True)
parser.add_argument('--manifest', required=True)
parser.add_argument('--output', required=True)
known, _ = parser.parse_known_args()

if known.policy == 'random':
    # 随机策略不经过 INTACT 的任何代码，直接调用 CLEAR 的评测函数
    result = runner.evaluate_manifest(manifest_path=known.manifest, policy='random', output=known.output, cache_dir=DATA)
    print('CLEAR_RESULT random success_rate=%.2f' % result['metrics']['success_rate_percent'])
else:
    sys.argv = [str(REPO / 'clear_eval.py'), '--clear-root', str(CLEAR), '--cache-dir', str(DATA), '--strict-checkpoint', *sys.argv[1:]]
    runpy.run_path(str(REPO / 'clear_eval.py'), run_name='__main__')
