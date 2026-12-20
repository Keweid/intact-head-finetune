"""在 Mac 上原样运行 SADL 仓库的评测规程（eval/protocol.py）。

SADL 的 evaluate.py 会另起一个进程、写死用 CUDA 和 EGL。这里不改 SADL 的代码，在同一个进程里
用与 evaluate.py 完全相同的参数调用 eval/protocol.py，只在运行时把 "cuda" 换成本机设备。
抽题、动作历史（起点前 5 个原始动作，不足补零）、成功判定、求解器配置全部是 SADL 的代码。

用法:
  python mac_sadl_eval.py --checkpoint <data/checkpoints 下的目录名> --planner direct|guarded_a --seed 200 --work <输出目录>
输出: <work>/evaluation.txt.json（SADL 规程写出的完整记录），<work>/trace.npz（旁路记录的逐步状态）。
"""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

DATA = Path(os.environ['STUDY_DATA'])
CODE = Path(os.environ.get('SADL_CODE', DATA / 'downloads' / 'sadl-code'))
MODEL = CODE / 'src' / 'model'
DEVICE = os.environ.get('STUDY_DEVICE', 'cpu')

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--planner', choices=['direct', 'guarded_a'], required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--work', type=Path, required=True)
p.add_argument('--episodes', type=int, default=100)
p.add_argument('--task', default='pusht')
args = p.parse_args()
work = args.work.resolve()
work.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True
os.environ.setdefault('MUJOCO_GL', 'glfw')
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ['STABLEWM_HOME'] = str(DATA)
os.environ['WANDB_MODE'] = 'disabled'
# 与 evaluate.py 相同的规程说明：INTACT 看到起点之前 1 段（5 个原始动作）的真实历史。
spec = dict(history=dict(n_blocks=1, block_size=5), no_history_placeholder='nan', action_scaler=None, source_roots=[str(MODEL)])
(work / 'spec.json').write_text(json.dumps(spec))
os.environ['EVAL_SPEC'] = str(work / 'spec.json')
os.environ['INVERSE_QUERY_CONDITION_SOURCE'] = 'goal'
os.environ['INVERSE_DIRECT_TARGET_MODE'] = 'query'

import torch  # noqa: E402

_module_to = torch.nn.Module.to


def _to(self, *a, **k):
    a = tuple(DEVICE if isinstance(x, str) and x.startswith('cuda') else x for x in a)
    if isinstance(k.get('device'), str) and k['device'].startswith('cuda'):
        k['device'] = DEVICE
    return _module_to(self, *a, **k)


torch.nn.Module.to = _to

# 只旁路记录每一步的状态，不改变评测流程（与 mac_eval.py 相同）
import numpy as np  # noqa: E402
import stable_worldmodel as swm  # noqa: E402

_run = swm.World._run


def _traced(self, *a, on_step=None, **k):
    first = lambda key: np.asarray(self.infos[key])[:, -1].copy()
    log = {'state': [], 'action': [], 'terminated': []}
    if 'state' in self.infos and 'goal_state' in self.infos:
        log['goal_state'], log['start_state'] = first('goal_state'), first('state')

    def hook(world):
        if on_step:
            on_step(world)
        if 'state' in world.infos:
            log['state'].append(np.asarray(world.infos['state'])[:, -1].copy())
        log['action'].append(np.asarray(world.infos['action'])[:, -1].copy())
        log['terminated'].append(np.asarray(world.terminateds).copy())

    out = _run(self, *a, on_step=hook, **k)
    np.savez_compressed(work / 'trace.npz', **{key: np.asarray(v) for key, v in log.items()})
    return out


swm.World._run = _traced

sys.path.insert(0, str(MODEL))
sys.path.insert(0, str(CODE / 'eval'))
import planners  # noqa: E402  SADL 的求解器设置表

for stale in ('evaluation.txt', 'evaluation.txt.json', 'trace.npz'):
    (work / stale).unlink(missing_ok=True)
sys.argv = [str(CODE / 'eval' / 'protocol.py'), f'--config-path={MODEL / "config" / "eval"}', f'--config-name={args.task}',
            f'policy={args.checkpoint}/weights_epoch_1.pt', *planners.hydra_overrides(args.planner),
            'plan_config.receding_horizon=5', f'eval.num_eval={args.episodes}', f'seed={args.seed}',
            f'cache_dir={DATA}', f'output.filename={work / "evaluation.txt"}', '++eval.save_video=false',
            f'hydra.run.dir={work / "hydra"}', f'solver.device={DEVICE}']
os.chdir(MODEL)
runpy.run_path(str(CODE / 'eval' / 'protocol.py'), run_name='__main__')
