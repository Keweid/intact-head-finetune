"""在本机评测 LePlanner 公开的 PushT 控制器（arXiv 2609.13845，权重仓库 nottygian/Leplanner）。

评测流程照搬对方的 scripts/eval_controller.py：同一个环境、同样的预处理、同样的 WorldModelPolicy、
同样的成功判定。只有三处不同：
  1. 权重只按纯张量读取（weights_only=True），不执行文件里的任何代码；
  2. 底座从本地的 config.json 和 weights.pt 构建，不联网；
  3. 起点与目标可以换成 INTACT 官方评测抽到的那一批（--pairs intact），用来做同题比较。

对方的源码只导入读过的三个文件：controller.py、rollout.py、solver.py。

用法:
  python leplanner_eval.py --tag lp_theirs_rh1 --pairs theirs --seed 42 --receding-horizon 1
  python leplanner_eval.py --tag lp_rh5 --pairs intact --seed 200 --receding-horizon 5
"""
import os
import argparse
import json
import re
import sys
import time
import types
from pathlib import Path

import hdf5plugin  # noqa: F401
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from hydra.utils import instantiate
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

DATA = Path(os.environ['STUDY_DATA'])
LP = DATA / 'downloads' / 'leplanner'
CONTROLLER = LP / 'checkpoints' / 'Leplanner_Controller' / 'pusht' / 'controller.pt'
BASE = LP / 'checkpoints' / 'base_world_models' / 'pusht'
DATASET = DATA / 'datasets' / 'pusht_expert_train.h5'
INTACT_SIDECARS = DATA / 'intact_goal_pusht_s0_p77_v1' / 'runs' / 'base_rh5'

# 把对方的 code/ 目录当作包 lejepa_control 导入，但不执行它的 __init__.py（那会连带导入没读过的文件）。
package = types.ModuleType('lejepa_control')
package.__path__ = [str(LP / 'code')]
sys.modules['lejepa_control'] = package
from lejepa_control.controller import IterativeController  # noqa: E402
from lejepa_control.solver import ControllerSolver  # noqa: E402

# 官方 LeWM 权重用的是 transformers 4.x 的参数名，本机是 5.x。对照对方 world_model.py 里的同一张改名表。
VIT_RENAMES = (
    (r'^encoder\.encoder\.layer\.', 'encoder.layers.'),
    (r'\.attention\.attention\.query\.', '.attention.q_proj.'),
    (r'\.attention\.attention\.key\.', '.attention.k_proj.'),
    (r'\.attention\.attention\.value\.', '.attention.v_proj.'),
    (r'\.attention\.output\.dense\.', '.attention.o_proj.'),
    (r'\.intermediate\.dense\.', '.mlp.fc1.'),
    (r'(\.layers\.\d+)\.output\.dense\.', r'\1.mlp.fc2.'),
)


def load_lewm():
    model = instantiate(json.loads((BASE / 'config.json').read_text()))
    state = torch.load(BASE / 'weights.pt', map_location='cpu', weights_only=True)
    renamed = {}
    for key, value in state.items():
        for pattern, repl in VIT_RENAMES:
            key = re.sub(pattern, repl, key)
        renamed[key] = value
    model.load_state_dict(renamed, strict=True)
    return model.eval().requires_grad_(False)


def load_controller(latent_dim, refinements=None):
    ckpt = torch.load(CONTROLLER, map_location='cpu', weights_only=True)
    saved = ckpt['args']
    a_mean, a_std = torch.tensor(ckpt['action_mean']), torch.tensor(ckpt['action_std'])
    controller = IterativeController(
        latent_dim=latent_dim, horizon=saved['horizon'], refinements=saved['refinements'], width=saved['width'],
        depth=saved['depth'], heads=saved['heads'], dropout=saved['dropout'],
        action_center=(-a_mean / a_std), action_scale=(1.0 / a_std),
        no_latent_proj=saved.get('no_latent_proj', False), fused=saved.get('fused', False))
    controller.load_state_dict(ckpt['state_dict'], strict=True)
    controller.eval()
    if refinements is not None:
        controller.refinements = refinements
    return controller, ckpt


def img_transform(size=224):
    return transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                               transforms.Normalize(**spt.data.dataset_stats.ImageNet), transforms.Resize(size=size)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    p.add_argument('--pairs', choices=['theirs', 'intact'], required=True, help='theirs: 对方脚本的抽题方式；intact: INTACT 官方评测抽到的同一批题')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--num-eval', type=int, default=None)
    p.add_argument('--receding-horizon', type=int, default=1)
    p.add_argument('--refinements', type=int, default=None)
    p.add_argument('--goal-offset', type=int, default=25)
    p.add_argument('--eval-budget', type=int, default=50)
    args = p.parse_args()
    out = DATA / 'runs' / args.tag / f's{args.seed}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)

    dataset = swm.data.load_dataset(str(DATASET), keys_to_cache=['action', 'proprio', 'state'])
    ep_idx, step_idx = dataset.get_col_data('episode_idx'), dataset.get_col_data('step_idx')
    if args.pairs == 'theirs':
        num_eval = args.num_eval or 50
        episodes = np.unique(ep_idx)
        lengths = {e: step_idx[ep_idx == e].max() + 1 for e in episodes}
        max_start = np.array([lengths[e] for e in ep_idx]) - args.goal_offset - 1
        valid = np.nonzero(step_idx <= max_start)[0]
        picked = np.sort(valid[np.random.default_rng(args.seed).choice(len(valid), num_eval, replace=False)])
        eval_episodes, eval_starts = ep_idx[picked].tolist(), step_idx[picked].tolist()
    else:
        side = json.loads((INTACT_SIDECARS / f'pusht_direct_s{args.seed}.txt.json').read_text())
        assert side['evaluation_seed'] == args.seed and side['eval_budget' if 'eval_budget' in side else 'num_eval'] is not None
        eval_episodes, eval_starts = list(side['eval_episodes']), list(side['eval_start_steps'])
        num_eval = len(eval_episodes)

    world = swm.World(env_name='swm/PushT-v1', num_envs=num_eval, max_episode_steps=2 * args.eval_budget, image_shape=(224, 224))
    process = {}
    for col in ('action', 'proprio', 'state'):
        data = dataset.get_col_data(col)
        scaler = preprocessing.StandardScaler().fit(data[~np.isnan(data).any(axis=1)])
        process[col] = scaler
        if col != 'action':
            process[f'goal_{col}'] = scaler

    model = load_lewm()
    model.interpolate_pos_encoding = True
    config = swm.PlanConfig(horizon=5, receding_horizon=args.receding_horizon, action_block=5, history_len=model.predictor.num_frames)
    controller, ckpt = load_controller(model.predictor.input_dim, args.refinements)
    solver = ControllerSolver(model, controller, device='cpu')

    calls = {'n': 0, 'rows': 0, 'solves': 0, 'seconds': 0.0}
    inner = model.predictor.forward

    def counting(*a, **kw):
        calls['n'] += 1
        calls['rows'] += (a[0] if a else next(iter(kw.values()))).shape[0]
        return inner(*a, **kw)

    model.predictor.forward = counting
    base = type(solver)

    class Timed(base):
        def __call__(self, info_dict, init_action=None):
            t = time.time()
            result = base.__call__(self, info_dict, init_action)
            calls['solves'] += 1
            calls['seconds'] += time.time() - t
            if calls['solves'] == 1:
                calls['first_pixels'] = list(info_dict['pixels'].shape)
                calls['first_has_action_history'] = info_dict.get('action_history') is not None
            return result

    solver.__class__ = Timed
    policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process,
                                         transform={'pixels': img_transform(), 'goal': img_transform()}, history_keys=('pixels',))
    world.set_policy(policy)
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset, start_steps=eval_starts, goal_offset=args.goal_offset, eval_budget=args.eval_budget, episodes_idx=eval_episodes,
        callables=[{'method': '_set_state', 'args': {'state': {'value': 'state'}}},
                   {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}}])
    result = {
        'tag': args.tag, 'pairs': args.pairs, 'seed': args.seed, 'num_eval': num_eval, 'receding_horizon': args.receding_horizon,
        'refinements': controller.refinements, 'controller_step': ckpt['step'], 'controller_out': ckpt['args']['out'],
        'success_rate': float(metrics['success_rate']), 'episode_successes': [bool(x) for x in metrics['episode_successes'].tolist()],
        'eval_episodes': [int(x) for x in eval_episodes], 'eval_start_steps': [int(x) for x in eval_starts],
        'seconds': time.time() - t0, 'solve_seconds_per_episode': calls['seconds'] / num_eval,
        'predictor_rows_per_episode': calls['rows'] / num_eval, 'solver_calls': calls['solves'],
        'first_pixels': calls.get('first_pixels'), 'first_has_action_history': calls.get('first_has_action_history'),
    }
    out.write_text(json.dumps(result))
    print(json.dumps({k: v for k, v in result.items() if k not in ('episode_successes', 'eval_episodes', 'eval_start_steps')}))


if __name__ == '__main__':
    main()
