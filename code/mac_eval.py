"""在 Mac 上原样运行官方 eval.py。

官方脚本写死了 model.to("cuda")。这里不改官方仓库，只在运行时把
"cuda" 换成本机设备，其余流程（数据、采样、历史动作、成功判定）全部是官方代码。

用法（参数与 scripts/eval.sh 传给 eval.py 的一致）：
    python mac_eval.py --config-name=pusht solver=direct policy=<目录>/weights_epoch_1.pt seed=0 ...
"""
import os
import runpy
import sys
from pathlib import Path

REPO = Path(os.environ['INTACT_REPO'])
DEVICE = os.environ.get('INTACT_DEVICE', 'cpu')

os.environ.setdefault('MUJOCO_GL', 'glfw')
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')

import torch  # noqa: E402

_module_to = torch.nn.Module.to


def _to(self, *args, **kwargs):
    args = tuple(DEVICE if isinstance(a, str) and a.startswith('cuda') else a for a in args)
    if isinstance(kwargs.get('device'), str) and kwargs['device'].startswith('cuda'):
        kwargs['device'] = DEVICE
    return _module_to(self, *args, **kwargs)


torch.nn.Module.to = _to

TRACE = os.environ.get('INTACT_TRACE')
if TRACE:
    # 只旁路记录每一步的状态，不改变评测流程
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
sys.path.insert(0, str(REPO))

if os.environ.get('INTACT_ALIGN'):
    # 诊断用：官方 Direct 在内部想象未来时，较早几格的动作与潜变量错开了一位
    # （(z0, a_-1), (z1, a_0), (z2, a_2)）。这里改成训练时的对齐方式 (z_k, a_k)。
    import jepa

    def _aligned(self, embedding_history, action, action_history, history_size):
        actions = torch.cat([action_history, action[:, None]], dim=1)
        size = min(history_size, embedding_history.size(1))
        context = actions[:, 1:][:, -size:]
        prediction = self.predict(embedding_history[:, -size:], self.action_encoder(context))[:, -1:]
        return torch.cat([embedding_history, prediction], dim=1), actions

    jepa.JEPA.rollout_one_step = _aligned

if os.environ.get('INTACT_SWAP_FROM'):
    # 因果检验用（约定见 protocol_confirm.md“Cube：全新确认集与夹爪互换”）：
    # 每次规划时，被评测的模型和“供体”检查点各自从同一份输入独立算出计划；
    # 实际执行的计划里，INTACT_SWAP_DIMS 指定的通道（每步动作里的维度序号，逗号分隔）取自供体，其余取自被评测的模型。
    # 每个模型内部的想象仍然用它自己的完整计划。
    import jepa
    import stable_worldmodel as swm

    _donor = {}
    _swap_dims = [int(d) for d in os.environ.get('INTACT_SWAP_DIMS', '4').split(',')]
    _primitive = int(os.environ.get('INTACT_SWAP_PRIMITIVE', '5'))
    _get_action = jepa.JEPA.get_action

    def _swapped(self, info, horizon=1, prefix_actions=None):
        plan = _get_action(self, info, horizon=horizon, prefix_actions=prefix_actions)
        diagnostics = self.last_direct_diagnostics
        if 'model' not in _donor:
            donor = swm.wm.utils.load_pretrained(os.environ['INTACT_SWAP_FROM'])
            donor = donor.to(next(self.parameters()).device).eval()
            donor.requires_grad_(False)
            donor.interpolate_pos_encoding = True
            _donor['model'] = donor
        other = _get_action(_donor['model'], info, horizon=horizon, prefix_actions=prefix_actions)
        self.last_direct_diagnostics = diagnostics
        if plan.shape != other.shape or plan.shape[-1] % _primitive:
            raise RuntimeError(f'计划形状不符: {plan.shape} {other.shape}')
        mixed = plan.clone().unflatten(-1, (-1, _primitive))
        mixed[..., _swap_dims] = other.unflatten(-1, (-1, _primitive))[..., _swap_dims]
        return mixed.flatten(-2)

    jepa.JEPA.get_action = _swapped

if os.environ.get('INTACT_RENDER_FIX'):
    # 本机显卡校准：这台 Mac 渲染出的 3D 画面，背景明暗与数据集有 1-3 个灰度级的固定偏差
    # （物理状态逐位一致）。编码器对这种整体明暗偏差极其敏感。这里把事先量出的逐像素固定偏差
    # （300 帧「数据集画面 − 本机渲染」的中位数，与机械臂位置无关）加回去。偏差图由 calibrate_render.py 生成。
    import numpy as np
    from stable_worldmodel.envs.dmcontrol import dmcontrol as _dmc

    _offset = np.load(os.environ['INTACT_RENDER_FIX'])
    _render = _dmc.DMControlWrapper.render

    def _calibrated(self, *args, **kwargs):
        frame = np.asarray(_render(self, *args, **kwargs))
        if frame.shape != _offset.shape:
            return frame
        return np.clip(np.rint(frame.astype(np.float32) + _offset), 0, 255).astype(np.uint8)

    _dmc.DMControlWrapper.render = _calibrated

sys.argv = [str(REPO / 'eval.py'), *sys.argv[1:], f'solver.device={DEVICE}']
runpy.run_path(str(REPO / 'eval.py'), run_name='__main__')
