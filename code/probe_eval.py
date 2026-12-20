"""核对用：原样运行官方评测，同时把 Direct 第一次规划时动作头实际收到的输入存下来。

存下的内容：画面历史的形状、动作历史（数值）、起点潜变量、目标潜变量、输出的 5 段动作。
不改变评测流程。用法与 mac_eval.py 相同，另需环境变量 INTACT_PROBE=<输出 .npz>。
"""
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ['INTACT_REPO'])
sys.path.insert(0, str(REPO))
import jepa  # noqa: E402

_get_action = jepa.JEPA.get_action
_calls = []


def _probed(self, info, horizon=1, prefix_actions=None):
    plan = _get_action(self, info, horizon=horizon, prefix_actions=prefix_actions)
    if len(_calls) < 2:
        with torch.inference_mode():
            tensors = {k: v for k, v in info.items() if torch.is_tensor(v)}
            emb = self.encode({**tensors, 'action': self._coerce_action_history(
                tensors.get('action'), batch_size=info['pixels'].size(0), seq_len=info['pixels'].size(1),
                action_dim=self.get_action_dim(), device=plan.device, dtype=plan.dtype)})['emb']
            goal = self._encode_goal(info)
        _calls.append({'pixels_shape': np.array(info['pixels'].shape), 'action_history': info['action'].float().cpu().numpy(),
                       'emb': emb.cpu().numpy(), 'goal': goal.cpu().numpy(), 'plan': plan.cpu().numpy(),
                       'horizon': np.array(horizon), 'has_prefix': np.array(prefix_actions is not None),
                       'training_mode': np.array(self.training)})
        np.savez_compressed(os.environ['INTACT_PROBE'], **{f'{k}_{i}': v for i, c in enumerate(_calls) for k, v in c.items()})
    return plan


jepa.JEPA.get_action = _probed
runpy.run_path(str(Path(__file__).parent / 'mac_eval.py'), run_name='__main__')
