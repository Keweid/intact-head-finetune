"""为官方发布的权重生成 load_pretrained 需要的 config.json（与 config/train/model/intact.yaml 一致）。"""
import os
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(os.environ['INTACT_REPO'])
target = Path(sys.argv[1])
action_dim = int(sys.argv[2])
root = OmegaConf.create({'img_size': 224, 'embed_dim': 192, 'history_size': 3,
                         'model': OmegaConf.load(REPO / 'config/train/model/intact.yaml')})
root.model.intent_mode = 'goal_displacement'
root.model.action_encoder.input_dim = action_dim
root.model.intent_actor.action_dim = action_dim
config = OmegaConf.to_container(root, resolve=True)['model']
(target / 'config.json').write_text(json.dumps(config, indent=2))
print('wrote', target / 'config.json')
