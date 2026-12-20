# Provenance and attribution

This repository contains original code and experimental records for a study that fine-tunes the
action head of released INTACT models. It builds on, and does not redistribute, the following work.

- **INTACT** - Junhan Sun et al., "INTACT: Isomorphic Intent-to-Action Learning for Search-Free
  World Models", arXiv:2607.26056. Code: <https://github.com/zju3dv/INTACT-JEPA> (MIT), used at
  commit `f090746`. Weights: <https://huggingface.co/INTACT-JEPA/INTACT>. The scripts here import
  INTACT's `jepa.py`, `module.py` and `eval.py` from a local checkout at run time. The Hydra
  configuration snapshots under `data/runs/*/hydra_*/` were written by INTACT's evaluator from its
  own configuration files.
- **LeWorldModel** - Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun and Randall
  Balestriero, arXiv:2603.19312. Code: <https://github.com/lucas-maes/le-wm> (MIT). Datasets:
  <https://huggingface.co/collections/quentinll/lewm>.
- **stable-worldmodel** - <https://github.com/galilai-group/stable-worldmodel>.
- **LePlanner** - Saksham Bansal, Om Naphade, Chayan Aggarwal and Vrishin M, arXiv:2609.13845.
  Public controller and code: <https://huggingface.co/nottygian/Leplanner>. `code/leplanner_eval.py`
  loads three of its source files from a local download; none of its code or weights is included
  here. The records under `data/runs/lp_*` are outputs of running that controller locally.
- **CLEAR-LeWM** - Junhan Sun, Hao Zhao and Guofeng Zhang. Code and manifests:
  <https://github.com/DavidSunok/CLEAR-LeWM> (MIT), used at commit
  `ea27f4d6f469242e451ad30c93958fabdc45d129` (version 0.8), the commit that INTACT's `clear_eval.py`
  pins. `code/mac_clear_eval.py` runs it from an unmodified local checkout; none of its code or
  canonical manifests is included here. The manifests under `data/clear_manifests/` were produced by
  calling its generator on other seeds and are not CLEAR-LeWM's official manifests. The records under
  `data/runs/clear/` were written by its evaluator.
- **SADL** - Junhan Sun, Yigui Feng, Mingzhe Liu, Haoyan Xu, Lei Ye, Ziqi Han, Hanru Bai, Yanzhao
  Zhang, Hao Zhao and Guofeng Zhang, "SADL: On the Demand-Supply Geometry of Representation
  Collapse", arXiv:2611.21596. Code: <https://github.com/zju3dv/SADL> (MIT), used at commit
  `dc19e23`. Weights: <https://huggingface.co/DavidSunok/SADL>. The `sadl_*` scripts import its model
  and evaluation code from a local checkout at run time; none of its code or weights is included
  here. `data/checkpoints/sadl_pusht_s*/config.json` and the training settings quoted in
  `source.json` are taken from the downloaded checkpoints. The Hydra snapshots and
  `evaluation.txt.json` files under `data/runs/sadl*/` were written by its evaluation protocol.

The fine-tuned action heads released with this repository are derived from the official INTACT
checkpoints and, for the three `sadlft_s*` heads, from the INTACT checkpoints released with SADL:
each contains only the tensors of `intent_actor` (14, or 10 for the SADL models), and is useless
without the corresponding base checkpoint. Third-party datasets, simulator assets and model checkpoints are
not relicensed by this repository; consult each artifact's own terms.

This work was carried out with the assistance of Claude Fable 5.2 (Anthropic); see the README.
