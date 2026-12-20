"""Export the fine-tuned action heads as small safetensors files.

Every fine-tuned checkpoint differs from its base checkpoint only in the tensors of `intent_actor`
(14 for the official INTACT models, 10 for the INTACT models released with SADL, where the head
shares a core with the predictor and only the head's own network is trained). This script checks
that claim tensor by tensor and writes just those tensors, plus a manifest with the checksums needed
to rebuild and verify the full checkpoints.

Usage: python tools/export_heads.py CHECKPOINT_DIR OUT_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

HEAD = 'intent_actor.'
WEIGHTS = 'weights_epoch_1.pt'
BASE_PREFIXES = ('intact_goal_', 'sadl_pusht_')  # official INTACT; SADL's INTACT as written by code/sadl_prepare.py


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def state_sha256(state):
    """Checksum of the tensors themselves, independent of how the file was serialised."""
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main():
    ckpt_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(d.name for d in ckpt_dir.iterdir() if (d / WEIGHTS).exists())
    load = lambda n: torch.load(ckpt_dir / n / WEIGHTS, map_location='cpu', weights_only=True)
    bases = {n: load(n) for n in names if n.startswith(BASE_PREFIXES)}
    manifest = {'format': 1, 'head_prefix': HEAD, 'weights_file': WEIGHTS, 'bases': {}, 'heads': {}}
    used = set()
    for name in names:
        if name in bases:
            continue
        state = load(name)
        log = ckpt_dir / name / 'train_log.json'
        declared = json.loads(log.read_text())['args'].get('base') if log.exists() else None
        matches = []
        for base_name, base in bases.items():
            if list(base) != list(state):
                continue
            if all(torch.equal(base[k], state[k]) for k in state if not k.startswith(HEAD)):
                matches.append(base_name)
        assert len(matches) == 1, (name, matches)
        base_name = matches[0]
        assert declared in (None, base_name), (name, declared, base_name)
        head = {k: v.contiguous() for k, v in state.items() if k.startswith(HEAD)}
        changed = sum(not torch.equal(bases[base_name][k], v) for k, v in head.items())
        save_file(head, str(out / f'{name}.safetensors'))
        manifest['heads'][name] = {
            'base': base_name,
            'head_file': f'{name}.safetensors',
            'head_file_sha256': file_sha256(out / f'{name}.safetensors'),
            'head_tensors': len(head),
            'head_tensors_changed': changed,
            'full_file_sha256': file_sha256(ckpt_dir / name / WEIGHTS),
            'full_file_bytes': (ckpt_dir / name / WEIGHTS).stat().st_size,
            'full_state_sha256': state_sha256(state),
        }
        used.add(base_name)
        print(f'{name}: base {base_name}, {changed}/{len(head)} head tensors changed, all others identical')
    for base_name in sorted(used):
        manifest['bases'][base_name] = {
            'file_sha256': file_sha256(ckpt_dir / base_name / WEIGHTS),
            'state_sha256': state_sha256(bases[base_name]),
        }
    manifest['torch_version'] = torch.__version__
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'wrote {len(manifest["heads"])} heads over {len(manifest["bases"])} bases')


if __name__ == '__main__':
    main()
