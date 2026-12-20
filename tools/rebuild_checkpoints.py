"""Rebuild the full fine-tuned checkpoints from the base weights and the released heads.

Usage: python tools/rebuild_checkpoints.py HEADS_DIR CHECKPOINT_DIR [--force]

CHECKPOINT_DIR must already contain the base checkpoints: the official INTACT ones, e.g.
CHECKPOINT_DIR/intact_goal_pusht_s0_p77_v1/weights_epoch_1.pt (see tools/fetch_official.sh), and, for
the three heads fine-tuned on SADL's INTACT models, CHECKPOINT_DIR/sadl_pusht_s3072 etc. as written
by code/sadl_prepare.py from the downloaded SADL weights. A base whose file bytes differ from the
recorded ones is accepted if its tensors match the recorded tensor checksum. Heads whose base is
missing are skipped.
For every head the script writes CHECKPOINT_DIR/<name>/weights_epoch_1.pt and verifies it:
  - tensor checksum (must match; exit status 1 otherwise)
  - file checksum (matches under the torch version recorded in the manifest; the evaluator's
    per-run records quote this file checksum)
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent))
from export_heads import file_sha256, state_sha256  # noqa: E402


def main():
    heads, ckpt_dir = Path(sys.argv[1]), Path(sys.argv[2])
    force = '--force' in sys.argv[3:]
    manifest = json.loads((heads / 'MANIFEST.json').read_text())
    weights = manifest['weights_file']
    bases, bad, same_bytes, skipped = {}, [], 0, 0
    for name, entry in manifest['heads'].items():
        base_name = entry['base']
        if base_name not in bases:
            path = ckpt_dir / base_name / weights
            if not path.exists():
                print(f'{name}: base checkpoint {base_name} not found, skipped')
                skipped += 1
                continue
            want = manifest['bases'][base_name]
            state = torch.load(path, map_location='cpu', weights_only=True)
            if file_sha256(path) != want['file_sha256']:
                assert state_sha256(state) == want['state_sha256'], f'{base_name}: not the base checkpoint this study used'
            bases[base_name] = state
        if base_name not in bases:
            continue
        assert file_sha256(heads / entry['head_file']) == entry['head_file_sha256'], entry['head_file']
        head = load_file(str(heads / entry['head_file']))
        state = {k: (head[k] if k in head else v) for k, v in bases[base_name].items()}
        assert len(head) == entry['head_tensors'] and all(k in state for k in head)
        target = ckpt_dir / name / weights
        if target.exists() and not force:
            print(f'{name}: {target} exists, not overwritten (use --force)')
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, target)
        ok_state = state_sha256(state) == entry['full_state_sha256']
        ok_file = file_sha256(target) == entry['full_file_sha256']
        same_bytes += ok_file
        if not ok_state:
            bad.append(name)
        print(f'{name}: tensors {"OK" if ok_state else "MISMATCH"}, file bytes {"identical" if ok_file else "differ"}')
    done = len(manifest['heads']) - skipped
    print(f'rebuilt {done}, tensor mismatches {len(bad)}, byte-identical files {same_bytes}, skipped {skipped}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
