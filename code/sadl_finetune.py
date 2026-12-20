"""在 SADL 版 INTACT 上只微调动作头。做法与 finetune.py 完全相同（同一份代码），只是模型类换成 SADL 的。

SADL 版里预测器和动作头共用一个核心（shared_core）。这里只训练动作头自己的参数 intent_actor.net，
共用核心、编码器、预测器的输出层、动作编码器全部冻结，所以世界模型的预测一点不变。

用法与 finetune.py 相同，例如:
  python sadl_finetune.py --name sadlft_s3072 --base sadl_pusht_s3072 --w_native 1 --w_plan 1 --holdout_seeds ... --holdout_episodes ...
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import finetune as ft  # noqa: E402

CODE = ft.DATA / 'downloads' / 'sadl-code' / 'src' / 'model'
sys.path.remove(str(ft.REPO))
sys.path.insert(0, str(CODE))
ft.REPO = CODE  # 训练记录里的 jepa.py、module.py 校验和取自 SADL 的代码

_load = ft.load_model


def load_model(name):
    model = _load(name)
    if type(model).__module__ != 'shared_model' or 'sadl-code' not in sys.modules['jepa'].__file__:
        raise SystemExit('载入的不是 SADL 的模型代码')
    names = [k for k, _ in model.intent_actor.named_parameters()]
    if not names or any(not k.startswith('net.') for k in names):
        raise SystemExit(f'动作头的可训练参数不是预期的 intent_actor.net: {names[:5]}')
    return model


ft.load_model = load_model

if __name__ == '__main__':
    ft.main()
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    folder = ft.DATA / 'checkpoints' / f"{args['--name']}_u{args.get('--updates', '2000')}"
    log = json.loads((folder / 'train_log.json').read_text())
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log['sha256'].update({'sadl_finetune.py': digest(__file__), 'shared_model.py': digest(CODE / 'shared_model.py')})
    log['model_code'] = str(CODE)
    log['trained_parameters'] = 'intent_actor.net'
    # 微调前后逐项比较：除动作头外的所有权重必须一字未改
    import torch
    base = torch.load(ft.DATA / 'checkpoints' / log['args']['base'] / 'weights_epoch_1.pt', map_location='cpu', weights_only=True)
    tuned = torch.load(folder / 'weights_epoch_1.pt', map_location='cpu', weights_only=True)
    changed = sorted(k for k in base if not torch.equal(base[k], tuned[k]))
    outside = [k for k in changed if not k.startswith('intent_actor.net.')]
    log['changed_tensors'] = len(changed)
    (folder / 'train_log.json').write_text(json.dumps(log))
    print(f'微调后有变化的张量 {len(changed)} 个，其中动作头以外的 {len(outside)} 个', flush=True)
    if outside or set(base) != set(tuned):
        raise SystemExit('动作头以外的权重发生了变化')
