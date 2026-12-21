"""用实测核对实验代码的关键声明。每一项打印“通过”或“不符”，并给出数字。

用法: python verify.py
前提：已用 probe_eval.py 在 PushT 评测种子 200 上跑过一次（data/runs/probe_pusht/）。
"""
import json
import os
import re
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import finetune as ft  # noqa: E402

DATA = ft.DATA
RUNS = DATA / 'runs'
CKPT = DATA / 'checkpoints'


def show(ok, text):
    print(('通过  ' if ok else '不符  ') + text, flush=True)
    return ok


def check_frozen():
    """微调后的检查点里，只有动作头的参数与底座不同。"""
    print('\n[1] 微调只改了动作头')
    for folder in sorted(CKPT.glob('*_u[0-9]*')):
        log = folder / 'train_log.json'
        if not log.exists():
            continue
        base = json.loads(log.read_text())['args']['base']
        a = torch.load(CKPT / base / 'weights_epoch_1.pt', map_location='cpu', weights_only=True)
        b = torch.load(folder / 'weights_epoch_1.pt', map_location='cpu', weights_only=True)
        same_keys = list(a) == list(b)
        changed = [k for k in a if not torch.equal(a[k], b[k])]
        outside = [k for k in changed if not k.startswith('intent_actor.')]
        actor = [k for k in a if k.startswith('intent_actor.')]
        show(same_keys and not outside and changed,
             f'{folder.name}: 参数名一致={same_keys}  改动 {len(changed)}/{len(actor)} 个动作头张量  动作头之外改动 {len(outside)} 个')


def dataset_columns(name, keys):
    with h5py.File(DATA / 'datasets' / f'{name}.h5', 'r') as f:
        out = {k: f[k][:] for k in keys}
        out['episode_idx'] = f['episode_idx' if 'episode_idx' in f else 'ep_idx'][:]
        out['lengths'] = f['ep_len'][:].astype(np.int64)
        out['offsets'] = f['ep_offset'][:].astype(np.int64)
    return out


def match_rows(state, candidates):
    """把每个评测环境的起点状态对到数据行（最近邻），返回行号和最大偏差。"""
    d = np.abs(state[:, None, :] - candidates[None]).max(-1)
    return d.argmin(1), d.min(1).max()


def check_sampling(dataset, key, tags_seeds, after_first_step=False):
    """finetune.eval_rows 抽到的行，就是官方评测实际用的起点；因此排除的示范就是被评测的示范。

    after_first_step：轨迹记录器在 TwoRoom 上记下的 start_state 是环境被设到指定状态之前的随机位置，不能用。
    这时改用第 1 步之后的位置，按环境顺序与数据集起点逐个比较，容许一步之内的位移。
    """
    print(f'\n[2] 评测起点的复现（{dataset}）')
    cols = dataset_columns(dataset, [key, 'step_idx'])
    for tag, seed in tags_seeds:
        trace = np.load(RUNS / tag / f'trace_s{seed}.npz')
        rows = ft.eval_rows(seed, cols['step_idx'], cols['episode_idx'], cols['lengths'])
        if after_first_step:
            one_step = np.abs(cols[key][rows + 1] - cols[key][rows]).max()
            gap = np.abs(trace['state'][0] - cols[key][rows]).max(-1)
            shuffled = np.abs(trace['state'][0] - cols[key][rows[::-1]]).max(-1)
            show(gap.max() < 3 * max(one_step, 1.0),
                 f'{tag} 种子 {seed}: 第 1 步后的位置 对 数据集起点（按环境顺序），最大偏差 {gap.max():.2f}，中位 {np.median(gap):.2f}'
                 f'（示范里一步最多走 {one_step:.2f}；顺序打乱时中位偏差 {np.median(shuffled):.1f}）')
            continue
        index, worst = match_rows(trace['start_state'].astype(np.float64), cols[key][rows].astype(np.float64))
        goal_gap = np.abs(trace['goal_state'] - cols[key][rows[index] + 25]).max()
        distinct = len(set(index.tolist()))
        show(worst < 1e-4 and goal_gap < 1e-4 and distinct == len(rows),
             f'{tag} 种子 {seed}: 100 个起点全部对上 {distinct}/100  起点最大偏差 {worst:.2e}  25 步后目标最大偏差 {goal_gap:.2e}')
    return cols


def check_probe(cols):
    """官方 Direct 第一次规划时动作头实际收到的东西，与微调时喂给它的东西逐项比对。"""
    print('\n[3] 推理时动作头的真实输入 对 微调时的输入（PushT，评测种子 200，底座 0）')
    probe = np.load(RUNS / 'probe_pusht' / 'probe_s200.npz')
    trace = np.load(RUNS / 'probe_pusht' / 'trace_s200.npz')
    print(f"      画面历史形状 {probe['pixels_shape_0'].tolist()}  动作历史形状 {list(probe['action_history_0'].shape)}  "
          f"规划段数 {int(probe['horizon_0'])}  带前缀动作 {bool(probe['has_prefix_0'])}  模型处于训练模式 {bool(probe['training_mode_0'])}")
    rows = ft.eval_rows(200, cols['step_idx'], cols['episode_idx'], cols['lengths'])
    index, _ = match_rows(trace['start_state'].astype(np.float64), cols['state'][rows].astype(np.float64))
    rows = rows[index]

    clips = ft.Clips('intact_goal_pusht_s0_p77_v1', exclude_seeds=())
    emb, goal = torch.from_numpy(probe['emb_0'][:, -1]), torch.from_numpy(probe['goal_0'])
    cached, cached_goal = clips.z[rows], clips.z[rows + 25]
    step = (clips.z[rows + 5] - cached).norm(dim=1).mean().item()
    gap, goal_gap = (emb - cached).norm(dim=1), (goal - cached_goal).norm(dim=1)
    show(gap.mean().item() < 0.1 * step, f'起点潜变量：评测现场编码 对 缓存，平均距离 {gap.mean():.4f}（最大 {gap.max():.4f}；相隔 5 步的距离为 {step:.2f}）')
    show(goal_gap.max().item() < 0.1 * step, f'目标潜变量：评测现场编码 对 缓存中 25 步后的那一帧，最大距离 {goal_gap.max():.4f}')

    history = torch.from_numpy(probe['action_history_0'])
    last = history[:, -1]
    back = torch.arange(-ft.SKIP, 0)
    start = torch.from_numpy(cols['step_idx'][rows])
    real = (start[:, None] + back[None]) >= 0
    prev = clips.action[(torch.from_numpy(rows)[:, None] + back[None]).clamp(min=0)]
    prev = torch.where(real[..., None], prev, clips.zero.expand_as(prev)).reshape(len(rows), -1)
    zero = clips.zero.repeat(ft.SKIP)[None].expand_as(last)
    print(f'      上一段动作：评测给的 对 数据集里真实的上一段，平均绝对差 {(last - prev).abs().mean():.4f}；对“零动作”的差 {(last - zero).abs().mean():.4f}；'
          f'对全 0 的差 {last.abs().mean():.4f}')

    model = ft.load_model('intact_goal_pusht_s0_p77_v1').eval().requires_grad_(False)
    with torch.no_grad():
        mean, _, _ = ft.unroll(model, torch.from_numpy(probe['emb_0'][:, -1]), goal, last, int(probe['horizon_0']))
    plan = torch.from_numpy(probe['plan_0'])
    show((mean - plan).abs().max().item() < 1e-4, f'展开过程：finetune.unroll 的 5 段输出 对 官方 get_action 的输出，最大差 {(mean - plan).abs().max():.2e}（动作标准差约 1）')

    from sklearn import preprocessing
    with h5py.File(DATA / 'datasets' / 'pusht_expert_train.h5', 'r') as f:
        official = preprocessing.StandardScaler().fit(f['action'][:])
    rel = np.abs(clips.std[0] / official.scale_ - 1).max()
    show(rel < 1e-4 and np.abs(clips.mean[0] - official.mean_).max() < 1e-6,
         f'动作标准化：微调用的标准差 {clips.std[0].round(6).tolist()} 对 官方评测用的 {official.scale_.round(6).tolist()}，相对差 {100 * rel:.4f}%')
    raw = trace['action'][: ft.SKIP].transpose(1, 0, 2)                       # 环境实际执行的前 5 个原始指令
    alive = ~np.cumsum(trace['terminated'][: ft.SKIP], 0).astype(bool).T        # 已终止的环境不再执行规划出的动作
    restored = plan[:, 0].reshape(len(rows), ft.SKIP, -1).numpy() * official.scale_ + official.mean_
    gap = np.abs(raw - restored)[alive]
    show(gap.max() < 1e-4, f'执行的动作：规划的第 1 段按官方均值方差还原 对 环境实际执行的指令（未终止的步），最大差 {gap.max():.2e}')


def check_success_measure():
    """compare.py 用的成功判定（轨迹里任一步终止）与官方打印的 success_rate 一致。"""
    print('\n[4] 成功判定与官方一致')
    total = bad = 0
    for trace in sorted(RUNS.glob('*/trace_s*.npz')):
        seed = trace.stem.split('_s')[1]
        log = trace.parent / f's{seed}.log'
        if not log.exists():
            continue
        found = re.findall(r"'success_rate': ([0-9.]+)", log.read_text(errors='ignore'))
        if not found:
            continue
        mine = 100 * np.load(trace)['terminated'].any(0).mean()
        total += 1
        if abs(mine - float(found[-1])) > 1e-6:
            bad += 1
            print(f'      不一致 {trace.parent.name} 种子 {seed}: 轨迹 {mine:.1f} 官方 {found[-1]}')
    show(bad == 0, f'{total} 次评测中 {total - bad} 次与官方打印的成功率完全相同')


def check_pairing():
    """同一评测种子下，原始模型与微调后模型面对的是同一批起点和目标。"""
    print('\n[5] 配对：两组评测的起点和目标相同')
    pairs = [('base_rh5', 'ft_confirm'), ('base_s42', 'ft_s42'), ('base_s3072', 'ft_s3072'), ('base_rh5', 'guarded_base'),
             ('base_rh5', 'guarded_ft')]
    common = lambda a, b: sorted({p.stem.split('_s')[1] for p in (RUNS / a).glob('trace_s*.npz')}
                                 & {p.stem.split('_s')[1] for p in (RUNS / b).glob('trace_s*.npz')}, key=int)
    for a, b in pairs:
        worst = 0.0
        for seed in common(a, b):
            x, y = np.load(RUNS / a / f'trace_s{seed}.npz'), np.load(RUNS / b / f'trace_s{seed}.npz')
            worst = max(worst, np.abs(x['start_state'] - y['start_state']).max(), np.abs(x['goal_state'] - y['goal_state']).max())
        show(worst == 0, f'{a} 对 {b}: {len(common(a, b))} 个共同种子，起点与目标最大差 {worst:.1e}')
    a, b = 'tworoom_base_s0', 'tworoom_ft_s0'
    gaps = [np.abs(np.load(RUNS / a / f'trace_s{s}.npz')['state'][0] - np.load(RUNS / b / f'trace_s{s}.npz')['state'][0]).max() for s in common(a, b)]
    show(max(gaps) < 12, f'{a} 对 {b}: {len(gaps)} 个共同种子，第 1 步后的位置最大差 {max(gaps):.2f}（两个模型第 1 步动作不同，容许两步之内）')


def check_holdout():
    """各次微调的训练日志里记录的留出种子，覆盖了它被评测的全部种子。"""
    print('\n[6] 被评测的示范确实没有进入微调数据')
    plan = {'ft_confirm_u2000': ('ft_confirm', 'pusht_expert_train'), 'ft_s42_u2000': ('ft_s42', 'pusht_expert_train'),
            'ft_s3072_u2000': ('ft_s3072', 'pusht_expert_train'), 'ft_tworoom_s0_u2000': ('tworoom_ft_s0', 'tworoom')}
    for folder, (tag, dataset) in plan.items():
        args = json.loads((CKPT / folder / 'train_log.json').read_text())['args']
        evaluated = sorted(int(p.stem.split('_s')[1]) for p in (RUNS / tag).glob('trace_s*.npz'))
        missing = [s for s in evaluated if s not in args['holdout_seeds']]
        show(not missing and args.get('dataset', 'pusht_expert_train') == dataset,
             f'{folder}: 评测过的种子 {evaluated}  未列入留出的 {missing}  数据集 {args.get("dataset", "pusht_expert_train")}')


def index_columns(dataset):
    """抽样只需要每行的示范编号、步号和每条示范的长度。数据集删除后改用事先存下的索引。"""
    saved = DATA / 'calib' / f"index_{dataset.replace('/', '_')}.npz"
    path = DATA / 'datasets' / f'{dataset}.h5'
    if path.exists():
        with h5py.File(path, 'r') as f:
            out = {'step': f['step_idx'][:], 'episode': f['episode_idx' if 'episode_idx' in f else 'ep_idx'][:], 'lengths': f['ep_len'][:].astype(np.int64)}
        if not saved.exists():
            np.savez_compressed(saved, **out)
        return out, '数据集'
    if saved.exists():
        z = np.load(saved)
        return {k: z[k] for k in z.files}, '存下的索引'
    if dataset == 'dmc/reacher_random':                      # 已删除；按当时查看到的结构重建：10,000 条示范，每条 201 行
        return {'step': np.tile(np.arange(201), 10000), 'episode': np.repeat(np.arange(10000), 201), 'lengths': np.full(10000, 201)}, '按 10,000 × 201 重建'
    return None, '缺失'


def sidecars(checkpoint, tag):
    out = {}
    for path in sorted((DATA / checkpoint / 'runs' / tag).glob('*_s*.txt.json')):
        d = json.loads(path.read_text())
        out[int(d['evaluation_seed'])] = d
    return out


def weights_digest(folder):
    """评测当时那个权重文件的校验和。

    原始文件在磁盘上时直接算。从发布的动作头还原出来的文件，张量逐位相同，但文件字节会因保存时的
    设备标记等而不同；这时改走清单：先确认磁盘上张量的校验和与清单一致，再取清单里记下的原始文件校验和。
    (Released heads rebuild tensor-identical checkpoints whose file bytes differ; in that case the
    original file checksum is taken from heads/MANIFEST.json after the tensor checksum is confirmed.)
    """
    import hashlib
    path = CKPT / folder / 'weights_epoch_1.pt'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = Path(os.environ.get('HEADS_MANIFEST', Path(__file__).resolve().parent.parent / 'heads' / 'MANIFEST.json'))
    if not manifest.exists():
        return digest
    entry = json.loads(manifest.read_text())['heads'].get(folder)
    if entry is None or entry['full_file_sha256'] == digest:
        return digest
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
    from export_heads import state_sha256
    state = torch.load(path, map_location='cpu', weights_only=True)
    return entry['full_file_sha256'] if state_sha256(state) == entry['full_state_sha256'] else digest


def check_sidecars():
    """用官方评测自己写下的记录核对：评测的是哪个权重、抽了哪些题、两组是否同题、这些题是否进过微调。"""
    print('\n[8] 官方评测记录：权重、抽题、同题、留出')
    plan = [('ft_confirm_u2000', 'ft_confirm', 'base_rh5', 'pusht_expert_train'), ('ft_fixed_u2000', 'ft_fixed', 'base_rh5', 'pusht_expert_train'),
            ('ft_s42_u2000', 'ft_s42', 'base_s42', 'pusht_expert_train'), ('ft_s3072_u2000', 'ft_s3072', 'base_s3072', 'pusht_expert_train'),
            *[(f'ft_s{b}_r{r}_u2000', f'ft_s{b}_r{r}', base, 'pusht_expert_train')
              for b, base in ((0, 'base_rh5'), (42, 'base_s42'), (3072, 'base_s3072')) for r in (1, 2)],
            ('ft_fixed_u2000', 'ft_fixed_rh1', 'base_rh1', 'pusht_expert_train'),
            ('ft_tworoom_s0_u2000', 'tworoom_ft_s0', 'tworoom_base_s0', 'tworoom'),
            ('ftroll_pusht_u2000', 'ftroll_pusht', 'base_rh5', 'pusht_expert_train'),
            # 确认题目上的 2×2（2026-12-20，第三份外部评审之后补做）
            ('c2x2_n_u2000', 'c2x2_n', 'base_rh5', 'pusht_expert_train'),
            ('c2x2_nr_u2000', 'c2x2_nr', 'base_rh5', 'pusht_expert_train'),
            ('ftroll_tworoom_u2000', 'ftroll_tworoom', 'tworoom_base_s0', 'tworoom'),
            ('cubefix_roll_u2000', 'cubefix_roll', 'cube_base_s0', 'ogbench/cube_single_expert'),
            ('cubefix_w025_u2000', 'cubefix_w025', 'cube_base_dev', 'ogbench/cube_single_expert'),
            ('cubefix_ref_u2000', 'cubefix_ref', 'cube_base_dev', 'ogbench/cube_single_expert'),
            ('ft_reacher_s0_u2000', 'reacher_cal_ft_s0', 'reacher_cal_base_s0', 'dmc/reacher_random'),
            ('ft_reacher_s0_u2000', 'reacher_ft_s0', 'reacher_base_s0', 'dmc/reacher_random'),
            ('ft_cube_s0_u2000', 'cube_ft_s0', 'cube_base_s0', 'ogbench/cube_single_expert'),
            # 回应外部评审的两组实验（2026-12-17）
            ('ft_align_u2000', 'ft_align', 'base_align', 'pusht_expert_train'),
            ('ft_align_u2000', 'ft_align_off', 'base_rh5', 'pusht_expert_train'),
            ('ft_align_u2000', 'ft_align_rh1', 'base_rh1', 'pusht_expert_train'),
            ('ft_fixed_u2000', 'ft_fixed_evalalign', 'base_align', 'pusht_expert_train'),
            ('cubeconf_main_u2000', 'cubeconf_main', 'cubeconf_base', 'ogbench/cube_single_expert'),
            ('cubeconf_roll_u2000', 'cubeconf_roll', 'cubeconf_base', 'ogbench/cube_single_expert'),
            ('cubeconf_main_u2000', 'cubeswap_rescue', 'cubeconf_base', 'ogbench/cube_single_expert'),
            ('cubefix_ref_u2000', 'cubeswap_rescue_dev', 'cube_base_dev', 'ogbench/cube_single_expert'),
            ('ft_cube_s0_u2000', 'cubeswap_rescue_orig', 'cube_base_s0', 'ogbench/cube_single_expert')]
    for folder, tag, base_tag, dataset in plan:
        args = json.loads((CKPT / folder / 'train_log.json').read_text())['args']
        cols, source = index_columns(dataset)
        mine = sidecars(folder, tag)
        base = sidecars(args['base'], base_tag)
        digest = weights_digest(folder)
        weights_ok = all(d['checkpoint_audit']['sha256'] == digest and d['checkpoint_audit']['state_dict_load'] == 'strict' for d in mine.values())
        same = all(mine[s]['eval_episodes'] == base[s]['eval_episodes'] and mine[s]['eval_start_steps'] == base[s]['eval_start_steps'] for s in mine if s in base)
        shared = len([s for s in mine if s in base])
        held = set()
        for seed in args['holdout_seeds']:
            held.update(cols['episode'][ft.eval_rows(seed, cols['step'], cols['episode'], cols['lengths'])].tolist())
        reproduced = leaked = 0
        for seed, d in mine.items():
            rows = ft.eval_rows(seed, cols['step'], cols['episode'], cols['lengths'])
            reproduced += sorted(zip(cols['episode'][rows].tolist(), cols['step'][rows].tolist())) == sorted(zip(d['eval_episodes'], d['eval_start_steps']))
            leaked += len(set(d['eval_episodes']) - held)
        show(weights_ok and same and reproduced == len(mine) and leaked == 0 and len(mine) > 0,
             f'{tag}: {len(mine)} 次评测  权重校验和一致={weights_ok}  与 {base_tag} 同题 {shared} 个种子={same}  '
             f'抽题复现 {reproduced}/{len(mine)}  进过微调的被评测示范 {leaked} 条（索引来源：{source}）')


def check_review():
    """回应外部评审的两组实验：评测开关、对齐微调的设置、互换评测框架的自检、互换评测的同题与留出。"""
    print('\n[9] 动作历史对齐对照与 Cube 夹爪互换')
    switch = lambda tag: sorted({re.search(r'INTACT_ALIGN=(\S*) .*?INTACT_SWAP_FROM=(\S*) INTACT_SWAP_DIMS=(\S*) CKPT=(\S+) exit=(\d+)', line).groups()
                                 if 'INTACT_SWAP_FROM' in line else (re.search(r'INTACT_ALIGN=(\S*) ', line).group(1), '', '', re.search(r'CKPT=(\S+)', line).group(1), re.search(r'exit=(\d+)', line).group(1))
                                 for path in (RUNS / tag).glob('s*.log') for line in path.read_text(errors='replace').splitlines() if line.startswith('[run_official]')})
    base_p, base_c = 'intact_goal_pusht_s0_p77_v1', 'intact_goal_cube_s0_p77_v1'
    w = lambda name: f'{name}/weights_epoch_1.pt'
    expect = {'base_align': ('1', '', '', base_p), 'ft_align': ('1', '', '', 'ft_align_u2000'), 'ft_align_off': ('', '', '', 'ft_align_u2000'),
              'ft_align_rh1': ('1', '', '', 'ft_align_u2000'), 'ft_fixed_evalalign': ('1', '', '', 'ft_fixed_u2000'),
              'cubeconf_base': ('', '', '', base_c), 'cubeconf_main': ('', '', '', 'cubeconf_main_u2000'), 'cubeconf_roll': ('', '', '', 'cubeconf_roll_u2000'),
              'cubeswap_rescue': ('', w(base_c), '4', 'cubeconf_main_u2000'), 'cubeswap_induce': ('', w('cubeconf_main_u2000'), '4', base_c),
              'cubeswap_rescue_dev': ('', w(base_c), '4', 'cubefix_ref_u2000'), 'cubeswap_induce_dev': ('', w('cubefix_ref_u2000'), '4', base_c),
              'cubeswap_rescue_orig': ('', w(base_c), '4', 'ft_cube_s0_u2000'), 'cubeswap_induce_orig': ('', w('ft_cube_s0_u2000'), '4', base_c)}
    for tag, want in expect.items():
        got = switch(tag)
        traces = len(list((RUNS / tag).glob('trace_s*.npz')))
        show(got == [want + ('0',)] and traces > 0, f'{tag}: {traces} 次评测  对齐开关={want[0] or "关"}  通道供体={want[1] or "无"}  通道={want[2] or "无"}  被评测的检查点={want[3]}  日志一致={got == [want + ("0",)]}')

    a = json.loads((CKPT / 'ft_fixed_u2000' / 'train_log.json').read_text())['args']
    b = json.loads((CKPT / 'ft_align_u2000' / 'train_log.json').read_text())['args']
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    show(differ == ['align', 'name'] and b['align'] is True, f'ft_align 与 ft_fixed 的微调设置只差: {differ}')
    # 确认题目上的 2×2：四个格子的微调设置只差损失权重（两个新格子的训练记录多一个没有用到的 holdout_episodes 选项）
    cells = {name: json.loads((CKPT / f'{name}_u2000' / 'train_log.json').read_text())['args'] for name in ('c2x2_n', 'c2x2_nr', 'ft_fixed', 'ftroll_pusht')}
    weights = {name: (c['w_native'], c['w_roll'], c['w_plan']) for name, c in cells.items()}
    same = all(sorted(k for k in set(c) | set(a) if c.get(k) != a.get(k) and k not in ('name', 'w_roll', 'w_plan', 'holdout_episodes')) == [] for c in cells.values())
    show(same and weights == {'c2x2_n': (1.0, 0.0, 0.0), 'c2x2_nr': (1.0, 1.0, 0.0), 'ft_fixed': (1.0, 0.0, 1.0), 'ftroll_pusht': (1.0, 1.0, 1.0)}
         and all(c.get('holdout_episodes') is None for c in cells.values()),
         f'确认题目 2×2 的四个动作头：除名称和损失权重外设置相同={same}；权重（原生, 展开模仿, 终点）{weights}')
    for main in ('cubeconf_main_u2000', 'cubeconf_roll_u2000'):
        args = json.loads((CKPT / main / 'train_log.json').read_text())['args']
        show(set(range(300, 310)) <= set(args['holdout_seeds']) and args['seed'] == 0 and args['updates'] == 2000,
             f'{main}: 留出种子含 300 到 309={set(range(300, 310)) <= set(args["holdout_seeds"])}  权重 原生 {args["w_native"]} 展开模仿 {args["w_roll"]} 终点 {args["w_plan"]}')

    ref = np.load(RUNS / 'cubefix_ref' / 'trace_s100.npz')
    for tag, what in (('cubeswap_check_self', '供体与被评测模型相同'), ('cubeswap_check_all', '5 个通道全部取自供体（被评测的是原始模型）')):
        z = np.load(RUNS / tag / 'trace_s100.npz')
        show(np.array_equal(z['action'], ref['action']) and np.array_equal(z['terminated'], ref['terminated']), f'互换框架自检，{what}: 与 cubefix_ref 的普通评测逐位相同')

    cols, source = index_columns('ogbench/cube_single_expert')
    for tag, donor, base_tag in (('cubeswap_induce', 'cubeconf_main_u2000', 'cubeconf_base'), ('cubeswap_induce_dev', 'cubefix_ref_u2000', 'cube_base_dev'),
                                 ('cubeswap_induce_orig', 'ft_cube_s0_u2000', 'cube_base_s0')):
        mine, base = sidecars(base_c, tag), sidecars(base_c, base_tag)
        same = all(mine[s]['eval_episodes'] == base[s]['eval_episodes'] and mine[s]['eval_start_steps'] == base[s]['eval_start_steps'] for s in mine)
        held = set()
        for seed in json.loads((CKPT / donor / 'train_log.json').read_text())['args']['holdout_seeds']:
            held.update(cols['episode'][ft.eval_rows(seed, cols['step'], cols['episode'], cols['lengths'])].tolist())
        leaked = sum(len(set(d['eval_episodes']) - held) for d in mine.values())
        show(same and leaked == 0 and len(mine) > 0, f'{tag}: {len(mine)} 次评测  与 {base_tag} 同题={same}  进过供体微调的被评测示范 {leaked} 条（索引来源：{source}）')


def check_offline():
    """外部审稿（2026-12-18）指出一处不符后加的检查：离线测量用的片段必须来自被测动作头微调时排除的示范；
    Cube 关键窗口统计依赖官方评测记录与轨迹文件逐局同序。"""
    print('\n[10] 离线测量的留出示范；Cube 关键窗口所用记录的逐局顺序')
    holdout = lambda name: set(json.loads((CKPT / name / 'train_log.json').read_text())['args'].get('holdout_seeds') or ())
    text = (RUNS / 'ft_logs' / 'term_vs_demo.log').read_text()
    blocks = re.findall(r'^(\S+)  留出示范 (\d+) 条.*\n  留出种子[^:]*: \[([^\]]*)\]\n((?:  .*\n?)*)', text, flags=re.M)
    show(len(blocks) == 2, f'term_vs_demo.log 里有 {len(blocks)} 个数据集的测量，每个都写明了留出种子')
    for dataset, demos, seeds, body in blocks:
        seeds = {int(x) for x in seeds.split(',')}
        heads = re.findall(r'^  (\S+_u\d+): 均值', body, flags=re.M)
        bad = [h for h in heads if not seeds <= holdout(h)]
        show(heads and not bad, f'论文表 12，{dataset}: {int(demos)} 条留出示范（{len(seeds)} 个评测种子），被测动作头 {heads}，其中微调时没有全部排除这些种子的: {bad or "无"}')
    import cube_sens
    name = re.search(r'微调模型 (\S+)', (RUNS / 'ft_logs' / 'cube_sens.log').read_text()).group(1)
    show(set(cube_sens.HOLD) <= holdout(name), f'Cube 敏感度测量: {len(cube_sens.HOLD)} 个留出种子都在 {name} 的排除名单里')
    # 两项 Cube 离线测量（最早的诊断、夹爪欠闭合统计）在 2026-12-20 改为只用各个被测动作头共同排除的示范，这里核对日志里写明的种子
    for log, what in (('cube_diag_common.log', 'Cube 最早的诊断（cube_diag.py）'), ('cube_gripper.log', 'Cube 夹爪欠闭合统计（cube_gripper.py，论文表 11）')):
        body = (RUNS / 'ft_logs' / log).read_text()
        seeds = set(json.loads(re.search(r'共同排除的评测种子: (\[[^\]]*\])', body).group(1)))
        heads = sorted(set(re.findall(r'^ +(\S+_u\d+) ', body, flags=re.M)))
        bad = [h for h in heads if not seeds <= holdout(h)]
        show(heads and seeds and not bad, f'{what}: 用 {len(seeds)} 个评测种子抽到的留出示范，被测动作头 {heads}，其中微调时没有全部排除这些种子的: {bad or "无"}')
    import cube_window
    for label, seeds, base_tag, checkpoint, tuned_tag, *_ in cube_window.SETS:
        same = 0
        for seed in seeds:
            for ckpt, tag in ((cube_window.BASE, base_tag), (checkpoint, tuned_tag)):
                _, _, ok = cube_window.record(ckpt, tag, seed)
                same += np.array_equal(ok, np.load(RUNS / tag / f'trace_s{seed}.npz')['terminated'].any(0))
        show(same == 2 * len(seeds), f'关键窗口，{label}: 官方记录的逐局成败与轨迹文件逐局相同 {same}/{2 * len(seeds)} 次评测')


def check_nan(dataset):
    if not (DATA / 'datasets' / f'{dataset}.h5').exists():
        print(f'      {dataset}: 数据集已删除，跳过')
        return
    with h5py.File(DATA / 'datasets' / f'{dataset}.h5', 'r') as f:
        nan = np.isnan(f['action'][:]).any(1)
        step = f['step_idx'][:]
        lengths = f['ep_len'][:]
        episode = f['episode_idx' if 'episode_idx' in f else 'ep_idx'][:]
    at_last = (step[nan] == lengths[episode[nan]] - 1).mean() if nan.any() else float('nan')
    print(f'      {dataset}: 缺失动作 {int(nan.sum())} 行，其中位于示范最后一步的占 {100 * at_last:.1f}%')


if __name__ == '__main__':
    check_frozen()
    cols = check_sampling('pusht_expert_train', 'state', [('base_rh5', 200), ('base_rh5', 0), ('ft_confirm', 205), ('base_s42', 42)])
    check_probe(cols)
    check_sampling('tworoom', 'proprio', [('tworoom_base_s0', 200), ('tworoom_ft_s0', 207)], after_first_step=True)
    check_success_measure()
    check_pairing()
    check_holdout()
    check_sidecars()
    check_review()
    check_offline()
    print('\n[7] 缺失动作的位置')
    for name in ('tworoom', 'ogbench/cube_single_expert'):
        check_nan(name)
