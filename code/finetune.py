"""在官方 PushT 数据上只微调动作头。编码器、预测器、动作编码器全部冻结，推理代码不变。

三种损失可按权重组合：
  native  官方原生做法：每一步都看真实潜变量和真实上一段动作（局部意图 + 目标意图）
  roll    按部署方式展开：只看起点，连续想象 5 段，动作头看到的是自己预测的状态和自己上一段的动作，
          每一段的输出仍向示范动作靠拢
  plan    同样展开，但要求想象出的终点潜变量贴近目标潜变量（把搜索要优化的量直接交给动作头）

用法示例:
  python finetune.py --name ft_native --w_native 1
  python finetune.py --name ft_roll   --w_native 1 --w_roll 1
  python finetune.py --name ft_plan   --w_native 1 --w_roll 1 --w_plan 1
"""
import os
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

REPO = Path(os.environ['INTACT_REPO'])
DATA = Path(os.environ['STUDY_DATA'])
sys.path.insert(0, str(REPO))

SKIP = 5          # 每段 5 个原始指令
FRAMES = 8        # 官方训练窗口：8 帧
SPAN = SKIP * FRAMES
OFFICIAL_SEEDS = (0, 1, 42)
DEV_SEEDS = tuple(range(100, 110))


def load_model(name):
    from hydra.utils import instantiate
    folder = DATA / 'checkpoints' / name
    model = instantiate(json.loads((folder / 'config.json').read_text()))
    model.load_state_dict(torch.load(folder / 'weights_epoch_1.pt', map_location='cpu', weights_only=True), strict=True)
    return model


def eval_rows(seed, step_idx, episode_idx, lengths, count=100, goal_offset=25):
    """复现官方 eval.py 对评测起点的抽样，返回数据行号。"""
    g = np.random.default_rng(seed)
    max_start = lengths[episode_idx] - goal_offset - 1
    valid = np.nonzero(step_idx <= max_start)[0]
    return np.sort(valid[g.choice(len(valid) - 1, size=count, replace=False)])


class Clips:
    def __init__(self, base, max_rows=None, exclude_seeds=OFFICIAL_SEEDS + DEV_SEEDS, dataset='pusht_expert_train', exclude_episodes=()):
        with h5py.File(DATA / 'datasets' / f'{dataset}.h5', 'r') as f:
            raw = f['action'][:]
            self.lengths = f['ep_len'][:].astype(np.int64)
            self.offsets = f['ep_offset'][:].astype(np.int64)
            step_idx = f['step_idx'][:]
            episode_idx = f['episode_idx' if 'episode_idx' in f else 'ep_idx'][:]
        # 用双精度算均值和标准差。单精度在两百多万行上累加会让标准差偏小约 0.12%，
        # 与官方评测（sklearn StandardScaler，双精度）用的刻度不一致。2026-12-17 代码审查后修正。
        finite = raw[~np.isnan(raw).any(axis=1)].astype(np.float64)
        self.mean = finite.mean(axis=0, keepdims=True)
        self.std = finite.std(axis=0, ddof=1, keepdims=True)
        self.nan_rows = int(np.isnan(raw).any(axis=1).sum())
        self.action = torch.from_numpy(((np.nan_to_num(raw, nan=0.0) - self.mean) / self.std).astype(np.float32))
        self.zero = torch.from_numpy((-self.mean / self.std).astype(np.float32))[0]
        latent_dir = DATA / 'latents' / base
        cached = int((latent_dir / 'z.done').read_text())
        rows = min(cached, max_rows or cached)
        self.z = torch.from_numpy(np.load(latent_dir / 'z.npy', mmap_mode='r')[:rows].copy())
        self.rows = rows

        held = set()
        for seed in exclude_seeds:
            held.update(episode_idx[eval_rows(seed, step_idx, episode_idx, self.lengths)].tolist())
        # 另外按示范编号直接排除（CLEAR 的题目清单按编号给出示范，不走官方的抽样）
        held.update(int(e) for e in exclude_episodes)
        self.held = np.array(sorted(held), dtype=np.int64)
        inside = (self.offsets + self.lengths) <= rows
        usable = inside & (self.lengths >= SPAN)
        train = usable.copy()
        train[self.held] = False
        self.train_eps = np.nonzero(train)[0]
        self.held_eps = np.nonzero(usable & ~train)[0]

    def sample(self, rng, batch, episodes):
        counts = self.lengths[episodes] - SPAN + 1
        cum = np.cumsum(counts)
        pick = rng.integers(0, cum[-1], size=batch)
        which = np.searchsorted(cum, pick, side='right')
        start = pick - (cum[which] - counts[which])
        return self.take(episodes[which], start)

    def take(self, episodes, start):
        g = torch.from_numpy(self.offsets[episodes] + start)
        start = torch.from_numpy(np.asarray(start))
        z = self.z[g[:, None] + SKIP * torch.arange(FRAMES)]
        a = self.action[g[:, None] + torch.arange(SPAN)].reshape(len(g), FRAMES, -1)
        # 起点之前的 5 个指令；不足的部分按官方做法用“原始零动作”补齐
        back = torch.arange(-SKIP, 0)
        real = (start[:, None] + back[None]) >= 0
        prev = self.action[(g[:, None] + back[None]).clamp(min=0)]
        prev = torch.where(real[..., None], prev, self.zero.expand_as(prev)).reshape(len(g), -1)
        return z, a, prev


def nll(mean, log_std, target):
    return 0.5 * ((target - mean).square() * torch.exp(-2 * log_std) + 2 * log_std).mean()


def native_loss(model, z, a, prev):
    """官方 paired_intent_action_loss：7 个转移，局部意图权重 0.1，目标意图权重 0.05。"""
    current = z[:, :-1]
    previous = torch.cat([prev[:, None], a[:, :-2]], dim=1)
    target = a[:, :-1]
    prev_emb = model.action_encoder(previous)
    local = z[:, 1:] - current
    goal = z[:, -1:] - current
    m1, s1 = model.intent_actor(current, local, prev_emb)
    m2, s2 = model.intent_actor(current, goal, prev_emb)
    return (0.1 * nll(m1, s1, target) + 0.05 * nll(m2, s2, target)) / 0.15


def aligned_step(model, embedding_history, action, action_history, history_size):
    """与 mac_eval.py 的 INTACT_ALIGN 相同：想象未来时让动作与潜变量按训练时的方式对齐。"""
    actions = torch.cat([action_history, action[:, None]], dim=1)
    size = min(history_size, embedding_history.size(1))
    prediction = model.predict(embedding_history[:, -size:], model.action_encoder(actions[:, 1:][:, -size:]))[:, -1:]
    return torch.cat([embedding_history, prediction], dim=1), actions


ALIGN = False


def unroll(model, z0, goal, prev, horizon, detach=False):
    """与官方 JEPA.get_action 的想象过程逐行相同，只是保留梯度并返回标准差。"""
    embeddings = z0[:, None]
    actions = prev[:, None]
    history = model.predictor.pos_embedding.size(1)
    means, stds = [], []
    for _ in range(horizon):
        current = embeddings[:, -1]
        intent = model.goal_intent(current, goal, 1)
        prev_emb = model.action_encoder(actions[:, -1:])[:, -1]
        mean, log_std = model.intent_actor(current, intent, prev_emb)
        means.append(mean)
        stds.append(log_std)
        # detach：动作头仍然看到自己想象出的状态和自己上一段的动作，但后面几段的误差
        # 不再沿着想象的状态回头去改前面的动作
        fed = mean.detach() if detach else mean
        if ALIGN:
            embeddings, actions = aligned_step(model, embeddings, fed, actions, history)
        else:
            embeddings, actions = model.rollout_one_step(embeddings, fed, actions, history)
    return torch.stack(means, 1), torch.stack(stds, 1), embeddings


DETACH = False


def roll_terms(model, z, a, prev, horizon, k0, need_plan=False):
    z0 = z[:, k0]
    goal = z[:, k0 + horizon]
    before = prev if k0 == 0 else a[:, k0 - 1]
    target = a[:, k0:k0 + horizon]
    mean, log_std, embeddings = unroll(model, z0, goal, before, horizon, detach=DETACH)
    bc = nll(mean, log_std, target)
    mse = (mean - target).square().mean()
    if DETACH and need_plan:
        embeddings = unroll(model, z0, goal, before, horizon)[2]
    plan = (embeddings[:, -1] - goal).square().mean()
    return bc, plan, mse


@torch.no_grad()
def report(model, clips, batches, horizon):
    out = {'native': [], 'roll_mse': [], 'plan': [], 'teacher_mse': []}
    for z, a, prev in batches:
        z, a, prev = z.to('mps'), a.to('mps'), prev.to('mps')
        out['native'].append(native_loss(model, z, a, prev).item())
        _, plan, mse = roll_terms(model, z, a, prev, horizon, 0)
        out['roll_mse'].append(mse.item())
        out['plan'].append(plan.item())
        prev_emb = model.action_encoder(torch.cat([prev[:, None], a[:, :-2]], 1))
        mean, _ = model.intent_actor(z[:, :-1], z[:, -1:] - z[:, :-1], prev_emb)
        out['teacher_mse'].append((mean - a[:, :-1]).square().mean().item())
    return {k: float(np.mean(v)) for k, v in out.items()}


def save(model, base, name):
    folder = DATA / 'checkpoints' / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / 'weights_epoch_1.pt')
    shutil.copy(DATA / 'checkpoints' / base / 'config.json', folder / 'config.json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--base', default='intact_goal_pusht_s0_p77_v1')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--updates', type=int, default=2000)
    p.add_argument('--saves', type=int, nargs='*', default=[])
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--w_native', type=float, default=0.0)
    p.add_argument('--w_roll', type=float, default=0.0)
    p.add_argument('--w_plan', type=float, default=0.0)
    p.add_argument('--max_rows', type=int, default=None)
    p.add_argument('--holdout_seeds', type=int, nargs='*', default=list(OFFICIAL_SEEDS + DEV_SEEDS), help='这些评测种子抽到的示范不参与微调')
    p.add_argument('--holdout_episodes', default=None, help='JSON 文件，其 episodes 字段列出的示范编号也不参与微调（CLEAR 的题目清单用到的示范）')
    p.add_argument('--dataset', default='pusht_expert_train')
    p.add_argument('--detach', action='store_true', help='展开训练时切断经过想象状态的反向传播')
    p.add_argument('--align', action='store_true', help='想象未来时使用对齐的动作上下文（评测时需设 INTACT_ALIGN=1）')
    args = p.parse_args()
    global ALIGN, DETACH
    ALIGN = args.align
    DETACH = args.detach

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    listed = json.loads(Path(args.holdout_episodes).read_text())['episodes'] if args.holdout_episodes else []
    clips = Clips(args.base, args.max_rows, tuple(args.holdout_seeds), args.dataset, tuple(listed))
    if set(listed) & set(clips.train_eps.tolist()):
        raise SystemExit('按编号排除的示范仍在训练集里')
    model = load_model(args.base).to('mps').eval().requires_grad_(False)
    model.intent_actor.requires_grad_(True)
    params = list(model.intent_actor.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.updates, eta_min=args.lr * 0.05)

    check_rng = np.random.default_rng(12345)
    held = [clips.sample(check_rng, 512, clips.held_eps) for _ in range(4)] if len(clips.held_eps) else []
    print(f'训练集 {len(clips.train_eps)} 条示范，留出 {len(clips.held_eps)} 条（共排除 {len(clips.held)} 条评测示范），'
          f'潜变量 {clips.rows} 行，含缺失动作 {clips.nan_rows} 行', flush=True)
    if held:
        print('微调前 留出集', json.dumps(report(model, clips, held, args.horizon)), flush=True)

    log = []
    start_time = time.time()
    max_k0 = FRAMES - 1 - args.horizon
    for update in range(1, args.updates + 1):
        z, a, prev = (t.to('mps') for t in clips.sample(rng, args.batch, clips.train_eps))
        loss = z.new_zeros(())
        parts = {}
        if args.w_native:
            parts['native'] = native_loss(model, z, a, prev)
            loss = loss + args.w_native * parts['native']
        if args.w_roll or args.w_plan:
            bc, plan, _ = roll_terms(model, z, a, prev, args.horizon, int(rng.integers(0, max_k0 + 1)), need_plan=bool(args.w_plan))
            parts['roll'], parts['plan'] = bc, plan
            loss = loss + args.w_roll * bc + args.w_plan * plan
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        log.append({'update': update, 'loss': loss.item(), 'grad': grad.item(), **{k: v.item() for k, v in parts.items()}})
        if update % 250 == 0 or update == args.updates:
            recent = {k: float(np.mean([r[k] for r in log[-250:] if k in r])) for k in ('loss', 'native', 'roll', 'plan', 'grad') if k in log[-1]}
            line = {'update': update, 'sec': round(time.time() - start_time), **{k: round(v, 5) for k, v in recent.items()}}
            if held and (update % 1000 == 0 or update == args.updates):
                line['held'] = {k: round(v, 5) for k, v in report(model, clips, held, args.horizon).items()}
            print(json.dumps(line), flush=True)
        if update in args.saves:
            save(model, args.base, f'{args.name}_u{update}')
    save(model, args.base, f'{args.name}_u{args.updates}')
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    code = {'finetune.py': digest(__file__), 'jepa.py': digest(REPO / 'jepa.py'), 'module.py': digest(REPO / 'module.py'),
            'base_weights': digest(DATA / 'checkpoints' / args.base / 'weights_epoch_1.pt')}
    stats = {'action_mean': clips.mean[0].tolist(), 'action_std': clips.std[0].tolist()}
    (DATA / 'checkpoints' / f'{args.name}_u{args.updates}' / 'train_log.json').write_text(
        json.dumps({'args': vars(args), 'holdout_episode_ids': listed, 'sha256': code, 'stats': stats, 'log': log}))
    print('已保存', f'{args.name}_u{args.updates}', flush=True)


if __name__ == '__main__':
    main()
