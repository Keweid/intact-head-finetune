# Head-only fine-tuning for search-free INTACT control

Code, per-episode evidence and fine-tuned action heads for the preprint
*Head-Only Fine-Tuning for Search-Free INTACT Control: Gains and Failure Modes of Terminal Latent
Supervision* ([paper/main.pdf](paper/main.pdf)).

[INTACT](https://github.com/zju3dv/INTACT-JEPA) trains an action head jointly with a JEPA world model
and controls a robot with no search at test time. We fine-tune **only that action head** (2.9M of 21M parameters, about ten
minutes on a laptop once latents are cached) by unrolling it through the frozen predictor as at
deployment, with one added loss that pulls the imagined terminal latent towards the goal latent. The
inference code is unchanged.

Training a controller through a frozen world model with a latent goal objective is not new (the
paper's related-work section lists the prior systems). What is here is the effect of doing it to an
already-trained INTACT head, measured on the same episodes, an analysis of where the gain comes from,
an analysis of where the objective fails, and a replication under a second evaluator and on
independently trained models that shows what the PushT gain consists of.

## Results in one table

Zero-search success rate, paired by episode, 95% bootstrap intervals. Rows use the official INTACT
evaluation and the officially released models unless they say otherwise.

| Setting | Episodes | Base | Fine-tuned | Difference (pp) |
|---|---:|---:|---:|---:|
| PushT, confirmation on fresh episodes | 1,000 | 88.8 | 92.5 | +3.7 [+2.1, +5.3] |
| PushT, three official base models pooled | 3 × 1,000 | 88.5 | 92.5 | +4.0 [+2.8, +5.2] |
| PushT, nine fine-tuning runs pooled (three per base model) | 9 × 1,000 | 88.5 | 92.4 | +3.9 [+2.8, +5.1] |
| PushT, CLEAR-LeWM v0.8 Moderate tier (official success test, initially solved pairs removed), three base models | 3 × 1,300 | 88.1 | 92.5 | +4.4 [+3.4, +5.4] |
| PushT, CLEAR-LeWM v0.8 Strict tier (block only, 10 px and 10°, held three steps), three base models | 3 × 1,300 | 77.5 | 78.7 | +1.2 [+0.03, +2.4]; second pass +1.1 [−0.1, +2.3]: not distinguishable |
| PushT, three INTACT models released with SADL (independently trained, different architecture) | 3 × 1,000 | 86.9 | 90.3 | +3.4 [+2.3, +4.5] |
| PushT, fine-tuned zero-search vs. original + official search | 1,000 | 93.4 (search) | 92.5 | −0.9 [−2.4, +0.6] |
| PushT, vs. public LePlanner controller, replan every 5 blocks | 1,000 | 89.3 (LePlanner) | 92.5 | +3.2 [+1.2, +5.3] |
| PushT, vs. public LePlanner controller, replan every block | 1,000 | 92.4 (LePlanner) | 94.0 | +1.6 [−0.3, +3.6] |
| TwoRoom | 1,000 | 97.2 | 99.7 | +2.5 [+1.5, +3.6] |
| Reacher (calibrated rendering) | 1,000 | 98.7 | 99.2 | +0.5 [−0.1, +1.1] |
| PushT, action history aligned in fine-tuning and evaluation (control) | 1,000 | 89.3 | 93.2 | +3.9 [+2.5, +5.4] |
| **Cube** | 1,000 | 99.9 | 98.9 | **−1.0 [−1.7, −0.4]** |
| **Cube, fresh episodes, new fine-tuning run** | 1,000 | 100.0 | 98.4 | **−1.6 [−2.4, −0.9]** |
| Cube, revised objective (adds open-loop imitation) | 1,000 | 99.9 | 99.9 | 0.0, identical per episode |
| Cube, revised objective, fresh episodes, new run | 1,000 | 100.0 | 100.0 | 0.0, identical per episode |
| **Cube, CLEAR-LeWM v0.8 Moderate tier, new fine-tuning run** | 1,300 | 100.0 | 98.0 | **−2.0 [−2.8, −1.3]** |
| Cube, revised objective, CLEAR-LeWM v0.8 Moderate tier, new run | 1,300 | 100.0 | 100.0 | 0.0, identical per pair |

The two pooled PushT rows use the 1,000 confirmation episodes, which took no part in any choice. The
set fixed in advance for those two checks was larger (1,300 episodes, adding the official evaluation
seeds 0, 1 and 42) and gives +4.1 [+3.0, +5.1] and +3.95 [+2.95, +4.95]; we lead with the smaller set
because the 300 added episodes had served as development episodes.

**Where the gain comes from.** Mostly from the terminal latent objective itself, not from exposing
the head to imagined states: imitation on the same unroll gives about half the gain, and the gain is
as large when the policy replans after every block and never acts on an imagined state. It is also
not compensation for the action-history indexing difference in the released Direct code: with the
history aligned in both fine-tuning and evaluation the gain is unchanged (row above). Most of the
gain is realised within the first plan (42 of the 52 episodes gained on the confirmation set), and the
two heads separate over the last two blocks of that plan. How the gain divides among the blocks of an
open-loop plan was not measured.

**What the gain consists of.** The gain reproduces outside the setting in which it was found (the
CLEAR-LeWM and SADL rows above), and it is narrower than the number suggests. The official PushT
success test is joint: the pusher and the block together must be within 20 px of the goal, and the
block within 20°. Re-evaluating the same trajectories under two looser tests (a post-hoc analysis)
shows that most of the gain is on the pusher's side:

| PushT, zero search, three models pooled | Official test (joint) | Block only (20 px, 20°) | Pusher only (20 px) |
|---|---:|---:|---:|
| Released models, official protocol, 3 × 1,000 | +4.0 [+2.8, +5.2] | +1.5 [+0.8, +2.2] | +2.4 [+1.6, +3.2] |
| Released models, CLEAR-LeWM Moderate, 3 × 1,300 | +4.4 [+3.4, +5.4] | +1.4 [+0.8, +2.1] | +3.2 [+2.4, +4.0] |
| SADL models, official protocol, 3 × 1,000 | +3.4 [+2.3, +4.5] | +0.6 [−0.1, +1.4] | +2.8 [+2.0, +3.5] |

Of the failures that fine-tuning removes, 63%, 67% and 81% are episodes in which the block alone had
already met the test. Under CLEAR's Strict tier, which judges the block alone, the gain is about one
point and not reliably above zero, and the original model with search is ahead of the fine-tuned
zero-search policy by 4.2 points [2.8, 5.7]. "No detectable gap to the official search" therefore
holds under the official test only. Fine-tuning and search add up: in the three replication settings
(CLEAR Moderate, CLEAR Strict, SADL) search on the fine-tuned head is 2.0 to 2.3 points above search
on the original head, with intervals above zero.

**Where it fails.** The Cube regression is real: three independent fine-tuning runs lose 1.0, 2.1 and
1.6 points on three sets of 1,000 episodes. A channel-swap intervention on the fresh episodes shows
that the gripper command is one cause and not the only one:

| Cube, fresh episodes (1,000) | Success | Lost against base |
|---|---:|---:|
| Base model | 100.0 | |
| Fine-tuned (main objective) | 98.4 | 16 |
| Fine-tuned arm channels, base gripper channel | 99.4 | 6 |
| Base arm channels, fine-tuned gripper channel | 99.4 | 6 |

Restoring the base gripper recovers 10 of the 16 lost episodes, and so does restoring the four arm
channels.

The failures are confined to one phase of the task. Two windows of start steps shortly before a grasp
(steps 7–10 and 96–100 of the demonstration) were fixed from the ten episodes first lost and applied
unchanged to the other two episode sets, each with its own fine-tuning run:

| Cube episode set | Lost, start inside the windows | Lost, start outside |
|---|---:|---:|
| Seeds 200–209 (windows fixed here) | 10 / 50 | 0 / 950 |
| Seeds 100–109 | 18 / 59 | 3 / 941 |
| Seeds 300–309 (fresh) | 13 / 57 | 3 / 943 |

All 47 lost episodes start at steps 7–12 or 95–100; none of the other 2,790 episodes is lost. This
analysis was added after the fresh confirmation and relies on the fixed schedule of the Cube
demonstrations.

Under CLEAR-LeWM, which removes the two fifths of official Cube episodes that are solved at the first
step, the picture is the same on 1,300 pairs with a fresh pair of heads and rules fixed in advance.
Under the Moderate tier the main objective loses 26 pairs and gains none: 20 of the 73 pairs that
start inside the windows, against 6 of 1,227 outside (those six start at steps 11, 11, 13, 94, 95 and
95), and the revised objective matches the base model on every pair. Under the Strict tier the
overall drop is not reproduced (−0.8 [−2.1, +0.5]), while the loss inside the windows is (16 of 80
pairs, against 26 of 1,080 outside).

 The fine-tuned plans reach a lower imagined terminal error than the expert demonstrations
themselves, but that is not in itself the failure signal: the same holds on TwoRoom (about a fifth of
the expert's error on both tasks), where success rises by 2.5 points. What sets Cube apart is that the
open-loop action error rises by a quarter. The revised objective
removes the drop on all 3,000 Cube episodes tested under the official protocol and on all 1,300
CLEAR Moderate pairs. Its cost on PushT is small and not significant under the official test (91.8
vs. 92.5), and 1.8 points [0.5, 3.3] under CLEAR's Strict tier. **All headline numbers use the main
objective.**

Limits you should know before relying on this: simulation only; post-hoc fine-tuning, not joint
training; most of the PushT gain is in where the pusher ends up, not in where the block ends up;
CLEAR-LeWM was run at version 0.8 and for PushT and Cube only; the SADL replication covers three
single-task PushT models with one fine-tuning run each; one goal offset (25 steps); robustness
repeats only on PushT; the comparison with LePlanner is between systems built on different world
models. The split by pusher and block is a post-hoc analysis. The paper's Limitations section is the
full list.

## What is in this repository

| Path | Content |
|---|---|
| `code/` | Fine-tuning, evaluation wrappers, analysis and verification scripts, as run (comments are in Chinese) |
| `data/` | Evidence only, about 190 MB: the evaluators' own per-run records (official INTACT, CLEAR-LeWM, SADL), per-step traces, logs, training logs, configs, calibration files, and the CLEAR-LeWM manifests generated for this study |
| `heads/MANIFEST.json` | Checksums for the 42 fine-tuned heads and the 9 base checkpoints they belong to |
| `tools/` | Export / rebuild heads, download official weights, scrub machine-specific strings |
| `docs/protocol_confirm.md` | Decision rules, written before each stage's results were seen (Chinese, original) |
| `docs/reference_output_zh.txt` | Output of the analysis scripts on the committed evidence |
| `docs/verify_output_zh.txt` | Output of `code/verify.py` (120 checks pass) |
| `paper/main.pdf` | The preprint |

Not in the repository, and not ours to redistribute: the official INTACT weights, the datasets,
LePlanner's code and weights, CLEAR-LeWM's code and canonical manifests, and SADL's code and weights.
`tools/fetch_official.sh` and the sections below say where to get them. The fine-tuned heads
(444 MB) and the evaluation videos (85 MB) are attached to the GitHub release.

## Recompute the tables from the evidence (no downloads, seconds)

The per-step traces of every evaluation are committed, so the paired comparisons can be recomputed
with NumPy alone:

```bash
export STUDY_DATA=$PWD/data
python code/compare.py base_rh5 ft_confirm 200 201 202 203 204 205 206 207 208 209
python code/compare.py cube_base_s0 cube_ft_s0 200 201 202 203 204 205 206 207 208 209
python code/lp_compare.py
```

The replication experiments of Section 9 have one summary script per experiment; each prints the
pre-specified tests first and the descriptive and post-hoc analyses after them:

```bash
python code/clear_compare.py
python code/clear_split.py
python code/clear_ladder.py
```

`docs/reference_output_zh.txt` holds the expected output for these and for the other tables. The
run tags (`base_rh5`, `ft_confirm`, ...) are the directory names under `data/runs/`.

| Paper | Script | Run tags |
|---|---|---|
| Table 1 (objective selection) | `compare.py`, seeds 0 1 42 100–109 | `base_rh5` vs. `ft_native`, `ft_roll`, `ft_roll_detach`, `ft_roll_long`, `ft_plan`, `ft_plan_detach`, `ft_plan_w4`, `ft_planonly` |
| Section 5.2 (confirmation) | `compare.py`, seeds 200–209 | `base_rh5` vs. `ft_confirm` |
| Section 5.2 and 5.6, when success occurs | `first_plan.py` | `base_rh5`, `ft_confirm`, `base_rh1`, `ft_fixed_rh1` |
| Table 2 (base models) | `confirm_only.py` (1,000 episodes), `pool.py` (1,300) | `base_rh5`/`ft_confirm`, `base_s42`/`ft_s42`, `base_s3072`/`ft_s3072` |
| Table 3 (fine-tuning seeds) | `confirm_only.py` (1,000 episodes), `ftseeds.py` (1,300) | `ft_fixed`, `ft_s*_r1`, `ft_s*_r2` |
| Table 4 (search) | `compare.py` | `base_rh5`, `guarded_base`, `ft_confirm`, `guarded_ft` |
| Table 5 (LePlanner) | `lp_compare.py` | `base_rh5`, `base_rh1`, `ft_fixed`, `ft_fixed_rh1`, `lp_rh5`, `lp_rh1` |
| Table 6 (four tasks) | `compare.py` | `tworoom_*`, `reacher_cal_*`, `cube_*` |
| Tables 7, 8, 11 (Cube failure and revised objective) | `cube_diag.py`, `compare.py` | `cube_base_dev`, `cubefix_ref`, `cubefix_w025`, `cubefix_roll`, `ftroll_pusht`, `ftroll_tworoom` |
| Table 9 and the fresh Cube confirmation | `cube_swap.py` | `cubeconf_base`, `cubeconf_main`, `cubeconf_roll`, `cubeswap_rescue*`, `cubeswap_induce*`, `cubeswap_check_*` |
| Section 7.2, loss sensitivity | `cube_sens.py` (needs the full setup) | |
| Table 10 (imagined error of demonstrations vs. plans) | `term_vs_demo.py` for PushT and TwoRoom, `cube_sens.py` for Cube (both need the full setup); outputs in `data/runs/ft_logs/term_vs_demo.log` and `cube_sens.log` | |
| Table 12 (where the lost Cube episodes start) | `cube_window.py` | the three Cube base / main-objective / revised / swap sets |
| Tables 13 and 14 (action-history control) | `align2x2.py` | `base_rh5`, `base_align`, `ft_fixed`, `ft_align`, `ft_fixed_evalalign`, `ft_align_off`, `ft_align_rh1` |
| Table 15 (replication) and Table 20 (CLEAR-LeWM, per base model) | `clear_compare.py`, `clear_split.py`, `sadl_compare.py` | `clear/base_s*` vs. `clear/clear_s*`, second pass `_r2`; for the official-protocol row `base_rh5`/`ft_confirm`, `base_s42`/`ft_s42`, `base_s3072`/`ft_s3072` |
| Table 16 (search, again) | `clear_compare.py`, `sadl_compare.py` | the above plus `clear/base_s*_ga`, `clear/clear_s*_ga`, `sadl_base_s*_ga`, `sadlft_s*_ga` |
| Table 21 (block-only test tightened step by step) | `clear_ladder.py` | `clear/base_s*`, `clear/clear_s*`, Strict tier |
| Appendix C, controls and repeatability | `clear_compare.py` | `clear/clearroll_s0`, `clear/paper_s*`, `clearoff_s*`, `clearoffroll_s0`, `base_retest`; environment check `clear_random` |
| Section 9.5 and Table 22 (Cube under CLEAR-LeWM) | `clear_cube_compare.py` | `clear/cube_base`, `clear/cubeclear_main`, `clear/cubeclear_roll`, second pass `_r2`; environment check `clear/cube_random` |
| Section 9.2 and Table 23 (models released with SADL) | `sadl_compare.py` | `sadl_base_s*` vs. `sadlft_s*`, second pass `_r2` |

`align2x2.py`, `cube_swap.py`, `cube_window.py`, `first_plan.py`, `confirm_only.py`, `clear_compare.py`,
`clear_split.py` and `clear_ladder.py` need only NumPy
(`cube_window.py` also prints a Fisher exact test if SciPy is installed). `pool.py`, `ftseeds.py`, `cube_diag.py`, `cube_sens.py`,
`term_vs_demo.py` and `verify.py` import the fine-tuning module and therefore
need the full setup below. `clear_cube_compare.py` needs NumPy and a CLEAR-LeWM checkout, because it
reads the start steps of the canonical pairs from CLEAR's own manifests. `sadl_compare.py` needs NumPy,
h5py and the PushT dataset, because one of its checks maps evaluated episodes to demonstrations.

## Full setup

Tested with Python 3.10, torch 2.6.0, stable-worldmodel 0.1.0, stable-pretraining 0.1.7,
transformers 5.9.0, safetensors 0.8.0, on an Apple M4 Max (CPU for evaluation, MPS for fine-tuning).

```bash
git clone https://github.com/zju3dv/INTACT-JEPA && git -C INTACT-JEPA checkout f090746
```

```bash
export INTACT_REPO=$PWD/INTACT-JEPA STUDY_DATA=$PWD/data
```

Follow INTACT's own installation instructions for the Python environment, then:

1. **Official weights.** `sh tools/fetch_official.sh` downloads the three official archives from
   Hugging Face (`INTACT-JEPA/INTACT`, about 300 MB each), checks them against the checksums this
   study recorded, and unpacks them into `data/checkpoints/`.
2. **Fine-tuned heads.** Download `heads.tar` from the GitHub release into `heads/`, then
   `python tools/rebuild_checkpoints.py heads data/checkpoints`. Each rebuilt checkpoint is verified
   tensor by tensor against `heads/MANIFEST.json`.
3. **Datasets** (only for fine-tuning and for `verify.py`), from the LeWorldModel collection on
   Hugging Face, unpacked into `data/datasets/`: `quentinll/lewm-pusht` (`pusht_expert_train.h5`,
   43 GB unpacked), `quentinll/lewm-tworooms` (`tworoom.h5`, 12 GB), `quentinll/lewm-reacher`,
   `quentinll/lewm-cube`.
4. **Cached latents** (only for fine-tuning and `verify.py`):
   `python code/cache_latents.py intact_goal_pusht_s0_p77_v1`, about two hours for PushT on the
   machine above.

Then, for example:

```bash
python code/finetune.py --name my_run --updates 2000 --w_native 1 --w_plan 1 --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209
```

```bash
sh code/run_official.sh my_run my_run_u2000 200
```

```bash
python code/verify.py
```

`verify.py` needs the PushT and TwoRoom datasets and the rebuilt checkpoints. The Reacher and Cube
datasets are optional: the sampling indices it needs are committed in `data/calib/`.

The LePlanner comparison additionally needs the public LePlanner files (Hugging Face
`nottygian/Leplanner`: the PushT controller, the PushT base world model with its config, and the
`code/` directory) under `data/downloads/leplanner/`; see the docstring of `code/leplanner_eval.py`.

### Replication experiments (Section 9)

**CLEAR-LeWM.** INTACT's own `clear_eval.py` runs CLEAR-LeWM and refuses any commit of it other than
the one it pins (version 0.8). The checkout must stay unmodified; nothing here writes into it.

```bash
git clone --recurse-submodules https://github.com/DavidSunok/CLEAR-LeWM data/downloads/clear-lewm-v0.8
```

```bash
git -C data/downloads/clear-lewm-v0.8 checkout ea27f4d6f469242e451ad30c93958fabdc45d129 && git -C data/downloads/clear-lewm-v0.8 submodule update --init
```

Set `CLEAR_ROOT` if the checkout lives elsewhere. Then, for a checkpoint under `data/checkpoints/`:

```bash
sh code/run_clear.sh my_tag my_run_u2000 direct moderate 200
```

The arguments are a tag, the checkpoint, `direct` or `guarded_a`, the tier (`moderate` or `strict`)
and the manifest seed; `TASK=cube` selects Cube. Seeds 0, 1 and 42 use CLEAR's canonical manifests;
seeds 200–209 use the manifests in `data/clear_manifests/`, which `code/clear_manifests.py` generated
with CLEAR's own generator after checking that the same call reproduces the canonical pairs. That
script also writes `holdout_episodes.json`, the demonstrations behind all pairs, which
`finetune.py --holdout_episodes` keeps out of fine-tuning. Results go to `data/runs/clear/<tag>/`.
`code/run_clear_ft.sh`, `code/run_clear_batch.sh` and `code/run_clear_cube.sh` are the pipelines as run.

**Models released with SADL.** Clone the SADL code and download the three single-task PushT
checkpoints (`checkpoints/intact/single_task/seed{3072,3073,3074}/pusht/`, four files each, 104 MB in
all) from Hugging Face `DavidSunok/SADL` into `data/downloads/sadl/`, keeping that path:

```bash
git clone https://github.com/zju3dv/SADL data/downloads/sadl-code && git -C data/downloads/sadl-code checkout dc19e23
```

```bash
python code/sadl_prepare.py 3072 3073 3074
```

`sadl_prepare.py` reads the downloaded weights as plain tensors, writes
`data/checkpoints/sadl_pusht_s*/` in the layout the evaluation library expects, and checks that the
unroll used for fine-tuning equals SADL's deployed zero-search plan element by element (it needs the
PushT dataset). `tools/rebuild_checkpoints.py` then rebuilds the three `sadlft_s*` checkpoints from
the released heads. To evaluate one with SADL's own protocol:

```bash
sh code/run_sadl.sh my_tag sadlft_s3072_u2000 direct 200
```

`code/sadl_cache_latents.py` and `code/sadl_finetune.py` take the same arguments as
`cache_latents.py` and `finetune.py`; `code/run_sadl_latents.sh` and `code/run_sadl_all.sh` are the
pipelines as run.

## How the evidence is organised

- `data/<checkpoint>/runs/<tag>/<task>_<mode>_s<seed>.txt.json`: the record the **official
  evaluator itself** writes for each run: sampled episode indices and start steps, per-episode
  success, the checksum of the weights file it loaded, checksums of its own source files.
- `data/runs/<tag>/trace_s<seed>.npz`: states, actions and termination flags for every step of every
  episode, recorded by a passive hook in `code/mac_eval.py`.
- `data/runs/<tag>/s<seed>.log`: the evaluator's console output, ending with the switches in force.
- `data/checkpoints/<name>/train_log.json`: arguments and per-update losses; from 17 December 2026
  on, also checksums of the fine-tuning code and of the base weights.
- `data/runs/ft_logs/`: fine-tuning and latent-caching logs, including held-out metrics, and the
  as-run output of the analysis scripts (`*.out`).
- `data/runs/clear/<tag>/<task>-<tier>-seed<seed>.json`: the record **CLEAR-LeWM itself** writes for
  each manifest: per-pair success, the protocol and criterion in force, checksums of the manifest, of
  the weights and of CLEAR's source, and the commit it ran from. `trace-<tier>-s<seed>.npz` beside it
  holds the states and the criterion's verdict at every step, recorded by a passive hook in
  `code/mac_clear_eval.py`.
- `data/runs/sadl*/s<seed>/evaluation.txt.json`: the record written by **SADL's evaluation protocol**;
  `trace.npz` beside it is the per-step trace.
- `data/clear_manifests/<task>/`: the twenty manifests per task generated for seeds 200–209, the
  list of demonstrations held out from fine-tuning, and nothing of CLEAR's own.

## Provenance and honest caveats

- **Machine-specific strings were replaced.** Absolute paths became `$STUDY_DATA`, `$INTACT_REPO`
  and `$VENV`, and the host name was redacted, with `tools/scrub.py`. Nothing else in the evidence
  was edited. In the protocol file, one mention of the author by first name was replaced by 用户
  ("the user"). The release archives are written without the local account name in their headers.
- **The code differs from the as-run code in two ways only:** hard-coded paths, including path
  defaults, became environment variables, and `verify.py` accepts a rebuilt checkpoint whose tensors match the manifest (a rebuilt
  file is tensor-identical to the original but not byte-identical, because the original was saved
  from an MPS device). The checksums of `finetune.py` stored in the training logs therefore refer to
  the pre-release file.
- **The replication experiments were added last.** Section 9 of the paper, the
  scripts named `clear_*` and `sadl_*`, their records and the sections on CLEAR-LeWM and SADL at the
  end of `docs/protocol_confirm.md` were added after the rest of the study was complete. As for the
  earlier stages, the claim that the rules preceded the results rests on the dated protocol file.
  Three analyses there are post hoc and are labelled so: the split of the success test into block and
  pusher, the tightening ladder, and the comparison of Guarded A on SADL's models with its published
  numbers.
- **PushT evaluations are not exactly repeatable.** The PushT reset in the simulation library used by
  all three evaluators is not seeded and does not clear the block's velocity, so 0.2% to 0.4% of
  outcomes change between identical runs. The library was left unmodified; every zero-search
  configuration of Section 9 was run twice, and a test whose verdict differs between the passes is
  reported as not distinguishable. Single episodes should not be read individually.
- **One comparison rule was relaxed before any model was run.** Regenerating CLEAR's canonical Cube
  manifests reproduced every pair, but two descriptive angle fields differed from the published files
  in the last floating-point digit. The rule "identical field by field" was changed to "identical
  pairs, descriptive floats within a tolerance" and recorded in the protocol file before any model
  was evaluated on Cube under CLEAR.
- **CLEAR-LeWM was used at version 0.8**, the version INTACT's adapter pins. Version 1.0.0 was
  released later and was not run.
- **There is no version history.** The study directory was not under version control, and this
  repository is published as a single commit: the private history of preparing the release, which
  also held the paper's LaTeX source and a working log, was not kept. The claim that decision rules
  were written before results therefore rests on the dated protocol file and on file timestamps on
  the author's machine, not on a public timestamp.
- **One bug was found and fixed during the study** (action standard deviations computed in single
  precision, 0.12% too small). The main PushT experiment was re-run with the fix and the conclusion
  did not change; the paper's appendix lists which runs predate the fix.
- **Reacher needs a rendering calibration** on the machine used (see the paper); the per-pixel offset
  is in `data/calib/reacher_render_offset.npy` and is specific to that machine's renderer.
- **The Cube channel-swap evaluations were interrupted by a machine restart** (too many evaluations
  run in parallel). Runs are per evaluation seed and deterministic; seeds without a completed log were
  re-run, and one whose trace had been written but whose log was incomplete was re-run and reproduced
  the earlier trace exactly.
- **One offline measurement was corrected after an external review of a draft.** The script behind
  Table 10 drew "held-out" clips from the demonstrations behind a fixed list of 23 evaluation seeds,
  but the first TwoRoom head had been fine-tuned with only 13 of them excluded, so 40% of its clips
  came from demonstrations it had trained on. The corrected row (0.211 / 0.309 / 0.041 instead of
  0.203 / 0.310 / 0.041) leaves the conclusion unchanged; `term_vs_demo.py` now reads each head's
  exclusion list from its training record, `verify.py` checks it, and the earlier output is kept as
  `data/runs/ft_logs/term_vs_demo_before_fix.log`. An early Cube diagnostic (Table 7) has the same
  issue for one of its two runs and could not be re-run because the Cube data had been deleted; the
  paper's appendix (item vii) gives the details. No success rate is affected.
- **The same review prompted three analyses of existing evidence**, with no new training or
  evaluation: `cube_window.py`, `first_plan.py` and `confirm_only.py`.
- One evaluation log contains a "No space left on device" message from the video writer; it affected
  the optional rollout video of that run, not the evaluation.
- **Three smaller findings of the code review that the paper does not list.** (a) In the TwoRoom
  traces the two recorded start fields hold the random position from before the environment was set
  to the sampled state. The evaluation itself was not affected, `compare.py` does not use those
  fields, and `verify.py` uses the position after the first step. (b) The four pipeline scripts
  originally did not delete old trace files before a run, could hide a failed fine-tuning behind a
  pipe, and did not log the environment switches. The timestamps of all results were checked and no
  stale file had been used; the scripts now stop at the first failure, delete old traces first and
  log the switches. (c) Reacher: reporting the calibrated evaluation as the main result was settled
  before any fine-tuned Reacher result existed (the offset map and the calibrated baseline were
  produced before the fine-tuned checkpoint). This rests on file timestamps on the author's machine.

## Use of AI assistance

This work was carried out with the assistance of Claude Fable 5.2 (Anthropic), used through Claude
Code. The research idea, the direction of the study and the decisions at each stage are the
author's. Under the author's ideas and guidance, the model wrote most of the code in this
repository, ran the experiments and analyses, and prepared the first drafts of the paper and of this
README. The author reviewed the work and takes responsibility for its content.

## Licence and credits

The code in this repository is released under the MIT licence (see `LICENSE`). It depends on, and
does not redistribute, [INTACT](https://github.com/zju3dv/INTACT-JEPA) (MIT),
[LeWorldModel](https://github.com/lucas-maes/le-wm),
[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel),
[CLEAR-LeWM](https://github.com/DavidSunok/CLEAR-LeWM) (MIT) and
[SADL](https://github.com/zju3dv/SADL) (MIT). The fine-tuned heads are derived from the official
INTACT checkpoints and, for three of them, from the INTACT checkpoints released with SADL; consult
the respective model cards for the terms of those weights. See `NOTICE.md`.

## Citation

Until the preprint has a DOI or an arXiv identifier, please cite the repository:

```bibtex
@misc{duan2026headonly,
  title        = {Head-Only Fine-Tuning for Search-Free {INTACT} Control:
                  Gains and Failure Modes of Terminal Latent Supervision},
  author       = {Duan, Kewei},
  year         = {2026},
  note         = {Preprint},
  howpublished = {\url{https://github.com/Keweid/intact-head-finetune}}
}
```

The entry will be replaced when the preprint is posted.
