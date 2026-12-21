# Fine-tuning INTACT's action head for search-free control

Code, per-episode evidence and fine-tuned action heads for the preprint
*Fine-Tuning INTACT's Action Head for Search-Free Control: Earlier Success on PushT and Phase-Specific
Failures on Cube* ([paper/main.pdf](paper/main.pdf); Zenodo, DOI
[10.5281/zenodo.25497491](https://doi.org/10.5281/zenodo.25497491)).

[INTACT](https://github.com/zju3dv/INTACT-JEPA) trains an action head jointly with a JEPA world model
and controls a robot with no search at test time. We fine-tune **only that action head** (2.9M of 21M parameters, about ten
minutes on a laptop once latents are cached) by unrolling it through the frozen predictor as at
deployment, with one added loss that pulls the imagined terminal latent towards the goal latent. The
inference code is unchanged.

Training a controller through a frozen world model with a latent goal objective is not new, and
updating only INTACT's policy has been run elsewhere as a baseline under other losses (the paper's
related-work section lists the prior systems). What is here is a measurement on paired held-out
episodes with decision rules fixed in advance: the gain, how its size depends on when and on what it
is read, two losses on the same unroll compared, and a failure on Cube traced to one phase of the
task and removed, on new episodes, by imitation on the gripper dimension alone.

## Results in one table

Search-free success rate, paired by episode, 95% bootstrap intervals. Rows use the official INTACT
evaluation and the officially released models unless they say otherwise. All rows use the main
objective (native loss plus terminal loss) unless they say "revised".

| Setting | Episodes | Base | Fine-tuned | Difference (pp) |
|---|---:|---:|---:|---:|
| PushT, confirmation episodes (used for no choice), seed-0 base model | 1,000 | 88.8 | 92.5 | +3.7 [+2.1, +5.3] |
| PushT, three official base models pooled | 3 × 1,000 | 88.5 | 92.5 | +4.0 [+2.8, +5.2] |
| PushT, nine fine-tuning runs pooled (three per base model) | 9 × 1,000 | 88.5 | 92.4 | +3.9 [+2.8, +5.1] |
| PushT, CLEAR-LeWM v0.8 Moderate tier (official success test, initially solved pairs removed), three base models | 3 × 1,300 | 88.1 | 92.5 | +4.4 [+3.4, +5.4] |
| PushT, CLEAR-LeWM v0.8 Strict tier (block only, 10 px and 10°, held three steps), three base models | 3 × 1,300 | 77.5 | 78.7 | +1.2 [+0.03, +2.4]; second pass +1.1 [−0.1, +2.3]: not distinguishable |
| PushT, three INTACT models released with SADL (independently trained, different architecture) | 3 × 1,000 | 86.9 | 90.3 | +3.4 [+2.3, +4.5] |
| PushT, fine-tuned without search vs. original + official search | 1,000 | 93.4 (search) | 92.5 | −0.9 [−2.4, +0.6] |
| PushT, vs. public LePlanner controller, replan every 5 blocks | 1,000 | 89.3 (LePlanner) | 92.5 | +3.2 [+1.2, +5.3] |
| PushT, vs. public LePlanner controller, replan every block | 1,000 | 92.4 (LePlanner) | 94.0 | +1.6 [−0.3, +3.6] |
| TwoRoom | 1,000 | 97.2 | 99.7 | +2.5 [+1.5, +3.6] |
| Reacher (calibrated rendering) | 1,000 | 98.7 | 99.2 | +0.5 [−0.1, +1.1] |
| PushT, action history aligned in fine-tuning and evaluation (control) | 1,000 | 89.3 | 93.2 | +3.9 [+2.5, +5.4] |
| **Cube, seeds 200–209 (where the failure was found)** | 1,000 | 99.9 | 98.9 | **−1.0 [−1.7, −0.4]** |
| **Cube, seeds 300–309 (pre-specified test), new fine-tuning run** | 1,000 | 100.0 | 98.4 | **−1.6 [−2.4, −0.9]** |
| Cube, revised objective (adds open-loop imitation), seeds 200–209 | 1,000 | 99.9 | 99.9 | 0.0, identical per episode |
| Cube, revised objective, seeds 300–309 (pre-specified test), new run | 1,000 | 100.0 | 100.0 | 0.0, identical per episode |
| **Cube, CLEAR-LeWM v0.8 Moderate tier, new fine-tuning run** | 1,300 | 100.0 | 98.0 | **−2.0 [−2.8, −1.3]** |
| Cube, revised objective, CLEAR-LeWM v0.8 Moderate tier, new run | 1,300 | 100.0 | 100.0 | 0.0, identical per pair |
| **Cube, seeds 400–409 (new episodes), three fine-tuning seeds pooled** | 3 × 1,000 | 100.0 | 98.9 | **−1.1 [−1.7, −0.5]** |
| Cube, seeds 400–409, imitation on yaw and gripper only (pre-specified rule), three fine-tuning seeds | 3 × 1,000 | 100.0 | 100.0 | 0.0, no episode lost |
| Cube, seeds 400–409, imitation on the gripper only, three fine-tuning seeds | 3 × 1,000 | 100.0 | 100.0 | 0.0, no episode lost |

The two pooled PushT rows use the 1,000 confirmation episodes, which took no part in any choice. The
set fixed in advance for those two checks was larger (1,300 episodes, adding the official evaluation
seeds 0, 1 and 42) and gives +4.1 [+3.0, +5.1] and +3.95 [+2.95, +4.95]; we lead with the smaller set
because the 300 added episodes had served as development episodes.

**When and on what the gain is read (post hoc).** An episode counts as solved if the test is met at
any step within a budget of 50, and the budget holds two 25-step plans. The official PushT test is
joint: pusher and block together must be within 20 px of the goal, and the block within 20°. Reading
the same trajectories at the end of the first plan, and on the block alone:

| PushT, no search, three models pooled | Joint test, by step 25 | Joint test, by step 50 | Block only (20 px, 20°), by step 50 |
|---|---:|---:|---:|
| Released models, official protocol, 3 × 1,000 | +13.8 [+12.1, +15.6] | +4.0 [+2.8, +5.2] | +1.5 [+0.7, +2.2] |
| Released models, CLEAR-LeWM Moderate, 3 × 1,300 | +14.7 [+13.0, +16.4] | +4.4 [+3.4, +5.4] | +1.4 [+0.8, +2.1] |
| SADL models, official protocol, 3 × 1,000 | +15.3 [+13.4, +17.1] | +3.4 [+2.3, +4.5] | +0.6 [−0.1, +1.4] |

Of the 452 outcomes newly solved within the first plan on the released models, the original model
solves 331 with its second plan. The joint gain is largest at step 23 or 24 (17.2, 18.0 and 17.8
points in the three settings). The block-only gain peaked at 6.4 to 6.7 points around steps 20–21 in
the three settings, narrowed to 2.3 to 2.7 points by step 25 and to 0.6 to 1.5 by step 50; the peaks
were identified post hoc. (An earlier version of the paper said the block-only gain stays below
three points at every step. That was wrong.) A pusher-only test gains 2.4 to 3.2 points. Of the
outcomes that turn from failure to success at the full budget, 62%, 66% and 69% (99 of 160, 143 of
217, 108 of 156) are ones in which the original model's block had met its part of the test at some
step.

**Against search.** Under the official joint test the fine-tuned head without search cannot be told
apart from the original head with the official search (−0.9 [−2.4, +0.6], −0.7 [−1.8, +0.4] and −0.2
[−1.4, +1.1] in three settings); no equivalence margin was fixed, so this is not a demonstration of
equivalence. Under CLEAR's Strict tier the search leads by 4.2 points [2.8, 5.7]. Search on the
fine-tuned head scores highest in all four settings, by 2.0 to 2.3 points over search on the original
head in three of them and by 1.0 [−0.2, +2.2] in the fourth. Fine-tuning adds less with search than
without in the three settings that use the joint test; under the Strict tier that interaction is
+0.9 [−0.5, +2.3] and its direction is undetermined. Under the Strict tier the ranking at step 25
depends on the scoring moment: scored at completion of the tier's three-step hold, the fine-tuned
head without search is ahead of the original head with search by 6.9 points [5.1, 8.8]; scored at
first entry into the tolerance it is behind by 1.9 [0.5, 3.3]. The search runs were made once.

**Two losses on the same unroll.** Two losses can be placed on the head's own unroll: the terminal
latent loss (T, the method above) and imitation of the demonstrated actions (R). The table reuses the
1,000 PushT confirmation episodes with the seed-0 base model (88.8%). Two of the four heads (N+T and
N+R+T) had already been evaluated on these episodes; five contrasts were specified before the other
two (N and N+R) were evaluated; the step-25 column is exploratory.

| Fine-tuning loss (all include the native loss N) | Success | vs. base (pp) | Solved by step 25, vs. base (post hoc) |
|---|---:|---:|---:|
| N only | 89.3 | +0.5 [−0.4, +1.4] | 0.0 [−1.2, +1.2] |
| N + R | 91.9 | +3.1 [+1.8, +4.5] | +8.5 [+6.3, +10.8] |
| N + T (main objective) | 92.5 | +3.7 [+2.2, +5.2] | +13.8 [+11.5, +16.2] |
| N + R + T (revised objective) | 91.8 | +3.0 [+1.5, +4.6] | +11.1 [+8.7, +13.5] |

At the full budget either loss alone gives the gain, the two cannot be told apart (T alone minus R
alone: +0.6 [−0.4, +1.7]) and they do not add (interaction −3.3 [−5.0, −1.7], on the percentage-point
scale; it does not show a shared mechanism). By step 25 the terminal loss is ahead of imitation by 5.3
points [+3.4, +7.2]; the change of that difference between step 25 and step 50, per episode, is +4.7
[+2.9, +6.5] (+0.3 [−0.5, +1.1] on the block alone). Each cell is one fine-tuning run on one base
model, the N-only run draws its batches in a different random order, the intervals reflect only the
sampling of episodes, and the ablations do not isolate what exposure to imagined states contributes.

**Where it fails.** On Cube the main objective lowers success by 1.0, 2.1 and 1.6 points on three
sets of 1,000 episodes. The three fine-tuning runs share the base model and the fine-tuning seed and
differ in which demonstrations are excluded, so they are not independent replications of the
fine-tuning. The losses sit in one phase of the task. Two windows of start steps shortly before a
grasp (steps 7–10 and 96–100 of the demonstration) were fixed from the ten episodes first lost and
applied unchanged to the other sets:

| Cube episode set | Role | Lost, start inside the windows | Lost, start outside |
|---|---|---:|---:|
| Seeds 200–209 | failure found; windows fixed here | 10 / 50 | 0 / 950 |
| Seeds 100–109 | remedy selected | 18 / 59 | 3 / 941 |
| Seeds 300–309 | pre-specified test | 13 / 57 | 3 / 943 |
| CLEAR-LeWM Moderate, 1,300 pairs | replication, rules fixed in advance | 20 / 73 | 6 / 1,227 |
| CLEAR-LeWM Strict, 1,300 pairs | replication | 16 / 80 | 26 / 1,080 |

On the two later official sets, 31 of the 116 episodes that start inside the windows are lost against
6 of the 1,884 outside, and those six start one or two steps outside. Leaving out the 202 episodes of
the third set whose demonstration also appears in an earlier evaluation set (an overlap between
evaluation sets, not training leakage) gives 11 of 48 against 2 of 750. Under CLEAR's Strict tier the
overall drop is not reproduced (−0.8 [−2.1, +0.5]); only the local risk is. The windowed analysis was
added after the third set had been evaluated and relies on the fixed schedule of the Cube
demonstrations.

A channel-swap intervention fixed in advance on seeds 300–309 shows that the gripper command is one
cause and not the only one:

| Cube, seeds 300–309 (1,000 episodes) | Success | Lost against base |
|---|---:|---:|
| Base model | 100.0 | |
| Fine-tuned (main objective) | 98.4 | 16 |
| Fine-tuned arm channels, base gripper channel | 99.4 | 6 |
| Base arm channels, fine-tuned gripper channel | 99.4 | 6 |

Each swap rescues 10 of the 16 lost episodes on this set; that does not establish that the two groups
of channels contribute equally. The fine-tuned plans reach a lower imagined terminal error than the
expert demonstrations themselves, but that is not in itself the failure signal: the same holds on
TwoRoom, where success rises. The Cube results are consistent with a scoring failure in the sense of
Jia et al., but failed plans were not compared one by one with known successful plans.

The revised objective (adding imitation on the unroll) was selected on seeds 100–109 and tested on
seeds 300–309. It loses none of the 3,000 Cube episodes under the official protocol and none of the
1,300 CLEAR Moderate pairs. Its price on PushT is 0.7 points at the full budget (interval includes
zero), 2.7 points [1.3, 4.2] by step 25, and 1.8 points [0.5, 3.3] under CLEAR's Strict tier. **All
headline numbers use the main objective.**

**A narrower remedy (confirmatory, added 21 December 2026).** The revised objective imitates all five
action dimensions. A follow-up with rules written down in advance (`docs/protocol_dimtrust.md`)
applies the imitation term only to the dimensions to which the frozen predictor is least sensitive
(relative sensitivity of the imagined terminal latent below 0.25: yaw 0.04 and gripper 0.09; the
three position dimensions are at 0.54, 0.99 and 1.00). It was run on 1,000 new episodes (seeds
400–409) with three fine-tuning seeds per objective:

| Imitation on the unroll | Lost, of 3,000 | Gain by step 20 (pp) | Gain by step 25 (pp) | Steps earlier |
|---|---:|---:|---:|---:|
| None (main objective) | 32 | +13.9 [+11.8, +16.1] | +3.2 [+1.9, +4.6] | 0.91 |
| All five dimensions (revised objective) | 0 | +5.5 [+3.8, +7.1] | +4.1 [+2.9, +5.3] | 0.54 |
| Yaw and gripper (the rule) | 0 | +12.2 [+10.2, +14.2] | +4.3 [+3.1, +5.6] | 1.06 |
| Gripper only | 0 | +12.5 [+10.4, +14.6] | +4.3 [+3.1, +5.6] | 1.07 |
| Three position dimensions (control) | 6 | +5.2 [+3.5, +6.9] | +3.8 [+2.6, +5.0] | 0.46 |
| All five, weighted by the inverse of the head's predicted variance | 0 | +5.5 [+3.9, +7.2] | +3.9 [+2.8, +5.1] | 0.56 |

Both criteria fixed in advance for the rule are met: it loses no episode, and by step 20 it is +6.7
[+5.2, +8.2] above the revised objective and above the halfway point to the main objective. Imitation
on the gripper dimension alone does as well (rule minus gripper-only −0.3 [−1.0, +0.3]), so the rule
adds nothing to what the channel swap already suggests. The advantage over the revised objective is
one of timing only: about half a step on average, and by step 25 the remedies are within a point of
each other (the base model has solved 71.7% of these episodes by step 20 and 95.7% by step 25, so a
shift of one step moves many episodes across step 20). The experiment covers Cube with one base model
under the official protocol; the threshold and the read-out at step 20 were written down before it,
but after an exploratory measurement of the sensitivities and a pilot on other episodes, so it tests
the resulting objective and not the rule's ability to choose dimensions.

Limits you should know before relying on this: simulation only; post-hoc fine-tuning, not joint
training; the per-step and block-only readings, their peaks and the two Strict-tier scorings are post
hoc; at the full budget, imitation on the same unroll does as well as the terminal loss, and what
exposure to imagined states contributes is not isolated; no equivalence margin against search, and
the search ran once; CLEAR-LeWM was run at version 0.8 and for PushT and Cube only; the SADL
replication covers three single-task PushT models with one fine-tuning run each; one goal offset (25
steps); robustness repeats only on PushT; the narrower remedy was tested on Cube only, with one base
model under the official protocol; the comparison with LePlanner is between systems built on
different world models. "Official" means commit `f090746` of the INTACT repository; its rollout
function was changed on 19 December 2026 (commit `69f8a2e`) and the newer commit was not run. The
paper's section on limitations and open questions is the full list.

## What is in this repository

| Path | Content |
|---|---|
| `code/` | Fine-tuning, evaluation wrappers, analysis and verification scripts, as run (comments are in Chinese) |
| `data/` | Evidence only, about 210 MB: the evaluators' own per-run records (official INTACT, CLEAR-LeWM, SADL), per-step traces, logs, training logs, configs, calibration files, and the CLEAR-LeWM manifests generated for this study |
| `heads/MANIFEST.json` | Checksums for the 44 fine-tuned heads and the 9 base checkpoints they belong to |
| `heads_dimtrust/MANIFEST.json` | Checksums for the 18 heads of the narrower-remedy experiment (Section 6, Table 13), kept apart so that the counts printed by `verify.py` stay those quoted in the paper |
| `tools/` | Export / rebuild heads, download official weights, scrub machine-specific strings |
| `docs/protocol_confirm.md` | Decision rules, written before each stage's results were seen (Chinese, original) |
| `docs/reference_output_zh.txt` | Output of the analysis scripts on the committed evidence |
| `docs/posthoc_output_zh.txt` | Output of `code/posthoc.py` on the committed evidence (transition tables, success by step, the per-step gain curves and their peaks, search interaction, the 2×2 of the two unroll losses and its difference-in-differences, the two scorings of the Strict tier) |
| `docs/verify_output_zh.txt` | Output of `code/verify.py` (127 checks pass) |
| `docs/protocol_dimtrust.md` | Decision rules of the narrower-remedy experiment, written before any of its runs (Chinese, original) |
| `docs/dimtrust_output_zh.txt` | Output of `code/dim_score.py` on the committed evidence |
| `paper/main.pdf` | The preprint |

Not in the repository, and not ours to redistribute: the official INTACT weights, the datasets,
LePlanner's code and weights, CLEAR-LeWM's code and canonical manifests, and SADL's code and weights.
`tools/fetch_official.sh` and the sections below say where to get them. The fine-tuned heads
(488 MB; another 212 MB for the 18 heads of the narrower-remedy experiment, in `heads_dimtrust.tar`)
and the evaluation videos (89 MB) are attached to the GitHub release.

## Recompute the tables from the evidence (no downloads, seconds)

The per-step traces of every evaluation are committed, so the paired comparisons can be recomputed
with NumPy alone:

```bash
export STUDY_DATA=$PWD/data
python code/compare.py base_rh5 ft_confirm 200 201 202 203 204 205 206 207 208 209
python code/compare.py cube_base_s0 cube_ft_s0 200 201 202 203 204 205 206 207 208 209
python code/lp_compare.py
```

The replication experiments (CLEAR-LeWM and the models released with SADL; Sections 3, 4 and 6 and
Appendix D of the paper) have one summary script per experiment; each prints the pre-specified tests
first and the descriptive and post-hoc analyses after them:

```bash
python code/clear_compare.py
python code/clear_split.py
python code/clear_ladder.py
```

The post-hoc readings of Sections 4 and 5 (Figures 2 and 3; Tables 2, 3 and 10) come from one script
that reads the committed traces and logs. `--curves` also prints the data behind the two figures, and
`--one-decimal` prints the figures as the paper quotes them:

```bash
python code/posthoc.py
```

The narrower remedy at the end of Section 6 (Table 13) has its own script. It reads the committed
traces, evaluator records and training logs, checks the settings of all 18 heads, and prints the
criteria fixed in advance before the descriptive comparisons:

```bash
python code/dim_score.py
```

`docs/reference_output_zh.txt` holds the expected output for the earlier scripts,
`docs/posthoc_output_zh.txt` for `posthoc.py` and `docs/dimtrust_output_zh.txt` for `dim_score.py`. The
run tags (`base_rh5`, `ft_confirm`, ...) are the directory names under `data/runs/`.

| Paper | Script | Run tags |
|---|---|---|
| Section 3, confirmation on the seed-0 model | `compare.py`, seeds 200–209 | `base_rh5` vs. `ft_confirm` |
| Table 1, PushT rows under the official protocol; Table 7 (base models and fine-tuning seeds) | `confirm_only.py` (1,000 episodes), `pool.py` and `ftseeds.py` (1,300) | `base_rh5`/`ft_confirm`, `base_s42`/`ft_s42`, `base_s3072`/`ft_s3072`; `ft_fixed`, `ft_s*_r1`, `ft_s*_r2` |
| Table 1, CLEAR-LeWM and SADL rows; Table 9 (CLEAR-LeWM, per base model) | `clear_compare.py`, `sadl_compare.py` | `clear/base_s*` vs. `clear/clear_s*`, `sadl_base_s*` vs. `sadlft_s*`; second pass `_r2` |
| Table 1, TwoRoom, Reacher and Cube rows | `compare.py` | `tworoom_*`, `reacher_cal_*`, `cube_*` |
| Section 4 and Figure 2 (success by step, the per-step gain and its peaks, block only, the two scorings of the Strict tier); Table 10 (where outcomes go; Strict tier by step) | `posthoc.py`; `first_plan.py` for the first-plan counts on one base model; `clear_split.py` for the block-only and pusher-only tests | the runs of Table 1 and Table 2 |
| Table 2 (search) and its interaction column | `compare.py`, `clear_compare.py`, `sadl_compare.py`, `posthoc.py` | `guarded_base`, `guarded_ft`, `clear/base_s*_ga`, `clear/clear_s*_ga`, `sadl_base_s*_ga`, `sadlft_s*_ga` |
| Table 3 and Figure 3 (the two unroll losses; step-25 readings; difference-in-differences) | `posthoc.py` | confirmation set: `base_rh5`, `c2x2_n`, `c2x2_nr`, `ft_fixed`, `ftroll_pusht` (the two new heads were made by `run_2x2_confirm.sh`); development set, quoted in the caption of Table 6: `base_rh5`, `ft_native`, `ft_roll`, `ft_planonly`, `ft_plan` |
| Table 4 and Figure 4 (Cube: the drop, where the lost episodes start, the sensitivity check on seeds 300–309) | `compare.py`, `cube_window.py` | `cube_base_s0`/`cube_ft_s0`/`cubefix_roll`, `cube_base_dev`/`cubefix_ref`/`cubefix_roll`, `cubeconf_base`/`cubeconf_main`/`cubeconf_roll` |
| Section 6, remedy selection and its price on PushT | `compare.py` | `cube_base_dev`, `cubefix_ref`, `cubefix_w025`, `cubefix_roll`, `ftroll_pusht` |
| Section 6, the narrower remedy; Table 13 | `dim_score.py`; the runs were made by `run_dimtrust.sh`, which calls `dim_measure.py` (sensitivities and per-dimension weights) and `dim_finetune.py` (imitation term weighted per action dimension); these three need the full setup and the Cube dataset | under `data/pilot_runs/`: `dimA_base` and `dimA_<objective>_f<fine-tuning seed>`, with objective one of `main`, `uniform` (revised), `rule`, `hand` (gripper only), `mirror` (position dimensions), `dataw` (inverse-variance weights) |
| Section 6 and Appendix E, the channel swap | `cube_swap.py` | `cubeconf_base`, `cubeconf_main`, `cubeconf_roll`, `cubeswap_rescue*`, `cubeswap_induce*`, `cubeswap_check_*` |
| Table 4, CLEAR-LeWM rows; Appendix E | `clear_cube_compare.py` | `clear/cube_base`, `clear/cubeclear_main`, `clear/cubeclear_roll`, second pass `_r2`; environment check `clear/cube_random` |
| Table 6 (objective selection) | `compare.py`, seeds 0 1 42 100–109 | `base_rh5` vs. `ft_native`, `ft_roll`, `ft_roll_detach`, `ft_roll_long`, `ft_plan`, `ft_plan_detach`, `ft_plan_w4`, `ft_planonly` |
| Appendix C, every-block replanning | `first_plan.py`, `lp_compare.py` | `base_rh1`, `ft_fixed_rh1` |
| Table 8 (action-history control) | `align2x2.py` | `base_rh5`, `base_align`, `ft_fixed`, `ft_align`, `ft_fixed_evalalign`, `ft_align_off`, `ft_align_rh1` |
| Appendix C, LePlanner on the same episodes | `lp_compare.py` | `base_rh5`, `base_rh1`, `ft_fixed`, `ft_fixed_rh1`, `lp_rh5`, `lp_rh1` |
| Appendix D, block-only test tightened step by step | `clear_ladder.py` | `clear/base_s*`, `clear/clear_s*`, Strict tier |
| Appendix D, controls and repeatability | `clear_compare.py`, `sadl_compare.py` | `clear/clearroll_s0`, `clear/paper_s*`, `clearoff_s*`, `clearoffroll_s0`, `base_retest`; environment check `clear_random` |
| Appendix E, the early diagnostic, and Table 11 (gripper commands before a grasp) | `cube_diag.py`, `cube_gripper.py` (both need the full setup and the Cube dataset); outputs in `data/runs/ft_logs/cube_diag_common.log` and `cube_gripper.log` | |
| Table 12 (imagined error of demonstrations and of plans) | `term_vs_demo.py` for PushT and TwoRoom, `cube_sens.py` for Cube (both need the full setup); outputs in `data/runs/ft_logs/term_vs_demo.log` and `cube_sens.log` | |
| Section 6 and Appendix E, how the loss sees each action channel | `cube_sens.py` (needs the full setup) | |

`align2x2.py`, `cube_swap.py`, `cube_window.py`, `first_plan.py`, `confirm_only.py`, `clear_compare.py`,
`clear_split.py`, `clear_ladder.py`, `posthoc.py` and `dim_score.py` need only NumPy
(`cube_window.py` also prints a Fisher exact test if SciPy is installed). `pool.py`, `ftseeds.py`, `cube_diag.py`, `cube_gripper.py`, `cube_sens.py`,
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
   The 18 heads of the narrower-remedy experiment are in `heads_dimtrust.tar`. Unpack it into
   `heads_dimtrust/` and rebuild into a separate folder, so that `verify.py` keeps counting the
   checkpoints of the main study only:
   `ln -s ../checkpoints/intact_goal_cube_s0_p77_v1 data/pilot_checkpoints/` and then
   `python tools/rebuild_checkpoints.py heads_dimtrust data/pilot_checkpoints`.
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

### Replication experiments (CLEAR-LeWM and SADL)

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
- `data/runs/<tag>/trace_s<seed>.npz`: actions and termination flags for every step of every
  episode, recorded by a passive hook in `code/mac_eval.py`. Simulator states are recorded for PushT
  and TwoRoom only; the Reacher and Cube traces hold no states, so analyses that need positions
  cannot be repeated on those two tasks from these files.
- `data/runs/<tag>/s<seed>.log`: the evaluator's console output, ending with the switches in force.
  For the TwoRoom base model the evaluator's records carry the tag `tw_base_s0` and the trace
  directory is `tworoom_base_s0`; they are the same runs.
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
- `data/pilot_runs/<tag>/`, `data/<checkpoint>/pilot_runs/<tag>/` and
  `data/pilot_checkpoints/<name>/`: traces and logs, evaluator records and training logs of the
  narrower-remedy experiment (tags `dimA_*`), in a tree of their own under the directory names used
  when it was run, so that `verify.py` counts the runs of the main study only.
  `data/pilot_runs/dimA_measure.json` holds the measured sensitivities and the per-dimension weights,
  `dimA_progress.log` the time line of the runs, and `dimA_score_f0_interim.out` the one interim
  reading described below.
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
- **The replication experiments were added last.** The CLEAR-LeWM and SADL experiments of the paper, the
  scripts named `clear_*` and `sadl_*`, their records and the sections on CLEAR-LeWM and SADL at the
  end of `docs/protocol_confirm.md` were added after the rest of the study was complete. As for the
  earlier stages, the claim that the rules preceded the results rests on the dated protocol file.
  Three analyses there are post hoc and are labelled so: the split of the success test into block and
  pusher, the tightening ladder, and the comparison of Guarded A on SADL's models with its published
  numbers.
- **The narrower-remedy experiment was added on 21 December 2026.** Its rules are in
  `docs/protocol_dimtrust.md`, written before any of its measurements, fine-tuning runs or
  evaluations (SHA-256 of the file begins `7997f12d58c8d417`); as for the earlier stages, that claim
  rests on the dated file. The threshold of 0.25 and the read-out at step 20 were chosen after an
  exploratory measurement of the sensitivities and a pilot on seeds 300–309 with one fine-tuning run
  per objective; neither is part of this release. The results of the first fine-tuning seed were read
  once, to check the settings, before the other two seeds were run
  (`data/pilot_runs/dimA_score_f0_interim.out`); rules and scripts were not changed. The
  inverse-variance weighting is our own construction and not a reproduction of a published method.
  `verify.py` does not cover this experiment: `dim_score.py` makes its own checks (the settings of
  every head from its training log, the same episodes for every head, agreement of the evaluator's
  per-episode outcomes with the traces). No evaluation videos are released for it.
- **PushT evaluations are not exactly repeatable.** The PushT reset in the simulation library used by
  all three evaluators is not seeded and does not clear the block's velocity, so 0.2% to 0.4% of
  outcomes change between identical runs. The library was left unmodified; every zero-search
  configuration of the replication experiments was run twice, and a test whose verdict differs between the passes is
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
  Table 12 drew "held-out" clips from the demonstrations behind a fixed list of 23 evaluation seeds,
  but the first TwoRoom head had been fine-tuned with only 13 of them excluded, so 40% of its clips
  came from demonstrations it had trained on. The corrected row (0.211 / 0.309 / 0.041 instead of
  0.203 / 0.310 / 0.041) leaves the conclusion unchanged; `term_vs_demo.py` now reads each head's
  exclusion list from its training record, `verify.py` checks it, and the earlier output is kept as
  `data/runs/ft_logs/term_vs_demo_before_fix.log`. Two Cube measurements had the same issue for one of
  their runs (the early diagnostic of Appendix E and the gripper statistics of Table 11, which had
  moreover been computed with code never saved as a script). Both were recomputed on 20 December 2026
  on the 1,223 demonstrations that every compared head excludes, with `cube_diag.py` and the new
  `cube_gripper.py`: the under-closed shares change from 20.9% and 21.3% to 20.7% and 21.0%, the
  gripper's share of the added action error from 12% to 11%. No success rate is affected.
- **A third external review found four statements that went beyond the evidence; all are corrected.**
  (a) "In 63% to 81% of the removed failures the block had already met its part of the test": the
  figures were ratios of net changes; the counts are 99 of 160, 143 of 217 and 108 of 156. (b)
  "Fine-tuning and search are complementary under every test": in the first comparison the interval
  includes zero, and fine-tuning adds less with search than without. (c) "Imitation on the unroll
  gives about half of the gain, so the larger part comes from the terminal loss": see the table
  above; the small evaluation that settles it (`run_2x2_confirm.sh`, heads `c2x2_n` and `c2x2_nr`)
  was run on 20 December 2026 with its readings written down first. (d) "The 66 confirmation episodes
  that share a demonstration with a development episode all start at a different step": one of them
  is the same start–goal pair as a development episode (evaluation seeds 204 and 102). The same
  review prompted `posthoc.py`, which adds analyses of existing evidence only and is post hoc
  throughout, except for the five readings of the 2×2 fixed in advance.
- **A second-round review of the revised draft found further statements that went beyond the
  evidence; all are corrected, and the paper was restructured and shortened (37 to 22 pages; the
  narrower-remedy paragraph added afterwards brings it to 23).**
  (a) "The block-only gain stays below three points at every step": it peaks at 6.4 to 6.7 points
  around steps 20–21 and narrows to 0.6 to 1.5 by step 50. (b) The 2×2 of the two unroll losses was
  described as run on fresh episodes: it reuses the confirmation episodes, on which two of its four
  heads had already been evaluated; five contrasts were fixed before the other two heads were
  evaluated and everything read at step 25 is exploratory. (c) The three Cube runs of the main
  objective were called independent: they share base model and fine-tuning seed and differ in the
  demonstrations excluded. (d) "Restoring either group of channels recovers the same number of
  episodes" was read as equal contributions: it holds on one episode set (10 of 16 each) and does not
  establish that. (e) Evaluation seeds 100–109 were called a test of the Cube remedy: they selected
  it, and seeds 300–309 test it. (f) The Cube failure was called a scoring failure: the results are
  consistent with one, but failed plans were not compared one by one with known successful plans.
  (g) "Fine-tuning adds less with search than without" was stated without saying where it holds: it
  holds in the three settings that use the joint test, and under CLEAR's Strict tier the direction
  is undetermined (+0.9 [−0.5, +2.3]). Two figures quoted to one
  decimal were also corrected from the script's own one-decimal output (the lower end of the
  block-only interval, +0.7; and −0.2 [−1.4, +1.1] for the fine-tuned head without search against
  the original head with search on the SADL models). The readings added in response
  (`posthoc.py`, section 七 of its output; the last block of `cube_window.py`) use existing evidence
  only and are post hoc; they are recorded as such at the end of `docs/protocol_confirm.md`.
- **The third review also prompted three analyses of existing evidence**, with no new training or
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
README. The author reviewed the work and takes responsibility for its content. OpenAI Codex assisted
with additional checks and editorial revisions of the paper. Neither model is an author.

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

Please cite the preprint:

```bibtex
@misc{duan2026headonly,
  title     = {Fine-Tuning {INTACT}'s Action Head for Search-Free Control:
               Earlier Success on {PushT} and Phase-Specific Failures on {Cube}},
  author    = {Duan, Kewei},
  year      = {2026},
  note      = {Preprint},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25497491},
  url       = {https://doi.org/10.5281/zenodo.25497491}
}
```

The DOI above names the version of 21 December 2026;
[10.5281/zenodo.25497490](https://doi.org/10.5281/zenodo.25497490) always resolves to the latest version.
