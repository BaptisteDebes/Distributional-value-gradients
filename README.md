# Distributional Value Gradients for Stochastic Environments

Official JAX implementation of **Distributional Value Gradients for Stochastic Environments** (ICLR 2026) by Baptiste Debes and Tinne Tuytelaars.

- [Paper (arXiv:2601.20071)](https://arxiv.org/abs/2601.20071)
- [Poster (PDF)](https://www.baptistedebes.com/media/publications/posters/iclr-2026-distributional-value-gradients-poster.pdf)

## Overview

Implements **DSDPG** and all baselines and ablations from the paper (section and appendix numbers match [arXiv:2601.20071](https://arxiv.org/abs/2601.20071)):

- **MuJoCo** (Section 6.2, Appendices L–M): DSDPG, MAGE, TD3-Huber, MMD, and IQN with clean or noisy environments and cVAE or RealNVP world models.
- **Toy 2D RL** (`Custom2D-v0`, Section 6.1, Appendix K): 2D point-mass task with a hidden active bonus among `M = 3..6` locations.
- **Toy supervised** (Appendix J): 1D sinusoid mixture comparing MMD and L2 with or without Sobolev gradients.

## Repository layout

- `dvg/divergences/mmd.py` - Kernels (multiquadric, RBF, rational quadratic) and MMD losses.
- `dvg/divergences/slicing.py` - Max-sliced MMD via projected gradient ascent.
- `dvg/models/cvae.py` - Conditional VAE world model (next-state delta and reward).
- `dvg/models/flow.py` - Conditional RealNVP flow world model.
- `dvg/envs/custom_2d.py` - 2D point-mass environment (`Custom2D-v0`).
- `dvg/envs/wrappers.py` - Observation and dynamics noise wrappers for MuJoCo.
- `dvg/envs/termination.py` - Done functions for imagined transitions.
- `dvg/networks.py`, `dvg/normalizer.py`, `dvg/replay_buffer.py` - Actor, critic, running normalizer, and n-step replay buffer.
- `dvg/train_rl.py` - RL training script (`dvg-rl`).
- `dvg/train_toy_supervised.py` - Toy supervised training script (`dvg-toy-supervised`).

## Installation

Requires Python 3.10+. First install JAX for your CPU or GPU (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)), then install this package:

```bash
pip install .
```

For optional Weights & Biases logging:

```bash
pip install ".[wandb]"
```

`dvg-rl` supports both modern `-v5` MuJoCo tasks (included via `gymnasium[mujoco]`) and the legacy `-v2` tasks used in the paper to match MAGE. Running `-v2` also needs `pip install ".[mujoco-v2]"` and a local `mujoco210` / `mujoco-py` install (see [this setup guide](https://gist.github.com/saratrajput/60b1310fe9d9df664f9983b38b50d5da), plus `pip install "Cython<3"` if building on recent pip).

## Quickstart

These commands run right after `pip install .` with no extra MuJoCo setup (metrics print to stdout and nothing is written to disk). Drop `--total-timesteps` or `--num-steps` for full-length runs:

```bash
# MuJoCo (-v5 works out of the box)
dvg-rl --env-id Hopper-v5 --critic-type max-sliced-MMD --use-action-gradient --total-timesteps 20000 --seed 1

# Toy 2D RL (Section 6.1)
dvg-rl --env-id Custom2D-v0 --custom-env-n-modes 5 --critic-type max-sliced-MMD --use-action-gradient --total-timesteps 5000 --seed 1

# Toy supervised (Appendix J)
dvg-toy-supervised --mode mmd --use-sobolev --num-steps 2000 --seed 0
```

## Reproducing paper experiments

Nothing is logged to disk by default. Pass `--log-file <path.jsonl>` to save metrics locally as JSONL (config first, then one line per logged event) without Weights & Biases, or `--track --wandb-project-name <project>` to log to W&B. Plotting scripts are not included.

Evaluation runs 100 parallel environments for one episode each (`eval_episodes=100`). The paper's MuJoCo runs instead took the first 100 completed episodes across parallel environments, so short episodes that terminated early and reset could be counted multiple times before longer episodes finished.

### Paper figure map

| Paper figure / section | CLI & key flags | Horizon | Logged metrics |
| --- | --- | --- | --- |
| Fig. 2b, Sec. 6.1, App. K (Toy 2D RL) | `dvg-rl --env-id Custom2D-v0 --custom-env-n-modes {3,4,5,6}` | 260k | `eval/eval_return` vs. `eval/step` |
| Fig. 3, Sec. 6.2, App. L.1 / Fig. 10 (MuJoCo) | `dvg-rl --env-id <Env>-v2 --model-type VAE` (+ noise flags) | 175k / 275k | `eval/eval_return` vs. `eval/step` |
| App. M.1 / Fig. 11 (RealNVP flow) | `dvg-rl --env-id <Env>-v2 --model-type flow --n-step-return 1` | 175k / 275k | `eval/eval_return` vs. `eval/step` |
| App. M.2 / Fig. 12 (No overestimation control) | Add `--tqc-drop-fraction 0.0` or `--no-double-q-min` | 175k / 275k | `eval/eval_return` vs. `eval/step` |
| App. M.3–M.6 / Figs. 13–18 (Sensitivity) | `--mmd-bandwidth`, `--observation-noise-mode large`, `--n-samples`, `--wm-layer-width` | 175k / 275k | `eval/eval_return` vs. `eval/step` |
| App. J / Figs. 4–5 (Toy supervised) | `dvg-toy-supervised --mode {mmd,l2} --[no-]use-sobolev` | 25k | `mmd_scores_eval`, `l2_mean_gradients`, `hessian_norm` |
| App. J.2 / Figs. 6–9 (Toy input noise) | Add `--input-noise-std {0.01,0.1,0.5}` (unlimited or `--limited-data --n-fixed-points {32..1024}`) | 25k | `l2_mean_gradients`, `hessian_norm` |

*Swap `-v2` for `-v5` if you don't have `mujoco210` / `mujoco-py` installed (exact returns won't match the paper's `-v2` curves).*

### 1. MuJoCo (Section 6.2, Appendices L–M)

All six MuJoCo tasks are `Ant-v2`, `HalfCheetah-v2`, `Hopper-v2`, `Humanoid-v2`, `InvertedDoublePendulum-v2`, and `Walker2d-v2` (or `-v5`). Training defaults to 275k steps on `Humanoid` and `Ant` and 175k on the other four, evaluating every 5k steps over 100 episodes (`eval/eval_return` vs. `eval/step`).

DSDPG (MSMMD Sobolev, cVAE world model):

```bash
dvg-rl --env-id Humanoid-v2 --critic-type max-sliced-MMD --use-action-gradient --model-type VAE --seed 1
```

Multiplicative observation noise (`U[0.8, 1.2]` per episode):

```bash
dvg-rl --env-id Ant-v2 --critic-type max-sliced-MMD --use-action-gradient \
  --observation-noise-type multiplicative --observation-noise-mode medium --seed 1
```

Gaussian dynamics noise:

```bash
dvg-rl --env-id Walker2d-v2 --critic-type max-sliced-MMD --use-action-gradient \
  --dynamics-noise-type gaussian --dynamics-noise-mode medium --seed 1
```

Other methods and ablations:

- **MMD Sobolev (DSDPG)**: `--critic-type MMD --use-action-gradient`
- **MAGE (Huber Sobolev)**: `--critic-type huber --use-action-gradient`
- **TD3-Huber**: `--critic-type huber --no-use-action-gradient`
- **Standard MSMMD**: `--critic-type max-sliced-MMD --no-use-action-gradient`
- **Standard MMD**: `--critic-type MMD --no-use-action-gradient`
- **IQN**: `--critic-type quantile --no-use-action-gradient`
- **RealNVP flow world model (Appendix M.1, Figure 11)**: add `--model-type flow --n-step-return 1`
- **No overestimation control (Appendix M.2, Figure 12)**: add `--tqc-drop-fraction 0.0` (distributional critics) or `--no-double-q-min` (deterministic critics)
- **Kernel bandwidth (Appendix M.3, Figures 13–14)**: `--mmd-bandwidth 10` or `--mmd-bandwidth 250` (default `100`)
- **Large observation noise (Appendix M.4, Figure 15)**: `--observation-noise-type multiplicative --observation-noise-mode large`
- **Sample count (Appendix M.5, Figures 16–17)**: `--n-samples 5` or `--n-samples 25` (default `10`)
- **Smaller world model (Appendix M.6, Figure 18)**: `--wm-layer-width 256` (default `1024`)

### 2. Toy 2D RL (`Custom2D-v0`, Section 6.1 and Appendix K)

Figure 2b sweeps `--custom-env-n-modes` in `{3, 4, 5, 6}` for 260k steps. Warmup (1k steps), evaluation (every 2.5k steps over 100 episodes), and 5% TQC truncation are set automatically, and all method flags from Section 1 apply here too:

```bash
dvg-rl --env-id Custom2D-v0 --custom-env-n-modes 5 \
  --critic-type max-sliced-MMD --use-action-gradient --seed 1
```

### 3. Toy supervised (Appendix J)

Runs train for 25k steps and log `mmd_scores_eval`, `l2_mean_outputs`, `l2_mean_gradients`, and `hessian_norm` every 1k steps. Pass `--no-use-sobolev` for the non-Sobolev baselines in Figures 4–5.

Unlimited data (Figures 4–5):

```bash
dvg-toy-supervised --mode mmd --use-sobolev --seed 0
dvg-toy-supervised --mode mmd --no-use-sobolev --seed 0
dvg-toy-supervised --mode l2 --use-sobolev --seed 0
dvg-toy-supervised --mode l2 --no-use-sobolev --seed 0
```

Limited data (Figure 5). Sweep `--n-fixed-points` in `{32, 64, 128, 256, 512, 1024}`:

```bash
dvg-toy-supervised --mode mmd --use-sobolev --limited-data --n-fixed-points 512 --seed 0
```

Input noise (Appendix J.2, Figures 6–9). Sweep `--input-noise-std` in `{0.01, 0.1, 0.5}` for both unlimited data and `--limited-data` with `--n-fixed-points` in `{32, 64, 128, 256, 512, 1024}`:

```bash
dvg-toy-supervised --mode l2 --use-sobolev --limited-data --n-fixed-points 128 --input-noise-std 0.1 --seed 0
```

### Rough runtime estimates

Approximate single-seed runtimes on one H100 GPU, based on Table 3 (62.5 s / 1k steps for MSMMD Sobolev, 40.0 s for MMD Sobolev, 31.3 s for Huber Sobolev on `Humanoid-v2`):

| Benchmark | Horizon | Estimated H100 runtime |
| --- | --- | --- |
| Toy supervised (`dvg-toy-supervised`) | 25k steps | ~1 min |
| MuJoCo (`Walker2d` / `Hopper` / `HalfCheetah`, MSMMD Sobolev) | 175k steps | ~2.5 h |
| Toy 2D RL (`Custom2D-v0`, MSMMD Sobolev) | 260k steps | ~3.5–4 h |
| MuJoCo (`Humanoid` / `Ant`, MSMMD Sobolev) | 275k steps | ~4.5 h |

## Citation

```bibtex
@inproceedings{debes2026distributionalvaluegradients,
  title     = {Distributional Value Gradients for Stochastic Environments},
  author    = {Debes, Baptiste and Tuytelaars, Tinne},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2601.20071},
  doi       = {10.48550/arXiv.2601.20071}
}
```

## Acknowledgments

The RL training loop builds on [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT License), the deterministic Sobolev baseline follows [MAGE](https://github.com/nnaisense/MAGE), and the observation noise wrapper is adapted from [noisyenv](https://github.com/UCL-IFT/noisyenv).

## License

Released under the [MIT License](LICENSE).
