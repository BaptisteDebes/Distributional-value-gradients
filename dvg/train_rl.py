"""Training script for Distributional Sobolev Deterministic Policy Gradient (DSDPG).

Supports all MuJoCo and Toy 2D (Custom2D-v0) benchmarks and ablations from
"Distributional Value Gradients for Stochastic Environments" (ICLR 2026).
Training loop structure adapted from CleanRL's TD3 JAX implementation.
"""

from dataclasses import dataclass
from functools import partial
import random
import time
from typing import Callable, Literal, Optional, Tuple

from beartype import beartype
import einops
import gymnasium as gym
from gymnasium.spaces.utils import flatten_space
import jax
from jax import lax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, jaxtyped
import numpy as np
import optax
import tyro

from dvg.divergences.mmd import compute_multi_mmd_fn, multiquadric_kernel
from dvg.divergences.slicing import max_sliced_mmd_batched
from dvg.envs.termination import make_termination_fn
from dvg.envs.wrappers import make_env_factory
from dvg.logging_utils import RunLogger
from dvg.models.cvae import VAEWorldModel
from dvg.models.flow import FlowWorldModel
from dvg.networks import Actor, AgentTrainState, QNetwork, TargetTrainState, distinct_copy, radamw
from dvg.normalizer import TransitionNormalizer
from dvg.replay_buffer import NstepReturnReplayBuffer


@dataclass
class RLArgs:
    """CLI arguments for MuJoCo and Custom2D-v0 RL runs."""

    env_id: str = "HalfCheetah-v5"
    seed: int = 1
    critic_type: Literal["max-sliced-MMD", "MMD", "huber", "L2", "quantile"] = "max-sliced-MMD"
    use_action_gradient: bool = True
    model_type: Literal["VAE", "flow"] = "VAE"
    use_wm: bool = True

    total_timesteps: Optional[int] = None
    learning_starts: Optional[int] = None
    eval_period: Optional[int] = None
    eval_episodes: int = 100
    n_step_return: Optional[int] = None

    learning_rate: float = 1e-4
    wm_learning_rate: float = 1e-4
    wm_weight_decay: float = 1e-4
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    exploration_noise: Optional[float] = None
    policy_frequency: int = 2
    utd: int = 10
    utd_wm: int = 5

    mmd_bandwidth: float = 100.0
    mmd_bias: bool = True
    n_samples: int = 10
    noise_dim: int = 64
    max_slicing_steps: int = 100
    max_slicing_lr: float = 1e-4
    action_grad_weight: float = 5.0
    tqc_drop_fraction: Optional[float] = None
    double_q_min: bool = True
    cvar_top_clip: float = 0.0

    wm_num_layers: Optional[int] = None
    wm_layer_width: Optional[int] = None
    kl_weight: Optional[float] = None
    latent_dim: Optional[int] = None
    gaussian_decoder: bool = False
    balanced_wm_loss: bool = False

    observation_noise_type: Literal["", "multiplicative"] = ""
    observation_noise_mode: Literal["", "small", "medium", "large"] = ""
    dynamics_noise_type: Literal["", "gaussian"] = ""
    dynamics_noise_mode: Literal["", "medium"] = ""
    custom_env_n_modes: int = 5

    bfloat16: bool = False
    track: bool = False
    wandb_project_name: str = "dvg"
    wandb_entity: Optional[str] = None
    log_file: Optional[str] = None


class ResolvedConfig:
    """Static config passed into JIT-compiled update functions."""

    def __init__(self, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


def _resolve_defaults(args: RLArgs) -> RLArgs:
    """Fill in task-dependent paper defaults for unset CLI options."""
    is_custom = args.env_id == "Custom2D-v0"
    base_env = args.env_id.rsplit("-", 1)[0]

    if args.total_timesteps is None:
        if is_custom:
            args.total_timesteps = 260_000
        elif base_env in ("Humanoid", "Ant"):
            args.total_timesteps = 275_000
        else:
            args.total_timesteps = 175_000

    if args.learning_starts is None:
        args.learning_starts = 1_000 if is_custom else 10_000
    if args.eval_period is None:
        args.eval_period = 2_500 if is_custom else 5_000
    if args.exploration_noise is None:
        args.exploration_noise = 0.2 if is_custom else 0.1
    if args.n_step_return is None:
        args.n_step_return = 1 if (is_custom or args.model_type == "flow") else 2
    if args.tqc_drop_fraction is None:
        args.tqc_drop_fraction = 0.05 if is_custom else 0.25
    if args.kl_weight is None:
        args.kl_weight = 1.0 if is_custom else 0.1
    if args.wm_num_layers is None:
        args.wm_num_layers = 4 if (is_custom or args.model_type == "flow") else 3
    if args.wm_layer_width is None:
        args.wm_layer_width = 512 if args.model_type == "flow" else 1024

    if args.critic_type == "quantile" and args.use_action_gradient:
        raise ValueError("Quantile regression (IQN) does not support use_action_gradient=True.")
    if args.use_action_gradient and not args.use_wm:
        raise ValueError("Sobolev action gradients require use_wm=True.")

    return args


@jaxtyped(typechecker=beartype)
def quantile_huber_loss_single(
    pred_quantiles: Float[Array, "n *d"],
    target_quantiles: Float[Array, "m *d"],
    taus: Float[Array, "n *d"],
    kappa: float = 1.0,
) -> Float[Array, ""]:
    """IQN pairwise quantile Huber loss for one state-action pair."""
    preds = pred_quantiles.reshape(-1)
    targets = target_quantiles.reshape(-1)
    tau = taus.reshape(-1)[:, None]

    # Pairwise quantile TD errors of shape (n, m).
    delta = targets[None, :] - preds[:, None]
    abs_delta = jnp.abs(delta)
    huber = jnp.where(abs_delta <= kappa, 0.5 * delta**2, kappa * (abs_delta - 0.5 * kappa))
    weight = jnp.abs(tau - (delta < 0).astype(jnp.float32))
    return (weight * huber / kappa).mean()


@partial(
    jax.jit,
    static_argnames=("cfg", "termination_fn"),
    donate_argnames=("critic_state1", "critic_state2"),
)
@jaxtyped(typechecker=beartype)
def update_critic(
    cfg: ResolvedConfig,
    actor_state: TargetTrainState,
    critic_state1: TargetTrainState,
    critic_state2: TargetTrainState,
    wm_state: Optional[TargetTrainState],
    observations: Float[Array, "b s_dim"],
    actions: Float[Array, "b a_dim"],
    next_observations: Float[Array, "b s_dim"],
    rewards: Float[Array, "b"],
    terminations: Float[Array, "b"],
    key: PRNGKeyArray,
    obs_normalizer: TransitionNormalizer,
    action_normalizer: TransitionNormalizer,
    delta_obs_normalizer: TransitionNormalizer,
    reward_normalizer: TransitionNormalizer,
    termination_fn: Callable[[Float[Array, "s_dim"], Float[Array, ""]], Float[Array, ""]],
) -> Tuple[TargetTrainState, TargetTrainState, dict[str, Float[Array, ""]]]:
    """Run one TD update on both critics (with optional Sobolev action gradients).

    Builds bootstrapped targets through the world model, updates both critics
    with the chosen loss, and Polyak-averages their target weights.
    """
    original_observations = observations
    observations_norm = obs_normalizer.normalize(observations)
    next_observations_norm = obs_normalizer.normalize(next_observations)

    l2_loss_fn = lambda pred, target: jnp.mean(
        optax.l2_loss(jnp.mean(pred, axis=0), jnp.mean(target, axis=0)), axis=0
    )
    huber_loss_fn = lambda pred, target: jnp.mean(
        optax.huber_loss(jnp.mean(pred, axis=0), jnp.mean(target, axis=0)), axis=0
    )
    mmd_eval_fn = compute_multi_mmd_fn(
        multiquadric_kernel,
        {"c": jnp.array([cfg.mmd_bandwidth], dtype=jnp.float32)},
        biased=cfg.mmd_bias,
    )

    def compute_target(
        observation: Float[Array, "s_dim"],
        original_observation: Float[Array, "s_dim"],
        action: Float[Array, "a_dim"],
        next_observation: Float[Array, "s_dim"],
        reward: Float[Array, ""],
        true_termination: Float[Array, ""],
        key_wm: PRNGKeyArray,
        key_pred: PRNGKeyArray,
    ) -> Tuple[Float[Array, "n_tgt"], Float[Array, "n_tgt"]]:
        action_norm = action_normalizer.normalize(action)

        @partial(jax.vmap, in_axes=(None, None, None, 0))
        def imagine_transition(obs_n, next_obs_n, rew, k_wm):
            if not cfg.use_wm:
                return next_obs_n, rew

            if cfg.model_type == "flow":
                x_ctx = jnp.concatenate([obs_n, action_norm], axis=-1)
                z = jax.random.normal(k_wm, shape=(cfg.wm.output_dim,))
                y_pred, _ = cfg.wm.apply(
                    {"params": wm_state.params},
                    z[None, :],
                    x_ctx[None, :],
                    method=cfg.wm.flow_inverse,
                )
                delta_s_norm, rew_norm = cfg.wm.unpack_out(y_pred[0])
                next_obs_delta = delta_obs_normalizer.denormalize(delta_s_norm)
                pred_rew = reward_normalizer.denormalize(rew_norm)
            else:
                if cfg.wm.latent_dim == 0:
                    z = jnp.zeros((0,))
                else:
                    mean_prior, std_prior = cfg.wm.apply(
                        {"params": wm_state.params},
                        obs_n,
                        action_norm,
                        method=cfg.wm.prior_compute,
                    )
                    z = cfg.wm.reparameterize(mean_prior, std_prior, k_wm)

                mean_ds, mean_r, std_ds, std_r = cfg.wm.apply(
                    {"params": wm_state.params},
                    obs_n,
                    action_norm,
                    z=z,
                    method=cfg.wm.decode,
                )
                _, key_rec = jax.random.split(k_wm)
                delta_s_norm = cfg.wm.reparameterize(mean_ds, std_ds, key_rec)
                rew_norm = cfg.wm.reparameterize(mean_r, std_r, key_rec)
                next_obs_delta = delta_obs_normalizer.denormalize(delta_s_norm)
                pred_rew = reward_normalizer.denormalize(rew_norm)

            pred_next_obs = obs_normalizer.normalize(original_observation + next_obs_delta)
            return pred_next_obs, pred_rew.squeeze()

        obs_from_orig = obs_normalizer.normalize(original_observation)
        # Imagined next state (1, s_dim) and reward (1,) for one world-model draw.
        keys_wm = jax.random.split(key_wm, 1)
        next_obs_k, rew_k = imagine_transition(
            obs_from_orig, next_observation, reward, keys_wm
        )

        @partial(jax.vmap, in_axes=(0, 0, 0, None))
        @partial(jax.vmap, in_axes=(0, None, None, None))
        def bootstrap(k_sample, next_obs_n, rew, buf_done):
            next_action = cfg.actor.apply(
                {"params": actor_state.target_params}, next_obs_n
            ).reshape(-1)
            k1, k2 = jax.random.split(k_sample)
            noise1 = cfg.noise_fn(k1, (cfg.noise_dim,))
            noise2 = cfg.noise_fn(k2, (cfg.noise_dim,))

            q1_next = cfg.critic.apply(
                {"params": critic_state1.target_params}, next_obs_n, next_action, noise1
            ).squeeze()
            q2_next = cfg.critic.apply(
                {"params": critic_state2.target_params}, next_obs_n, next_action, noise2
            ).squeeze()

            if cfg.use_wm:
                done_flag = termination_fn(obs_normalizer.denormalize(next_obs_n), rew)
            else:
                done_flag = lax.stop_gradient(buf_done.astype(jnp.float32))

            discount = cfg.gamma**cfg.n_step_return
            return (
                rew + (1.0 - done_flag) * discount * q1_next,
                rew + (1.0 - done_flag) * discount * q2_next,
            )

        # Twin bootstrap samples next_q1, next_q2 of shape (1, n_samples).
        keys_boot = jax.random.split(key_pred, cfg.n_samples).reshape(1, cfg.n_samples, -1)
        next_q1, next_q2 = bootstrap(keys_boot, next_obs_k, rew_k, true_termination)

        if cfg.n_samples == 1:
            next_q = jnp.minimum(next_q1, next_q2) if cfg.double_q_min else next_q1
        else:
            # Pool twin target distributions to (1, 2 * n_samples) and optionally truncate top atoms.
            pooled = jnp.sort(jnp.concatenate([next_q1, next_q2], axis=-1)).reshape(1, -1)
            if cfg.tqc_drop_fraction > 0.0:
                keep_k = max(1, int(pooled.shape[-1] * (1.0 - cfg.tqc_drop_fraction) + 0.5))
                _, bottom_idx = jax.lax.top_k(-pooled.ravel(), keep_k)
                next_q = pooled.ravel()[bottom_idx].reshape(1, -1)
            else:
                next_q = pooled

        # Flatten target return particles to shape (n_tgt,).
        next_q = einops.rearrange(next_q, "k s -> (k s)")
        return next_q, next_q

    @partial(jax.jacrev, argnums=(2,), has_aux=True)
    def target_value_and_action_grad(
        observation,
        original_observation,
        action,
        next_observation,
        reward,
        termination,
        key_wm,
        key_pred,
    ):
        return compute_target(
            observation,
            original_observation,
            action,
            next_observation,
            reward,
            termination,
            key_wm,
            key_pred,
        )

    key, key_wm_batch, key_pred_batch = jax.random.split(key, 3)
    keys_wm_batch = jax.random.split(key_wm_batch, observations.shape[0])
    keys_pred_batch = jax.random.split(key_pred_batch, observations.shape[0])

    # Target returns (b, n_tgt, 1), action gradients (b, n_tgt, a_dim), and joint Sobolev targets (b, n_tgt, 1 + a_dim).
    (next_action_grad,), next_q_value = jax.vmap(target_value_and_action_grad)(
        observations_norm,
        original_observations,
        actions,
        next_observations_norm,
        rewards,
        terminations,
        keys_wm_batch,
        keys_pred_batch,
    )
    next_q_value = next_q_value[:, :, None]
    next_sobolev = jnp.concatenate([next_q_value, next_action_grad], axis=-1)

    def critic_loss(params, key_loss: PRNGKeyArray) -> Tuple[Float[Array, ""], Float[Array, ""]]:
        key_noise, key_slice = jax.random.split(key_loss)
        # Critic input noise of shape (b, n_samples, noise_dim).
        latent_noise = cfg.noise_fn(key_noise, (observations.shape[0], cfg.n_samples, cfg.noise_dim))

        @partial(jax.vmap, in_axes=(0, 0, 0))
        def predict_values_and_grads(obs_raw, act, z_samples):
            @partial(jax.vmap, in_axes=(None, None, 0))
            @partial(jax.jacrev, argnums=(1,), has_aux=True)
            def eval_one(o, a, z):
                q_val = cfg.critic.apply(
                    {"params": params}, obs_normalizer.normalize(o), a, z
                ).squeeze()
                return q_val, q_val

            (act_jac,), q_vals = eval_one(obs_raw, act, z_samples)
            return q_vals, act_jac

        # Predicted returns (b, n_samples, 1), action gradients (b, n_samples, a_dim), and Sobolev vectors (b, n_samples, 1 + a_dim).
        pred_q, pred_action_grad = predict_values_and_grads(
            original_observations, actions, latent_noise
        )
        pred_q = pred_q[:, :, None]
        pred_sobolev = jnp.concatenate([pred_q, pred_action_grad], axis=-1)

        if cfg.critic_type == "MMD":
            if cfg.use_action_gradient:
                loss_per_item = jax.vmap(mmd_eval_fn)(pred_sobolev, next_sobolev)
            else:
                loss_per_item = jax.vmap(mmd_eval_fn)(pred_q, next_q_value)
        elif cfg.critic_type == "max-sliced-MMD":
            if cfg.use_action_gradient:
                loss_per_item = max_sliced_mmd_batched(
                    pred_sobolev,
                    next_sobolev,
                    key_slice,
                    mmd_fn=mmd_eval_fn,
                    steps=cfg.max_slicing_steps,
                    lr=cfg.max_slicing_lr,
                )
            else:
                loss_per_item = max_sliced_mmd_batched(
                    pred_q,
                    next_q_value,
                    key_slice,
                    mmd_fn=mmd_eval_fn,
                    steps=cfg.max_slicing_steps,
                    lr=cfg.max_slicing_lr,
                )
        elif cfg.critic_type == "huber":
            loss_per_item = jax.vmap(huber_loss_fn)(pred_q, next_q_value)
            if cfg.use_action_gradient:
                loss_per_item = loss_per_item + cfg.action_grad_weight * jax.vmap(huber_loss_fn)(
                    pred_action_grad, next_action_grad
                )
        elif cfg.critic_type == "L2":
            loss_per_item = jax.vmap(l2_loss_fn)(pred_q, next_q_value)
            if cfg.use_action_gradient:
                loss_per_item = loss_per_item + cfg.action_grad_weight * jax.vmap(l2_loss_fn)(
                    pred_action_grad, next_action_grad
                )
        elif cfg.critic_type == "quantile":
            loss_per_item = jax.vmap(quantile_huber_loss_single)(
                pred_q, next_q_value, latent_noise
            )
        else:
            raise ValueError(f"Unknown critic_type: {cfg.critic_type}")

        loss_mean = loss_per_item.mean()
        return loss_mean, pred_q.mean()

    key_loss1, key_loss2 = jax.random.split(key)
    (loss1, q_mean1), grads1 = jax.value_and_grad(critic_loss, has_aux=True)(
        critic_state1.params, key_loss1
    )
    (_, _), grads2 = jax.value_and_grad(critic_loss, has_aux=True)(
        critic_state2.params, key_loss2
    )

    critic_state1 = critic_state1.apply_gradients(grads=grads1)
    critic_state2 = critic_state2.apply_gradients(grads=grads2)

    critic_state1 = critic_state1.replace(
        target_params=optax.incremental_update(
            critic_state1.params, critic_state1.target_params, cfg.tau
        )
    )
    critic_state2 = critic_state2.replace(
        target_params=optax.incremental_update(
            critic_state2.params, critic_state2.target_params, cfg.tau
        )
    )

    return critic_state1, critic_state2, {"critic_loss": loss1, "critic_values": q_mean1}


@partial(jax.jit, static_argnames=("cfg",), donate_argnames=("actor_state",))
@jaxtyped(typechecker=beartype)
def update_actor(
    cfg: ResolvedConfig,
    actor_state: TargetTrainState,
    critic_state1: TargetTrainState,
    observations: Float[Array, "b s_dim"],
    key: PRNGKeyArray,
    obs_normalizer: TransitionNormalizer,
) -> Tuple[TargetTrainState, Float[Array, ""]]:
    """Update the deterministic policy to maximize the critic's expected return."""
    obs_norm = obs_normalizer.normalize(observations)

    def actor_loss(params) -> Float[Array, ""]:
        # Policy actions of shape (b, a_dim).
        actions = cfg.actor.apply({"params": params}, obs_norm)

        @partial(jax.vmap, in_axes=(0, 0, 0))
        def neg_value(obs_one, act_one, keys_one):
            @partial(jax.vmap, in_axes=(None, None, 0))
            def sample_q(o, a, k):
                noise = cfg.noise_fn(k, (cfg.noise_dim,))
                return cfg.critic.apply({"params": critic_state1.params}, o, a, noise)

            # Sampled return particles zs of shape (n_samples, 1).
            zs = sample_q(obs_one, act_one, keys_one)
            if cfg.cvar_top_clip > 0.0:
                keep_k = max(1, int(zs.shape[0] * (1.0 - cfg.cvar_top_clip) + 0.5))
                _, bottom_idx = jax.lax.top_k(-zs.reshape(-1), keep_k)
                return -zs[bottom_idx].mean()
            return -zs.mean()

        # Per-transition and per-particle PRNG keys of shape (b, n_samples, key_dim).
        keys = jax.random.split(key, observations.shape[0] * cfg.n_samples).reshape(
            observations.shape[0], cfg.n_samples, -1
        )
        return neg_value(obs_norm, actions, keys).mean()

    loss_val, grads = jax.value_and_grad(actor_loss)(actor_state.params)
    actor_state = actor_state.apply_gradients(grads=grads)
    actor_state = actor_state.replace(
        target_params=optax.incremental_update(
            actor_state.params, actor_state.target_params, cfg.tau
        )
    )
    return actor_state, loss_val


@partial(jax.jit, static_argnames=("cfg",), donate_argnames=("wm_state",))
@jaxtyped(typechecker=beartype)
def update_world_model(
    cfg: ResolvedConfig,
    wm_state: TargetTrainState,
    observations: Float[Array, "b s_dim"],
    actions: Float[Array, "b a_dim"],
    next_observations: Float[Array, "b s_dim"],
    rewards: Float[Array, "b"],
    obs_normalizer: TransitionNormalizer,
    action_normalizer: TransitionNormalizer,
    delta_obs_normalizer: TransitionNormalizer,
    reward_normalizer: TransitionNormalizer,
    key: PRNGKeyArray,
) -> Tuple[TargetTrainState, dict[str, Float[Array, ""]]]:
    """Run one gradient step on the cVAE or RealNVP world model."""
    # Normalized batch tensors: obs/delta_obs (b, s_dim), act (b, a_dim), rew (b, 1).
    obs_norm = obs_normalizer.normalize(observations)
    act_norm = action_normalizer.normalize(actions)
    rew_norm = reward_normalizer.normalize(rewards).reshape(-1, 1)
    delta_obs_norm = delta_obs_normalizer.normalize(next_observations - observations)

    def rel_l2(pred: Float[Array, "b d"], target: Float[Array, "b d"]) -> Float[Array, ""]:
        return jnp.mean(
            jnp.linalg.norm(pred - target, axis=-1)
            / (jnp.linalg.norm(target, axis=-1) + 1e-8)
        )

    @jax.vmap
    def kl_gauss(
        mean_q: Float[Array, "z_dim"],
        std_q: Float[Array, "z_dim"],
        mean_p: Float[Array, "z_dim"],
        std_p: Float[Array, "z_dim"],
    ) -> Float[Array, ""]:
        var_q = jnp.square(std_q)
        var_p = jnp.square(std_p)
        return jnp.sum(
            0.5 * (jnp.log(var_p / var_q) + (var_q + jnp.square(mean_q - mean_p)) / var_p - 1.0)
        )

    def vae_loss(
        params, rng: PRNGKeyArray
    ) -> Tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        rng, key_enc, key_prior, key_dec = jax.random.split(rng, 4)
        # Packed world-model targets [reward, delta_obs] of shape (b, 1 + s_dim).
        y = cfg.wm.pack_out(delta_obs_norm, rew_norm)

        if cfg.wm.latent_dim == 0:
            z = jnp.zeros((obs_norm.shape[0], 0))
            z_prior = z
            kl_per_sample = jnp.zeros((obs_norm.shape[0],))
            avg_kl_per_dim = jnp.array(0.0)
        else:
            mean, std = cfg.wm.apply(
                {"params": params}, y, obs_norm, act_norm, method=cfg.wm.encode
            )
            z = cfg.wm.reparameterize(mean, std, key_enc)
            mean_prior, std_prior = cfg.wm.apply(
                {"params": params}, obs_norm, act_norm, method=cfg.wm.prior_compute
            )
            z_prior = cfg.wm.reparameterize(mean_prior, std_prior, key_prior)
            kl_per_sample = kl_gauss(mean, std, mean_prior, std_prior)
            avg_kl_per_dim = kl_per_sample.mean() / cfg.wm.latent_dim

        mean_s, mean_r, std_s, std_r = cfg.wm.apply(
            {"params": params}, obs_norm, act_norm, z=z, method=cfg.wm.decode
        )
        mean_s_p, mean_r_p, std_s_p, std_r_p = cfg.wm.apply(
            {"params": params}, obs_norm, act_norm, z=z_prior, method=cfg.wm.decode
        )

        state_pred = cfg.wm.reparameterize(mean_s, std_s, key_dec)
        reward_pred = cfg.wm.reparameterize(mean_r, std_r, key_dec)
        state_pred_prior = cfg.wm.reparameterize(mean_s_p, std_s_p, key_dec)
        reward_pred_prior = cfg.wm.reparameterize(mean_r_p, std_r_p, key_dec)

        if cfg.gaussian_decoder:
            state_loss = 0.5 * (
                ((mean_s - delta_obs_norm) ** 2) / (std_s**2) + 2.0 * jnp.log(std_s)
            ).sum(axis=-1)
            reward_loss = 0.5 * (
                ((mean_r - rew_norm) ** 2) / (std_r**2) + 2.0 * jnp.log(std_r)
            ).sum(axis=-1)
        else:
            state_loss = ((mean_s - delta_obs_norm) ** 2).sum(axis=-1)
            reward_loss = ((mean_r - rew_norm) ** 2).sum(axis=-1)

        if cfg.balanced_wm_loss:
            dim = delta_obs_norm.shape[-1]
            state_loss = state_loss * ((dim + 1.0) / dim)
            reward_loss = reward_loss * (dim + 1.0)

        total = state_loss + reward_loss
        if cfg.wm.latent_dim > 0:
            total = total + cfg.kl_weight * kl_per_sample

        stats = {
            "vae_avg_kl_per_dim": avg_kl_per_dim,
            "vae_l2_relative_error_delta_obs": rel_l2(state_pred, delta_obs_norm),
            "vae_l2_relative_error_reward": rel_l2(reward_pred, rew_norm),
            "vae_prior_l2_relative_error_delta_obs": rel_l2(state_pred_prior, delta_obs_norm),
            "vae_prior_l2_relative_error_reward": rel_l2(reward_pred_prior, rew_norm),
        }
        return total.mean(), stats

    def flow_loss(
        params, rng: PRNGKeyArray
    ) -> Tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        # Packed targets y (b, 1 + s_dim) conditioned on x (b, s_dim + a_dim).
        y = cfg.wm.pack_out(delta_obs_norm, rew_norm)
        x = jnp.concatenate([obs_norm, act_norm], axis=-1)
        logp = cfg.wm.apply({"params": params}, y, x, method=cfg.wm.logprob)
        nll = -jnp.mean(logp)

        z, _ = cfg.wm.apply({"params": params}, y, obs_norm, act_norm, method=cfg.wm.encode)
        y_rec = cfg.wm.apply({"params": params}, obs_norm, act_norm, z=z, method=cfg.wm.decode)
        state_rec, reward_rec = cfg.wm.unpack_out(y_rec)
        stats = {
            "nll": nll,
            "l2_rel_state": rel_l2(state_rec, delta_obs_norm),
            "l2_rel_reward": rel_l2(reward_rec, rew_norm),
        }
        return nll, stats

    loss_fn = flow_loss if cfg.model_type == "flow" else vae_loss
    (_, stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(wm_state.params, key)
    wm_state = wm_state.apply_gradients(grads=grads)
    return wm_state, stats


def eval_policy(
    eval_env: gym.vector.SyncVectorEnv,
    select_action: Callable[[np.ndarray], np.ndarray],
    seed: int,
    eval_episodes: int = 100,
    step: Optional[int] = None,
) -> Tuple[float, float]:
    """Evaluate a policy over parallel envs and return (mean, median)."""
    observations, _ = eval_env.reset(seed=seed + 100)
    rewards = np.zeros(eval_episodes, dtype=np.float32)
    final_returns = np.empty(eval_episodes, dtype=np.float32)
    active = np.ones(eval_episodes, dtype=bool)

    while active.any():
        actions = np.asarray(select_action(observations))
        next_obs, step_rewards, terminated, truncated, _ = eval_env.step(actions)
        rewards += step_rewards * active
        done = terminated | truncated
        newly_done = active & done
        if np.any(newly_done):
            final_returns[newly_done] = rewards[newly_done]
            active[newly_done] = False
        observations = next_obs

    mean_return = float(np.mean(final_returns))
    median_return = float(np.median(final_returns))
    std_return = float(np.std(final_returns))
    step_prefix = f"step={step:6d} | " if step is not None else ""
    print(
        f"{step_prefix}Eval over {eval_episodes} episodes | "
        f"mean={mean_return:.3f} +/- {std_return:.3f} | median={median_return:.3f}"
    )
    return mean_return, median_return


def _extract_final_obs(infos: dict, idx: int, fallback: np.ndarray) -> np.ndarray:
    """Read final obs across Gymnasium >=1.0 (final_obs) and 0.29 (final_observation)."""
    if "final_obs" in infos and infos["final_obs"][idx] is not None:
        return infos["final_obs"][idx]
    if "final_observation" in infos and infos["final_observation"][idx] is not None:
        return infos["final_observation"][idx]
    return fallback


def _extract_finished_episode(infos: dict) -> Optional[Tuple[float, int]]:
    """Return (episodic_return, episodic_length) if an episode finished on this step."""
    if "_final_info" in infos and np.any(infos["_final_info"]):
        idx = int(np.where(infos["_final_info"])[0][0])
        ep = infos["final_info"]["episode"]
        return float(ep["r"][idx]), int(ep["l"][idx])
    if "final_info" in infos and isinstance(infos["final_info"], (list, np.ndarray)):
        for info in infos["final_info"]:
            if info is not None and "episode" in info:
                return float(info["episode"]["r"]), int(info["episode"]["l"])
    return None


def run_experiment(args: RLArgs) -> dict[str, float]:
    """Run one training and evaluation loop."""
    args = _resolve_defaults(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    key, actor_key, critic_key, wm_key = jax.random.split(key, 4)

    env_factory = make_env_factory(
        env_id=args.env_id,
        seed=args.seed,
        custom_env_n_modes=args.custom_env_n_modes,
        observation_noise_type=args.observation_noise_type,
        observation_noise_mode=args.observation_noise_mode,
        dynamics_noise_type=args.dynamics_noise_type,
        dynamics_noise_mode=args.dynamics_noise_mode,
        record_stats=True,
    )
    eval_env_factory = make_env_factory(
        env_id=args.env_id,
        seed=args.seed,
        custom_env_n_modes=args.custom_env_n_modes,
        observation_noise_type=args.observation_noise_type,
        observation_noise_mode=args.observation_noise_mode,
        dynamics_noise_type=args.dynamics_noise_type,
        dynamics_noise_mode=args.dynamics_noise_mode,
        record_stats=False,
    )

    vec_kwargs = {}
    if hasattr(gym.vector, "AutoresetMode"):
        vec_kwargs["autoreset_mode"] = gym.vector.AutoresetMode.SAME_STEP
    envs = gym.vector.SyncVectorEnv([env_factory], **vec_kwargs)
    eval_env = gym.vector.SyncVectorEnv([eval_env_factory for _ in range(args.eval_episodes)])

    action_space = envs.single_action_space
    observation_space = envs.single_observation_space
    assert isinstance(action_space, gym.spaces.Box), "Only continuous Box action spaces are supported."

    state_dim = int(np.prod(flatten_space(observation_space).shape))
    action_dim = int(np.prod(flatten_space(action_space).shape))

    obs, _ = envs.reset(seed=args.seed)
    custom_is_done = (
        envs.get_attr("custom_env")[0].is_done_from_obs_and_reward
        if args.env_id == "Custom2D-v0"
        else None
    )
    termination_fn = make_termination_fn(args.env_id, custom_is_done=custom_is_done)

    compute_dtype = jnp.bfloat16 if args.bfloat16 else jnp.float32
    actor = Actor(
        action_dim=action_dim,
        action_scale=jnp.array((action_space.high - action_space.low) / 2.0, dtype=jnp.float32),
        action_bias=jnp.array((action_space.high + action_space.low) / 2.0, dtype=jnp.float32),
        dtype=jnp.float32,
    )
    actor_params = actor.init(actor_key, jnp.asarray(obs, dtype=jnp.float32))["params"]
    actor_state = TargetTrainState.create(
        apply_fn=actor.apply,
        params=actor_params,
        target_params=distinct_copy(actor_params),
        tx=optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.radam(learning_rate=args.learning_rate),
        ),
    )

    if args.critic_type in ("MMD", "max-sliced-MMD"):
        noise_dim = args.noise_dim
        n_samples = args.n_samples
        noise_fn = jax.random.normal
    elif args.critic_type == "quantile":
        noise_dim = 1
        n_samples = args.n_samples
        noise_fn = jax.random.uniform
    else:
        noise_dim = 0
        n_samples = 1
        noise_fn = jax.random.uniform

    critic_key1, critic_key2 = jax.random.split(critic_key)
    critic = QNetwork(dtype=compute_dtype)
    dummy_obs = jnp.asarray(obs[0].reshape((1, -1)), dtype=jnp.float32)
    dummy_act = jnp.asarray(action_space.sample().reshape((1, -1)), dtype=jnp.float32)
    dummy_noise = jnp.zeros((1, noise_dim), dtype=jnp.float32)

    critic_params1 = critic.init(critic_key1, dummy_obs, dummy_act, dummy_noise)["params"]
    critic_params2 = critic.init(critic_key2, dummy_obs, dummy_act, dummy_noise)["params"]
    critic_tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.radam(learning_rate=args.learning_rate),
    )
    critic_state1 = TargetTrainState.create(
        apply_fn=critic.apply,
        params=critic_params1,
        target_params=distinct_copy(critic_params1),
        tx=critic_tx,
    )
    critic_state2 = TargetTrainState.create(
        apply_fn=critic.apply,
        params=critic_params2,
        target_params=distinct_copy(critic_params2),
        tx=critic_tx,
    )

    wm_model = None
    wm_state = None
    latent_dim = args.latent_dim
    if args.use_wm:
        if args.model_type == "VAE":
            if latent_dim is None:
                latent_dim = 1 if args.env_id == "Custom2D-v0" else max(state_dim + 1, 1)
            wm_model = VAEWorldModel(
                num_layers=args.wm_num_layers,
                layer_width=args.wm_layer_width,
                output_dim=state_dim + 1,
                latent_dim=latent_dim,
                dtype=compute_dtype,
                gaussian_decoder=args.gaussian_decoder,
            )
        else:
            latent_dim = state_dim + 1
            wm_model = FlowWorldModel(
                num_layers=args.wm_num_layers,
                layer_width=args.wm_layer_width,
                output_dim=state_dim + 1,
                x_dim=state_dim + action_dim,
            )

        wm_params = wm_model.init(
            wm_key,
            jnp.zeros((1, state_dim + 1)),
            jnp.zeros((1, state_dim)),
            jnp.zeros((1, action_dim)),
            wm_key.reshape((1, -1)),
        )["params"]
        wm_state = TargetTrainState.create(
            apply_fn=wm_model.apply,
            params=wm_params,
            target_params=None,
            tx=optax.chain(
                optax.clip_by_global_norm(1.0),
                radamw(learning_rate=args.wm_learning_rate, weight_decay=args.wm_weight_decay),
            ),
        )

    cfg = ResolvedConfig(
        actor=actor,
        critic=critic,
        wm=wm_model,
        critic_type=args.critic_type,
        use_action_gradient=args.use_action_gradient,
        use_wm=args.use_wm,
        model_type=args.model_type,
        gamma=args.gamma,
        tau=args.tau,
        n_step_return=args.n_step_return,
        mmd_bandwidth=args.mmd_bandwidth,
        mmd_bias=args.mmd_bias,
        n_samples=n_samples,
        noise_dim=noise_dim,
        noise_fn=noise_fn,
        max_slicing_steps=args.max_slicing_steps,
        max_slicing_lr=args.max_slicing_lr,
        action_grad_weight=args.action_grad_weight,
        tqc_drop_fraction=args.tqc_drop_fraction,
        double_q_min=args.double_q_min,
        cvar_top_clip=args.cvar_top_clip,
        kl_weight=args.kl_weight,
        gaussian_decoder=args.gaussian_decoder,
        balanced_wm_loss=args.balanced_wm_loss,
    )

    run_name = (
        f"{args.env_id}__{args.critic_type}_sob{int(args.use_action_gradient)}_"
        f"{args.model_type}__s{args.seed}__{int(time.time())}"
    )
    run_config = vars(args) | {"resolved_latent_dim": latent_dim}
    logger = RunLogger(
        enabled=args.track,
        project=args.wandb_project_name,
        entity=args.wandb_entity,
        config=run_config,
        name=run_name,
        define_rl_metrics=True,
        log_file=args.log_file,
    )

    rb = NstepReturnReplayBuffer(
        state_dim=state_dim,
        action_dim=action_dim,
        max_size=args.buffer_size,
        gamma=args.gamma,
        n_step=args.n_step_return,
        parallel_env=1,
    )

    obs_normalizer = TransitionNormalizer.initialize()
    action_normalizer = TransitionNormalizer.initialize()
    delta_obs_normalizer = TransitionNormalizer.initialize()
    reward_normalizer = TransitionNormalizer.initialize()

    train_state = AgentTrainState(
        actor_state=actor_state,
        critic_state1=critic_state1,
        critic_state2=critic_state2,
        wm_state=wm_state,
        total_it=0,
    )

    @jax.jit
    @jaxtyped(typechecker=beartype)
    def select_action_jit(
        params,
        normalizer: TransitionNormalizer,
        raw_obs: Float[Array, "b s_dim"],
    ) -> Float[Array, "b a_dim"]:
        return actor.apply({"params": params}, normalizer.normalize(raw_obs))

    sps_time = time.time()
    n_episodes = 0
    actor_loss_val = jnp.array(0.0)
    last_eval = {"eval_return": float("nan"), "eval_return_median": float("nan")}

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts:
            actions = np.array([action_space.sample()], dtype=np.float32)
        else:
            raw_actions = select_action_jit(
                train_state.actor_state.params,
                obs_normalizer,
                jnp.asarray(obs, dtype=jnp.float32),
            )
            noise = np.random.normal(
                0.0,
                np.asarray(actor.action_scale) * args.exploration_noise,
                size=(1, action_dim),
            )
            actions = np.clip(
                np.asarray(jax.device_get(raw_actions)) + noise,
                action_space.low,
                action_space.high,
            ).astype(np.float32)

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        ep_done = _extract_finished_episode(infos)
        if ep_done is not None:
            ep_r, ep_l = ep_done
            print(f"global_step={global_step} | episodic_return={ep_r:.2f} | length={ep_l}")
            logger.log(
                {
                    "exploration/episodic_return": ep_r,
                    "exploration/episodic_length": ep_l,
                    "exploration/step": global_step,
                },
                commit=False,
            )

        real_next_obs = next_obs.copy()
        if terminations[0] or truncations[0]:
            real_next_obs[0] = _extract_final_obs(infos, 0, next_obs[0])
            n_episodes += 1

        obs_normalizer = obs_normalizer.update(obs[0].reshape((1, -1)))
        action_normalizer = action_normalizer.update(actions[0].reshape((1, -1)))

        n_step_obs, n_step_reward, n_step_next_obs = rb.add(
            obs[0],
            real_next_obs[0],
            actions[0],
            float(rewards[0]),
            float(terminations[0]),
        )

        if args.n_step_return > 1:
            if n_step_reward is not None:
                reward_normalizer = reward_normalizer.update(n_step_reward)
            if n_step_next_obs is not None:
                delta_obs_normalizer = delta_obs_normalizer.update(
                    (n_step_next_obs - n_step_obs).reshape((1, -1))
                )
        else:
            reward_normalizer = reward_normalizer.update(rewards)
            delta_obs_normalizer = delta_obs_normalizer.update(
                (real_next_obs - obs).reshape((1, -1))
            )

        obs = next_obs

        if global_step > args.learning_starts:
            critic_stats = {}

            for _ in range(args.utd):
                batch = rb.sample(args.batch_size)
                key, q_key, a_key = jax.random.split(key, 3)

                batch_obs = jnp.asarray(batch.observations)
                batch_act = jnp.asarray(batch.actions)
                batch_next_obs = jnp.asarray(batch.next_observations)
                batch_rew = jnp.asarray(batch.rewards.reshape(-1))
                batch_done = jnp.asarray(batch.dones.reshape(-1))

                c1, c2, critic_stats = update_critic(
                    cfg,
                    train_state.actor_state,
                    train_state.critic_state1,
                    train_state.critic_state2,
                    train_state.wm_state,
                    batch_obs,
                    batch_act,
                    batch_next_obs,
                    batch_rew,
                    batch_done,
                    q_key,
                    obs_normalizer,
                    action_normalizer,
                    delta_obs_normalizer,
                    reward_normalizer,
                    termination_fn,
                )
                train_state = train_state._replace(critic_state1=c1, critic_state2=c2)

                if train_state.total_it % args.policy_frequency == 0:
                    a_state, actor_loss_val = update_actor(
                        cfg,
                        train_state.actor_state,
                        train_state.critic_state1,
                        batch_obs,
                        a_key,
                        obs_normalizer,
                    )
                    train_state = train_state._replace(actor_state=a_state)

            wm_stats = None
            if args.use_wm:
                for _ in range(args.utd_wm):
                    wm_batch = rb.sample(args.batch_size)
                    key, wm_step_key = jax.random.split(key)
                    new_wm_state, wm_stats = update_world_model(
                        cfg,
                        train_state.wm_state,
                        jnp.asarray(wm_batch.observations),
                        jnp.asarray(wm_batch.actions),
                        jnp.asarray(wm_batch.next_observations),
                        jnp.asarray(wm_batch.rewards.reshape(-1)),
                        obs_normalizer,
                        action_normalizer,
                        delta_obs_normalizer,
                        reward_normalizer,
                        wm_step_key,
                    )
                    train_state = train_state._replace(wm_state=new_wm_state)

            train_state = train_state._replace(total_it=train_state.total_it + 1)

            if global_step % 100 == 0:
                sps = int(100.0 / max(time.time() - sps_time, 1e-6))
                sps_time = time.time()
                c_loss = float(critic_stats["critic_loss"])
                c_val = float(critic_stats["critic_values"])
                a_loss = float(actor_loss_val)

                metrics = {
                    "losses/critic_loss": c_loss,
                    "losses/critic_values": c_val,
                    "losses/actor_loss": a_loss,
                    "losses/step": global_step,
                    "charts/SPS": sps,
                    "charts/n_episodes": n_episodes,
                    "charts/step": global_step,
                }
                if wm_stats is not None:
                    for k_stat, v_stat in wm_stats.items():
                        metrics[f"world_model/{k_stat}"] = float(v_stat)
                    metrics["world_model/step"] = global_step
                logger.log(metrics, commit=False)

                if global_step % 1_000 == 0:
                    print(
                        f"step={global_step:6d} | SPS={sps:3d} | "
                        f"critic_loss={c_loss:.4f} | q={c_val:.2f} | actor_loss={a_loss:.2f}"
                    )

            if global_step % args.eval_period == 0:
                select_action = lambda eval_obs: jax.device_get(
                    select_action_jit(
                        train_state.actor_state.params,
                        obs_normalizer,
                        jnp.asarray(eval_obs, dtype=jnp.float32),
                    )
                )
                # Re-seed Custom2D-v0 each evaluation to draw fresh starts and bonus modes.
                eval_seed = (
                    args.seed + global_step if args.env_id == "Custom2D-v0" else args.seed
                )
                mean_ret, median_ret = eval_policy(
                    eval_env,
                    select_action,
                    seed=eval_seed,
                    eval_episodes=args.eval_episodes,
                    step=global_step,
                )
                last_eval = {"eval_return": mean_ret, "eval_return_median": median_ret}
                logger.log(
                    {
                        "eval/eval_return": mean_ret,
                        "eval/eval_return_median": median_ret,
                        "eval/step": global_step,
                    },
                    commit=False,
                )

            logger.log({}, commit=True)

    envs.close()
    eval_env.close()
    logger.finish()
    return last_eval


def main() -> None:
    """CLI entry point for DSDPG and baseline RL experiments."""
    args = tyro.cli(RLArgs)
    run_experiment(args)


if __name__ == "__main__":
    main()
