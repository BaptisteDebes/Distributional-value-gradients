"""Toy supervised benchmark (Appendix J).

Fits f(x, a) = a * sin(x) (x ~ Uniform[0, 5], a uniform in {0, 1, 2, 3, 4})
using an MMD generator or an L2 regressor, with or without Sobolev gradients.
"""

from dataclasses import dataclass, field
from functools import partial
import time
from typing import Callable, Literal, Tuple

from beartype import beartype
import einops
import flax.linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, jaxtyped
import optax
import tyro

from dvg.divergences.mmd import (
    compute_multi_mmd_fn,
    gaussian_kernel,
    rational_quadratic_kernel,
)
from dvg.logging_utils import RunLogger


@dataclass
class ToySupervisedArgs:
    """CLI arguments for the Appendix J toy supervised benchmark."""

    seed: int = 0
    mode: Literal["mmd", "l2"] = "mmd"
    use_sobolev: bool = True
    limited_data: bool = False
    n_fixed_points: int = 512
    batch_size: int = 256
    input_noise_std: float = 0.0
    num_steps: int = 25_000
    eval_interval: int = 1_000
    n_samples_target: int = 4
    n_samples_pred: int = 4
    n_eval_points: int = 10_000
    n_eval_samples: int = 25
    noise_dim: int = 10
    num_hidden_layers: int = 2
    layer_width: int = 256
    learning_rate: float = 1e-3
    mmd_bias: bool = True
    modes: Tuple[float, ...] = field(default_factory=lambda: (0.0, 1.0, 2.0, 3.0, 4.0))
    track: bool = False
    wandb_project_name: str = "dvg-toy-supervised"
    wandb_entity: str | None = None
    log_file: str | None = None


class SinusoidGenerator(nn.Module):
    """MLP mapping (x, noise) to scalar outputs with SiLU activations."""

    num_hidden_layers: int = 2
    layer_width: int = 256
    output_dim: int = 1

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        x: Float[Array, "*b 1"],
        noise: Float[Array, "*b n_dim"],
    ) -> Float[Array, "*b out_dim"]:
        h = jnp.concatenate([x, noise], axis=-1)
        for _ in range(self.num_hidden_layers):
            h = nn.silu(nn.Dense(self.layer_width)(h))
        return nn.Dense(self.output_dim)(h)


def make_sinusoid_sampler(
    modes: Tuple[float, ...], n_samples: int
) -> Callable[
    [Array], Tuple[Float[Array, "b 1"], Float[Array, "b n 1"], Float[Array, "b n 1"]]
]:
    """Return a batched sampler for (x, f(x, a), df/dx(x, a))."""
    modes_arr = jnp.asarray(modes, dtype=jnp.float32)

    @jaxtyped(typechecker=beartype)
    def sample_one(
        key: PRNGKeyArray,
    ) -> Tuple[Float[Array, "1"], Float[Array, "n 1"], Float[Array, "n 1"]]:
        key_x, key_a = jax.random.split(key)
        x = jax.random.uniform(key_x, shape=(1,), minval=0.0, maxval=5.0)
        a_indices = jax.random.randint(key_a, shape=(n_samples,), minval=0, maxval=len(modes))
        amplitudes = modes_arr[a_indices]

        def eval_mode(
            x_val: Float[Array, "1"], amp: Float[Array, ""]
        ) -> Tuple[Float[Array, "1"], Float[Array, "1"]]:
            y = amp * jnp.sin(x_val)
            return y, y

        def sample_y_and_grad(
            amp: Float[Array, ""]
        ) -> Tuple[Float[Array, "1"], Float[Array, "1"]]:
            jac, val = jax.jacrev(eval_mode, argnums=0, has_aux=True)(x, amp)
            return val, jac.reshape(-1)

        # Sampled function values and derivatives of shape (n_samples, 1).
        y_vals, dy_dx_vals = jax.vmap(sample_y_and_grad)(amplitudes)
        return x, y_vals, dy_dx_vals

    return jax.jit(jax.vmap(sample_one))


def run_experiment(args: ToySupervisedArgs) -> dict[str, float]:
    """Run one toy supervised experiment and return the last eval metrics."""
    deterministic = args.mode == "l2"
    noise_dim = 0 if deterministic else args.noise_dim
    batch_size = args.n_fixed_points if args.limited_data else args.batch_size

    run_name = (
        f"sinusoid__{args.mode}__sob_{args.use_sobolev}__"
        f"lim_{args.limited_data}_n{args.n_fixed_points}__"
        f"noise_{args.input_noise_std}__s{args.seed}__{int(time.time())}"
    )
    logger = RunLogger(
        enabled=args.track,
        project=args.wandb_project_name,
        entity=args.wandb_entity,
        config=vars(args),
        name=run_name,
        define_rl_metrics=False,
        log_file=args.log_file,
    )

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)

    model = SinusoidGenerator(
        num_hidden_layers=args.num_hidden_layers,
        layer_width=args.layer_width,
        output_dim=1,
    )
    params = model.init(init_key, jnp.zeros((1, 1)), jnp.zeros((1, noise_dim)))["params"]
    state = TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optax.radam(learning_rate=args.learning_rate, b1=0.5, b2=0.9),
    )

    train_sampler = make_sinusoid_sampler(args.modes, args.n_samples_target)
    eval_sampler = make_sinusoid_sampler(args.modes, args.n_eval_samples)

    rbf_sigmas = jnp.array([0.01, 0.05, 0.1, 0.5, 1.0, 10.0, 100.0], dtype=jnp.float32)
    train_mmd_fn = compute_multi_mmd_fn(
        gaussian_kernel, {"sigma": rbf_sigmas}, biased=args.mmd_bias
    )
    eval_mmd_fn = compute_multi_mmd_fn(
        rational_quadratic_kernel,
        {"alpha": jnp.array([1.0], dtype=jnp.float32)},
        biased=args.mmd_bias,
    )

    @jaxtyped(typechecker=beartype)
    def value_and_grad_single(
        p,
        x_one: Float[Array, "1"],
        eps_one: Float[Array, "n_dim"],
    ) -> Tuple[Float[Array, "1"], Float[Array, "1"]]:
        def f(x_in: Float[Array, "1"]) -> Tuple[Float[Array, "1"], Float[Array, "1"]]:
            out = model.apply({"params": p}, x_in, eps_one)
            return out, out

        jac, val = jax.jacrev(f, argnums=0, has_aux=True)(x_one)
        return val.reshape(-1), jac.reshape(-1)

    sobolev_eval = jax.jit(
        jax.vmap(
            jax.vmap(value_and_grad_single, in_axes=(None, 0, 0)),
            in_axes=(None, 0, 0),
        )
    )

    @jaxtyped(typechecker=beartype)
    def hessian_single(
        p,
        x_one: Float[Array, "1"],
        eps_one: Float[Array, "n_dim"],
    ) -> Float[Array, "1 1 1"]:
        return jax.jacrev(jax.jacrev(lambda x_in: model.apply({"params": p}, x_in, eps_one)))(
            x_one
        )

    input_hessian = jax.jit(
        jax.vmap(
            jax.vmap(hessian_single, in_axes=(None, 0, 0)),
            in_axes=(None, 0, 0),
        )
    )

    @partial(jax.jit, donate_argnums=(0,))
    @jaxtyped(typechecker=beartype)
    def update_step(
        train_state: TrainState,
        x_in: Float[Array, "b 1"],
        y_tgt: Float[Array, "b n_tgt 1"],
        dy_tgt: Float[Array, "b n_tgt 1"],
        noise: Float[Array, "b n_pred n_dim"],
    ) -> Tuple[TrainState, Float[Array, ""]]:
        def loss_fn(p) -> Float[Array, ""]:
            # Repeat inputs to (b, n_pred, 1) to evaluate predicted values and gradients (b, n_pred, 1).
            x_rep = einops.repeat(x_in, "b d -> b n d", n=noise.shape[1])
            y_pred, dy_pred = sobolev_eval(p, x_rep, noise)

            if args.use_sobolev:
                # Joint value-gradient vectors of shape (b, n, 2).
                pred_vec = jnp.concatenate([y_pred, dy_pred], axis=-1)
                tgt_vec = jnp.concatenate([y_tgt, dy_tgt], axis=-1)
            else:
                pred_vec = y_pred
                tgt_vec = y_tgt

            if deterministic:
                return optax.l2_loss(
                    jnp.mean(pred_vec, axis=1), jnp.mean(tgt_vec, axis=1)
                ).mean()
            return jax.vmap(train_mmd_fn)(pred_vec, tgt_vec).mean()

        loss, grads = jax.value_and_grad(loss_fn)(train_state.params)
        return train_state.apply_gradients(grads=grads), loss

    if args.limited_data:
        key, fixed_key = jax.random.split(key)
        x_fixed, y_fixed, dy_fixed = train_sampler(
            jax.random.split(fixed_key, args.n_fixed_points)
        )

    last_metrics: dict[str, float] = {}
    t_start = time.time()

    for step in range(args.num_steps + 1):
        key, data_key, noise_key, x_noise_key = jax.random.split(key, 4)

        if args.limited_data:
            x_batch, y_batch, dy_batch = x_fixed, y_fixed, dy_fixed
        else:
            x_batch, y_batch, dy_batch = train_sampler(jax.random.split(data_key, batch_size))

        gen_noise = jax.random.normal(noise_key, (x_batch.shape[0], args.n_samples_pred, noise_dim))
        if args.input_noise_std > 0.0:
            x_train = x_batch + jax.random.normal(x_noise_key, x_batch.shape) * args.input_noise_std
        else:
            x_train = x_batch

        if step > 0:
            state, loss = update_step(state, x_train, y_batch, dy_batch, gen_noise)
        else:
            loss = jnp.array(0.0)

        if step % args.eval_interval == 0:
            key, eval_data_key, eval_noise_key, train_noise_key = jax.random.split(key, 4)

            # Evaluate on current training inputs.
            x_tr_rep = einops.repeat(x_batch, "b d -> b n d", n=args.n_eval_samples)
            tr_noise = jax.random.normal(
                train_noise_key, (x_batch.shape[0], args.n_eval_samples, noise_dim)
            )
            y_pred_tr, dy_pred_tr = sobolev_eval(state.params, x_tr_rep, tr_noise)
            full_pred_tr = jnp.concatenate([y_pred_tr, dy_pred_tr], axis=-1)
            full_tgt_tr = jnp.concatenate([y_batch, dy_batch], axis=-1)

            l2_out_tr = optax.l2_loss(jnp.mean(y_pred_tr, axis=1), jnp.mean(y_batch, axis=1)).mean()
            l2_grad_tr = optax.l2_loss(
                jnp.mean(dy_pred_tr, axis=1), jnp.mean(dy_batch, axis=1)
            ).mean()
            mmd_tr = jax.vmap(eval_mmd_fn)(full_pred_tr, full_tgt_tr).mean()
            mmd_tr_out = jax.vmap(eval_mmd_fn)(y_pred_tr, y_batch).mean()
            mmd_tr_grad = jax.vmap(eval_mmd_fn)(dy_pred_tr, dy_batch).mean()

            # Evaluate on fresh test points across [0, 5].
            x_eval, y_eval, dy_eval = eval_sampler(
                jax.random.split(eval_data_key, args.n_eval_points)
            )
            x_ev_rep = einops.repeat(x_eval, "b d -> b n d", n=args.n_eval_samples)
            ev_noise = jax.random.normal(
                eval_noise_key, (x_eval.shape[0], args.n_eval_samples, noise_dim)
            )
            y_pred_ev, dy_pred_ev = sobolev_eval(state.params, x_ev_rep, ev_noise)
            full_pred_ev = jnp.concatenate([y_pred_ev, dy_pred_ev], axis=-1)
            full_tgt_ev = jnp.concatenate([y_eval, dy_eval], axis=-1)

            l2_out_ev = optax.l2_loss(jnp.mean(y_pred_ev, axis=1), jnp.mean(y_eval, axis=1)).mean()
            l2_grad_ev = optax.l2_loss(
                jnp.mean(dy_pred_ev, axis=1), jnp.mean(dy_eval, axis=1)
            ).mean()
            cos_grad_ev = optax.cosine_similarity(
                jnp.mean(dy_pred_ev, axis=1), jnp.mean(dy_eval, axis=1), epsilon=1e-8
            ).mean()
            mmd_ev = jax.vmap(eval_mmd_fn)(full_pred_ev, full_tgt_ev).mean()
            mmd_ev_out = jax.vmap(eval_mmd_fn)(y_pred_ev, y_eval).mean()
            mmd_ev_grad = jax.vmap(eval_mmd_fn)(dy_pred_ev, dy_eval).mean()

            hess = jnp.abs(input_hessian(state.params, x_ev_rep, ev_noise))

            last_metrics = {
                "train_loss": float(loss),
                "l2_mean_outputs_train": float(l2_out_tr),
                "l2_mean_gradients_train": float(l2_grad_tr),
                "mmd_scores_eval_train": float(mmd_tr),
                "mmd_scores_eval_train_output": float(mmd_tr_out),
                "mmd_scores_eval_train_gradient": float(mmd_tr_grad),
                "l2_mean_outputs": float(l2_out_ev),
                "l2_mean_gradients": float(l2_grad_ev),
                "l2_cosine_mean_gradients": float(cos_grad_ev),
                "mmd_scores_eval": float(mmd_ev),
                "mmd_scores_eval_output": float(mmd_ev_out),
                "mmd_scores_eval_gradient": float(mmd_ev_grad),
                "hessian_norm": float(jnp.mean(hess)),
                "hessian_norm_05": float(jnp.percentile(hess, 50)),
                "hessian_norm_005": float(jnp.percentile(hess, 5)),
                "hessian_norm_095": float(jnp.percentile(hess, 95)),
            }
            logger.log(last_metrics, step=step, commit=True)
            elapsed = time.time() - t_start
            print(
                f"step={step:5d} | loss={last_metrics['train_loss']:.5f} | "
                f"mmd_eval={last_metrics['mmd_scores_eval']:.4f} | "
                f"l2_grad={last_metrics['l2_mean_gradients']:.5f} | "
                f"hess={last_metrics['hessian_norm']:.3f} | "
                f"elapsed={elapsed:.1f}s"
            )

    logger.finish()
    return last_metrics


def main() -> None:
    """CLI entry point for the Appendix J toy supervised benchmark."""
    args = tyro.cli(ToySupervisedArgs)
    run_experiment(args)


if __name__ == "__main__":
    main()
