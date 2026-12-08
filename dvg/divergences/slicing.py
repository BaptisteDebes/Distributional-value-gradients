"""Max-sliced MMD via projected gradient ascent on the unit sphere."""

from typing import Callable

from beartype import beartype
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, jaxtyped
import optax


@jaxtyped(typechecker=beartype)
def max_sliced_mmd(
    x: Float[Array, "n d"],
    y: Float[Array, "m d"],
    key: PRNGKeyArray,
    mmd_fn: Callable[[Float[Array, "n"], Float[Array, "m"]], Float[Array, ""]],
    steps: int = 100,
    lr: float = 1e-4,
) -> Float[Array, ""]:
    """Compute max-sliced MMD between two sample sets.

    Finds a unit vector with Adam that maximizes 1D projected MMD, stops
    gradients through that vector, and returns the projected MMD.

    Args:
        x: Predicted samples of shape (n, d).
        y: Target samples of shape (m, d).
        key: JAX PRNG key for the initial unit vector.
        mmd_fn: 1D MMD function accepting projected arrays (n,) and (m,).
        steps: Number of Adam ascent steps.
        lr: Adam learning rate.

    Returns:
        Scalar max-sliced MMD.
    """
    dim = x.shape[1]
    # Unit projection vector theta of shape (d,).
    theta0 = jax.random.normal(key, (dim,))
    theta0 = theta0 / (jnp.linalg.norm(theta0) + 1e-12)

    optimizer = optax.adam(lr)
    opt_state = optimizer.init(theta0)

    def neg_projected_mmd(theta: Float[Array, "d"]) -> Float[Array, ""]:
        # Project samples to 1D slices of shapes (n,) and (m,).
        return -mmd_fn(x @ theta, y @ theta)

    def step(carry, _):
        theta, state = carry
        theta = theta / (jnp.linalg.norm(theta) + 1e-12)
        loss, grad = jax.value_and_grad(neg_projected_mmd)(theta)
        updates, state = optimizer.update(grad, state, theta)
        theta = optax.apply_updates(theta, updates)
        theta = theta / (jnp.linalg.norm(theta) + 1e-12)
        return (theta, state), -loss

    (theta_star, _), _ = jax.lax.scan(step, (theta0, opt_state), None, length=steps)
    # Stop gradients through the inner maximization direction (envelope theorem).
    theta_star = jax.lax.stop_gradient(theta_star)
    return mmd_fn(x @ theta_star, y @ theta_star)


@jaxtyped(typechecker=beartype)
def max_sliced_mmd_batched(
    x_batch: Float[Array, "b n d"],
    y_batch: Float[Array, "b m d"],
    key: PRNGKeyArray,
    mmd_fn: Callable[[Float[Array, "n"], Float[Array, "m"]], Float[Array, ""]],
    steps: int = 100,
    lr: float = 1e-4,
) -> Float[Array, "b"]:
    """Batched version of max_sliced_mmd.

    Args:
        x_batch: Predicted samples of shape (b, n, d).
        y_batch: Target samples of shape (b, m, d).
        key: JAX PRNG key split across the batch.
        mmd_fn: 1D MMD function accepting projected arrays (n,) and (m,).
        steps: Number of Adam ascent steps per batch item.
        lr: Adam learning rate.

    Returns:
        Max-sliced MMD for each batch item, shape (b,).
    """
    keys = jax.random.split(key, x_batch.shape[0])
    return jax.vmap(
        lambda xb, yb, k: max_sliced_mmd(xb, yb, k, mmd_fn=mmd_fn, steps=steps, lr=lr)
    )(x_batch, y_batch, keys)
