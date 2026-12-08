"""MMD estimators and kernels."""

from functools import partial
from typing import Callable, Dict, Optional

from beartype import beartype
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, jaxtyped

Scalar = int | float | Float[Array, ""]


@jax.jit
@jaxtyped(typechecker=beartype)
def gaussian_kernel(
    x: Float[Array, "..."],
    y: Float[Array, "..."],
    sigma: Scalar = 1.0,
) -> Float[Array, ""]:
    """Gaussian RBF kernel exp(-||x - y||^2 / (2 sigma^2))."""
    return jnp.exp(-jnp.sum((x - y) ** 2) / (2.0 * sigma**2))


@jax.jit
@jaxtyped(typechecker=beartype)
def multiquadric_kernel(
    x: Float[Array, "..."],
    y: Float[Array, "..."],
    c: Scalar = 1.0,
) -> Float[Array, ""]:
    """Negative multiquadric kernel -sqrt(1 + c^2 ||x - y||^2)."""
    return -jnp.sqrt(jnp.sum((x - y) ** 2) * c**2 + 1.0)


@jax.jit
@jaxtyped(typechecker=beartype)
def rational_quadratic_kernel(
    x: Float[Array, "..."],
    y: Float[Array, "..."],
    alpha: Scalar = 1.0,
) -> Float[Array, ""]:
    """Rational quadratic kernel (1 + ||x - y||^2 / (2 alpha))^{-alpha}."""
    return jnp.power(1.0 + (jnp.sum((x - y) ** 2) / (2.0 * alpha)), -alpha)


def compute_mmd_fn(
    kernel_fn: Callable[[Float[Array, "..."], Float[Array, "..."]], Float[Array, ""]],
    biased: bool = False,
) -> Callable[..., Float[Array, ""]]:
    """Return a JIT-compiled squared MMD function for a given kernel.

    Args:
        kernel_fn: Pairwise kernel k(x, y) -> scalar.
        biased: If True, use the biased V-statistic (includes diagonal terms).
            Otherwise use the unbiased U-statistic.

    Returns:
        Function mapping two sample batches (m, ...) and (n, ...) to scalar MMD^2.
    """

    @partial(jax.jit, static_argnames=("biased",))
    @jaxtyped(typechecker=beartype)
    def compute_mmd(
        x: Float[Array, "m *d"],
        y: Float[Array, "n *d"],
        mask_x: Optional[Float[Array, "m"]] = None,
        mask_y: Optional[Float[Array, "n"]] = None,
        biased: bool = biased,
    ) -> Float[Array, ""]:
        if mask_x is None:
            mask_x = jnp.ones(x.shape[0], dtype=x.dtype)
        if mask_y is None:
            mask_y = jnp.ones(y.shape[0], dtype=y.dtype)

        # Column masks (m, 1) and (n, 1) for pairwise Gram masking.
        mask_x_col = mask_x.reshape(-1, 1)
        mask_y_col = mask_y.reshape(-1, 1)

        # Pairwise Gram matrices of shapes (m, m), (n, n), and (m, n).
        x_kernel = jax.vmap(lambda xi: jax.vmap(lambda xj: kernel_fn(xi, xj))(x))(x)
        y_kernel = jax.vmap(lambda yi: jax.vmap(lambda yj: kernel_fn(yi, yj))(y))(y)
        xy_kernel = jax.vmap(lambda xi: jax.vmap(lambda yj: kernel_fn(xi, yj))(y))(x)

        x_kernel = x_kernel * (mask_x_col @ mask_x_col.T)
        y_kernel = y_kernel * (mask_y_col @ mask_y_col.T)
        xy_kernel = xy_kernel * (mask_x_col @ mask_y_col.T)

        m = jnp.sum(mask_x_col)
        n = jnp.sum(mask_y_col)

        if biased:
            return (
                jnp.sum(x_kernel) / (m * m)
                + jnp.sum(y_kernel) / (n * n)
                - 2.0 * jnp.sum(xy_kernel) / (m * n)
            )

        x_sum = jnp.sum(x_kernel) - jnp.sum(jnp.diag(x_kernel) * mask_x_col.squeeze())
        y_sum = jnp.sum(y_kernel) - jnp.sum(jnp.diag(y_kernel) * mask_y_col.squeeze())
        return (
            x_sum / (m * (m - 1.0))
            + y_sum / (n * (n - 1.0))
            - 2.0 * jnp.sum(xy_kernel) / (m * n)
        )

    return compute_mmd


def compute_multi_mmd_fn(
    kernel_fn: Callable[..., Float[Array, ""]],
    parameters: Dict[str, Float[Array, "k"]],
    biased: bool = False,
) -> Callable[..., Float[Array, ""]]:
    """Return an MMD function summed over multiple kernel parameter values.

    Args:
        kernel_fn: Parameterized pairwise kernel function.
        parameters: Dict mapping kernel kwargs to 1D arrays of values.
        biased: Whether to use the biased V-statistic estimator.

    Returns:
        Function mapping two sample batches to their summed MMD^2 across kernels.
    """

    @jaxtyped(typechecker=beartype)
    def compute_multi_mmd(
        x: Float[Array, "m *d"],
        y: Float[Array, "n *d"],
        mask_x: Optional[Float[Array, "m"]] = None,
        mask_y: Optional[Float[Array, "n"]] = None,
    ) -> Float[Array, ""]:
        def mmd_for_params(**params: Float[Array, ""]) -> Float[Array, ""]:
            k_fn = lambda a, b: kernel_fn(a, b, **params)
            return compute_mmd_fn(k_fn, biased=biased)(x, y, mask_x, mask_y)

        # Per-kernel MMD values of shape (k,) summed into a scalar mixture score.
        mmds = jax.vmap(mmd_for_params)(**parameters)
        return jnp.sum(mmds)

    return compute_multi_mmd
