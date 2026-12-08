"""Done functions for imagined world-model transitions."""

from typing import Callable, Optional

from beartype import beartype
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, jaxtyped


def make_termination_fn(
    env_id: str,
    custom_is_done: Optional[
        Callable[[Float[Array, "s_dim"], Float[Array, ""]], Bool[Array, ""]]
    ] = None,
) -> Callable[[Float[Array, "s_dim"], Float[Array, ""]], Float[Array, ""]]:
    """Return a JAX done function is_done(next_state, reward) -> float32.

    Matches the MuJoCo healthy-state bounds (v2, v4, v5), uses the simplified
    cos(theta1) + cos(theta2) <= 1.0 rule used for the paper's runs on
    InvertedDoublePendulum, and uses the Custom2D-v0 done rule for the toy env.
    """
    if env_id == "Custom2D-v0":
        if custom_is_done is None:
            raise ValueError("custom_is_done must be provided for Custom2D-v0.")

        @jaxtyped(typechecker=beartype)
        def custom_done(state: Float[Array, "s_dim"], reward: Float[Array, ""]) -> Float[Array, ""]:
            return jax.lax.stop_gradient(custom_is_done(state, reward).astype(jnp.float32))

        return custom_done

    base = env_id.rsplit("-", 1)[0]

    if base == "Walker2d":
        @jaxtyped(typechecker=beartype)
        def walker_done(state: Float[Array, "s_dim"], reward: Float[Array, ""]) -> Float[Array, ""]:
            healthy = (state[0] > 0.8) & (state[0] < 2.0) & (state[1] > -1.0) & (state[1] < 1.0)
            return jax.lax.stop_gradient((~healthy).astype(jnp.float32))

        return walker_done

    if base == "Hopper":
        @jaxtyped(typechecker=beartype)
        def hopper_done(state: Float[Array, "s_dim"], reward: Float[Array, ""]) -> Float[Array, ""]:
            z_pos = state[0]
            angle = state[1]
            rest = state[2:]
            unhealthy = (
                (z_pos < 0.7)
                | (angle < -0.2)
                | (angle > 0.2)
                | jnp.any((rest < -100.0) | (rest > 100.0))
            )
            return jax.lax.stop_gradient(unhealthy.astype(jnp.float32))

        return hopper_done

    if base == "Ant":
        @jaxtyped(typechecker=beartype)
        def ant_done(state: Float[Array, "s_dim"], reward: Float[Array, ""]) -> Float[Array, ""]:
            healthy = jnp.isfinite(state).all() & (state[0] >= 0.2) & (state[0] <= 1.0)
            return jax.lax.stop_gradient((~healthy).astype(jnp.float32))

        return ant_done

    if base == "Humanoid":
        @jaxtyped(typechecker=beartype)
        def humanoid_done(
            state: Float[Array, "s_dim"], reward: Float[Array, ""]
        ) -> Float[Array, ""]:
            healthy = (state[0] > 1.0) & (state[0] < 2.0)
            return jax.lax.stop_gradient((~healthy).astype(jnp.float32))

        return humanoid_done

    if base == "InvertedPendulum":
        @jaxtyped(typechecker=beartype)
        def inv_pend_done(
            state: Float[Array, "s_dim"], reward: Float[Array, ""]
        ) -> Float[Array, ""]:
            healthy = jnp.isfinite(state).all() & (jnp.abs(state[1]) <= 0.2)
            return jax.lax.stop_gradient((~healthy).astype(jnp.float32))

        return inv_pend_done

    if base == "InvertedDoublePendulum":
        @jaxtyped(typechecker=beartype)
        def inv_double_pend_done(
            state: Float[Array, "s_dim"], reward: Float[Array, ""]
        ) -> Float[Array, ""]:
            # Simplified tip-height proxy used for the paper's runs (exact MuJoCo tip is 0.6 * (cos(theta1) + cos(theta1 + theta2))).
            # Observation layout places [cos(theta1), cos(theta2)] at indices 3 and 4.
            y_tip = state[3] + state[4]
            return jax.lax.stop_gradient((y_tip <= 1.0).astype(jnp.float32))

        return inv_double_pend_done

    if base in ("HalfCheetah", "Pusher", "Reacher"):
        @jaxtyped(typechecker=beartype)
        def never_done(state: Float[Array, "s_dim"], reward: Float[Array, ""]) -> Float[Array, ""]:
            return jnp.array(0.0, dtype=jnp.float32)

        return never_done

    raise ValueError(f"Unsupported environment for analytical termination: {env_id}")
