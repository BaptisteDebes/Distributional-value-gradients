"""Online Welford normalizer for observations, actions, deltas, and rewards."""

from typing import Tuple, Union

from beartype import beartype
from flax import struct
import jax.numpy as jnp
from jaxtyping import Array, Float, jaxtyped
import numpy as np

FloatArray = Union[Float[Array, "..."], Float[np.ndarray, "..."]]


@struct.dataclass
class TransitionNormalizer:
    """Running mean and std normalizer updated with Welford's algorithm."""

    mean: FloatArray
    sk: FloatArray
    stdev: FloatArray
    count: int

    @staticmethod
    def initialize() -> "TransitionNormalizer":
        """Create an empty normalizer with zero mean and unit std."""
        return TransitionNormalizer(
            mean=jnp.array(0.0),
            sk=jnp.array(0.0),
            stdev=jnp.array(1.0),
            count=0,
        )

    @jaxtyped(typechecker=beartype)
    def update(self, variable: FloatArray) -> "TransitionNormalizer":
        """Update running mean and std with one new sample."""
        count_new = self.count + 1
        if self.count == 0:
            return self.replace(mean=variable, count=count_new)

        mean_new = self.mean + (variable - self.mean) / count_new
        sk_new = self.sk + (variable - self.mean) * (variable - mean_new)
        stdev_new = jnp.maximum(jnp.sqrt(sk_new / count_new), 1e-8)
        return self.replace(mean=mean_new, sk=sk_new, stdev=stdev_new, count=count_new)

    def _broadcast_stats(
        self, array: FloatArray
    ) -> Tuple[FloatArray, FloatArray]:
        if array.ndim == 1:
            return self.mean.reshape(-1), self.stdev.reshape(-1)
        if array.ndim == 2:
            return self.mean.reshape(1, -1), self.stdev.reshape(1, -1)
        raise ValueError(f"Expected 1D or 2D array, got shape {array.shape}.")

    @jaxtyped(typechecker=beartype)
    def normalize(self, variable: FloatArray) -> Float[Array, "..."]:
        """Normalize an array with the current running mean and std."""
        mean, stdev = self._broadcast_stats(variable)
        return (variable - mean) / stdev

    @jaxtyped(typechecker=beartype)
    def denormalize(self, normalized_variable: FloatArray) -> Float[Array, "..."]:
        """Unnormalize an array back to its original scale."""
        mean, stdev = self._broadcast_stats(normalized_variable)
        return normalized_variable * stdev + mean
