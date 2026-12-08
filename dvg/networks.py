"""Actor and critic neural networks, train states, and optimizer helpers."""

from typing import Any, Callable, NamedTuple, Optional, Union

from beartype import beartype
import flax.core
import flax.linen as nn
from flax.training.train_state import TrainState as FlaxTrainState
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, jaxtyped
import optax


class QNetwork(nn.Module):
    """Distributional or deterministic Q-network with embedded input noise.

    With zero-dimensional noise, this reduces to a deterministic critic with
    the same backbone.
    """

    dtype: jnp.dtype = jnp.float32

    def setup(self) -> None:
        hidden_init = nn.initializers.xavier_uniform()
        head_init = nn.initializers.xavier_normal()

        self.concat_layer = nn.Dense(400, kernel_init=hidden_init)
        self.layer1 = nn.Dense(400, dtype=self.dtype, kernel_init=hidden_init)
        self.final_layer = nn.Dense(1, dtype=self.dtype, kernel_init=head_init)

        self.noise_embedding = nn.Sequential(
            [
                nn.Dense(128, dtype=self.dtype, kernel_init=hidden_init),
                nn.swish,
                nn.Dense(128, dtype=self.dtype, kernel_init=hidden_init),
                nn.swish,
                nn.Dense(256, dtype=self.dtype, kernel_init=hidden_init),
                nn.swish,
            ]
        )

        self.norm1 = nn.RMSNorm(use_scale=False)
        self.norm2 = nn.RMSNorm(use_scale=False)

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        s: Float[Array, "*b s_dim"],
        a: Float[Array, "*b a_dim"],
        noise: Float[Array, "*b n_dim"],
    ) -> Float[Array, "*b 1"]:
        if noise.shape[-1] > 0:
            # Embedded input noise of shape (*b, 256).
            n_embedded = self.noise_embedding(noise)
        else:
            n_embedded = jnp.zeros(s.shape[:-1] + (0,), dtype=self.dtype)

        # Concatenate state, action, and noise embedding before each trunk block.
        x = jnp.concatenate([s, a, n_embedded], axis=-1)
        x = self.norm1(nn.swish(self.concat_layer(x)))
        x = self.norm2(nn.swish(self.layer1(jnp.concatenate([x, n_embedded], axis=-1))))
        return self.final_layer(x)


class Actor(nn.Module):
    """Deterministic MLP policy mapping observations to actions."""

    action_dim: int
    action_scale: Float[Array, "a_dim"]
    action_bias: Float[Array, "a_dim"]
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*b s_dim"]) -> Float[Array, "*b a_dim"]:
        hidden_init = nn.initializers.xavier_uniform()
        head_init = nn.initializers.xavier_normal()

        x = nn.swish(nn.Dense(400, dtype=self.dtype, kernel_init=hidden_init)(x))
        x = nn.swish(nn.Dense(400, dtype=self.dtype, kernel_init=hidden_init)(x))
        x = nn.tanh(nn.Dense(self.action_dim, dtype=self.dtype, kernel_init=head_init)(x))
        return x * self.action_scale + self.action_bias


class TargetTrainState(FlaxTrainState):
    """Flax TrainState with Polyak-averaged target_params."""

    target_params: Optional[flax.core.FrozenDict] = None


class AgentTrainState(NamedTuple):
    """Holds actor, twin critics, world model, and step counter."""

    actor_state: TargetTrainState
    critic_state1: TargetTrainState
    critic_state2: TargetTrainState
    wm_state: Optional[TargetTrainState]
    total_it: int


def distinct_copy(tree: Any) -> Any:
    """Deep-copy array leaves so buffer donation does not alias target params."""
    return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), tree)


def radamw(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    eps_root: float = 0.0,
    threshold: float = 5.0,
    weight_decay: float = 1e-4,
    mask: Optional[Union[Any, Callable[[optax.Params], Any]]] = None,
    *,
    nesterov: bool = False,
) -> optax.GradientTransformation:
    """Rectified Adam with decoupled weight decay."""
    return optax.chain(
        optax.scale_by_radam(
            b1=b1,
            b2=b2,
            eps=eps,
            eps_root=eps_root,
            threshold=threshold,
            nesterov=nesterov,
        ),
        optax.add_decayed_weights(weight_decay, mask),
        optax.scale_by_learning_rate(learning_rate),
    )
