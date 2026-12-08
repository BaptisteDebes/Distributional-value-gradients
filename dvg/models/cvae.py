"""Conditional VAE one-step dynamics and reward world model."""

from typing import Callable, Optional, Tuple

from beartype import beartype
import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, jaxtyped

ACTIVATIONS: dict[str, Callable[[Array], Array]] = {
    "relu": nn.relu,
    "gelu": nn.gelu,
    "silu": nn.silu,
    "swish": nn.swish,
    "sigmoid": nn.sigmoid,
    "tanh": jnp.tanh,
}


def get_activation(name: str) -> Callable[[Array], Array]:
    """Return a Flax/JAX activation callable by name."""
    key = name.lower()
    if key not in ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {name}")
    return ACTIVATIONS[key]


class Prior(nn.Module):
    """Conditional diagonal Gaussian prior p(z | s, a)."""

    num_layers: int
    layer_width: int
    latent_dim: int
    activation: str = "silu"
    min_log_var: float = -12.0
    max_log_var: float = 3.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self, x: Float[Array, "*b x_dim"]
    ) -> Tuple[Float[Array, "*b z_dim"], Float[Array, "*b z_dim"]]:
        act = get_activation(self.activation)
        hidden_init = nn.initializers.xavier_uniform()
        head_init = nn.initializers.xavier_normal()

        # Skip-concat MLP with hidden state h of shape (*b, layer_width).
        h = act(nn.Dense(self.layer_width, dtype=self.dtype, kernel_init=hidden_init)(x))
        for _ in range(self.num_layers - 1):
            h = act(
                nn.Dense(self.layer_width, dtype=self.dtype, kernel_init=hidden_init)(
                    jnp.concatenate([h, x], axis=-1)
                )
            )

        out = nn.Dense(self.latent_dim * 2, dtype=self.dtype, kernel_init=head_init)(h)
        mean, raw_log_var = jnp.split(out, 2, axis=-1)
        log_var = self.min_log_var + (self.max_log_var - self.min_log_var) * nn.sigmoid(
            raw_log_var
        )
        std = jnp.exp(0.5 * log_var)
        return mean, std


class Encoder(nn.Module):
    """Conditional diagonal Gaussian posterior q(z | r, delta_s, s, a)."""

    num_layers: int
    layer_width: int
    latent_dim: int
    activation: str = "silu"
    min_log_var: float = -12.0
    max_log_var: float = 3.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        y: Float[Array, "*b y_dim"],
        x: Float[Array, "*b x_dim"],
    ) -> Tuple[Float[Array, "*b z_dim"], Float[Array, "*b z_dim"]]:
        act = get_activation(self.activation)
        hidden_init = nn.initializers.xavier_uniform()
        head_init = nn.initializers.xavier_normal()

        # Concatenated input of shape (*b, y_dim + x_dim).
        inputs = jnp.concatenate([y, x], axis=-1)
        h = act(nn.Dense(self.layer_width, dtype=self.dtype, kernel_init=hidden_init)(inputs))
        for _ in range(self.num_layers - 1):
            h = act(
                nn.Dense(self.layer_width, dtype=self.dtype, kernel_init=hidden_init)(
                    jnp.concatenate([h, inputs], axis=-1)
                )
            )

        out = nn.Dense(self.latent_dim * 2, dtype=self.dtype, kernel_init=head_init)(h)
        mean, raw_log_var = jnp.split(out, 2, axis=-1)
        log_var = self.min_log_var + (self.max_log_var - self.min_log_var) * nn.sigmoid(
            raw_log_var
        )
        std = jnp.exp(0.5 * log_var)
        return mean, std


class Decoder(nn.Module):
    """Conditional decoder p(r, delta_s | z, s, a)."""

    num_layers: int
    layer_width: int
    output_dim: int
    activation: str = "silu"
    min_log_var: float = -12.0
    max_log_var: float = 3.0
    gaussian_decoder: bool = False
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        z: Float[Array, "*b z_dim"],
        x: Float[Array, "*b x_dim"],
    ) -> Tuple[Float[Array, "*b out_dim"], Float[Array, "*b out_dim"]]:
        act = get_activation(self.activation)
        hidden_init = nn.initializers.xavier_uniform()
        head_init = nn.initializers.xavier_normal()

        # Concatenated input of shape (*b, z_dim + x_dim).
        inputs = jnp.concatenate([z, x], axis=-1)
        h = act(nn.Dense(self.layer_width, dtype=self.dtype, kernel_init=hidden_init)(inputs))
        for _ in range(self.num_layers - 1):
            h = act(
                nn.Dense(self.layer_width, dtype=self.dtype, kernel_init=hidden_init)(
                    jnp.concatenate([h, inputs], axis=-1)
                )
            )

        if self.gaussian_decoder:
            out = nn.Dense(self.output_dim * 2, dtype=self.dtype, kernel_init=head_init)(h)
            mean, raw_log_var = jnp.split(out, 2, axis=-1)
            log_var = self.min_log_var + (
                self.max_log_var - self.min_log_var
            ) * nn.sigmoid(raw_log_var)
            std = jnp.exp(0.5 * log_var)
            return mean, std

        mean = nn.Dense(self.output_dim, dtype=self.dtype, kernel_init=head_init)(h)
        return mean, jnp.zeros_like(mean)


class VAEWorldModel(nn.Module):
    """Conditional VAE predicting normalized state deltas and rewards.

    Packs outputs as [reward, delta_state] with a learned conditional Gaussian
    prior.
    """

    num_layers: int
    layer_width: int
    output_dim: int
    latent_dim: int
    activation: str = "silu"
    dtype: jnp.dtype = jnp.float32
    gaussian_decoder: bool = False

    def setup(self) -> None:
        if self.latent_dim > 0:
            self.encoder = Encoder(
                num_layers=self.num_layers,
                layer_width=self.layer_width,
                latent_dim=self.latent_dim,
                activation=self.activation,
                dtype=self.dtype,
            )
            self.prior = Prior(
                num_layers=self.num_layers,
                layer_width=self.layer_width,
                latent_dim=self.latent_dim,
                activation=self.activation,
                dtype=self.dtype,
            )
        self.decoder = Decoder(
            num_layers=self.num_layers,
            layer_width=self.layer_width,
            output_dim=self.output_dim,
            activation=self.activation,
            dtype=self.dtype,
            gaussian_decoder=self.gaussian_decoder,
        )

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        y: Float[Array, "b out_dim"],
        s: Float[Array, "b s_dim"],
        a: Float[Array, "b a_dim"],
        rng: Array,
    ) -> Tuple[Float[Array, "b ..."], ...]:
        """Initialize and run a full prior-encode-decode forward pass."""
        x = jnp.concatenate([s, a], axis=-1)
        if self.latent_dim > 0:
            _ = self.prior(x)
            mean, std = self.encode(y, s, a)
            z = jax.vmap(self.reparameterize)(mean, std, rng)
            mean_s, mean_r, std_s, std_r = self.decode(s, a, z=z)
            return mean_s, mean_r, std_s, std_r, mean, std

        mean_s, mean_r, std_s, std_r = self.decode(s, a, z=jnp.zeros((s.shape[0], 0)))
        return mean_s, mean_r, std_s, std_r

    @staticmethod
    @jaxtyped(typechecker=beartype)
    def pack_out(
        state: Float[Array, "*b s_dim"],
        reward: Float[Array, "*b 1"],
    ) -> Float[Array, "*b out_dim"]:
        """Pack reward and state delta into [reward, delta_state]."""
        return jnp.concatenate([reward, state], axis=-1)

    @staticmethod
    @jaxtyped(typechecker=beartype)
    def unpack_out(
        packed: Float[Array, "*b out_dim"],
    ) -> Tuple[Float[Array, "*b s_dim"], Float[Array, "*b 1"]]:
        """Unpack [reward, delta_state] into (delta_state, reward)."""
        reward, state = jnp.split(packed, [1], axis=-1)
        return state, reward

    @jaxtyped(typechecker=beartype)
    def prior_compute(
        self,
        s: Float[Array, "*b s_dim"],
        a: Float[Array, "*b a_dim"],
    ) -> Tuple[Float[Array, "*b z_dim"], Float[Array, "*b z_dim"]]:
        """Compute prior mean and std given (s, a)."""
        x = jnp.concatenate([s, a], axis=-1)
        return self.prior(x)

    @jaxtyped(typechecker=beartype)
    def encode(
        self,
        y: Float[Array, "*b out_dim"],
        s: Float[Array, "*b s_dim"],
        a: Float[Array, "*b a_dim"],
    ) -> Tuple[Float[Array, "*b z_dim"], Float[Array, "*b z_dim"]]:
        """Encode packed target y given (s, a) into posterior mean and std."""
        x = jnp.concatenate([s, a], axis=-1)
        return self.encoder(y, x)

    @jaxtyped(typechecker=beartype)
    def decode(
        self,
        s: Float[Array, "*b s_dim"],
        a: Float[Array, "*b a_dim"],
        z: Optional[Float[Array, "*b z_dim"]] = None,
        rng: Optional[PRNGKeyArray] = None,
    ) -> Tuple[
        Float[Array, "*b s_dim"],
        Float[Array, "*b 1"],
        Float[Array, "*b s_dim"],
        Float[Array, "*b 1"],
    ]:
        """Decode z (or a normal sample if z is None) into delta_state and reward."""
        x = jnp.concatenate([s, a], axis=-1)
        if z is None:
            if rng is None:
                raise ValueError("Provide either latent z or rng.")
            shape = (self.latent_dim,) if x.ndim == 1 else (x.shape[0], self.latent_dim)
            z = jax.random.normal(rng, shape=shape)
        mean_y, std_y = self.decoder(z, x)
        mean_s, mean_r = self.unpack_out(mean_y)
        std_s, std_r = self.unpack_out(std_y)
        return mean_s, mean_r, std_s, std_r

    @staticmethod
    @jaxtyped(typechecker=beartype)
    def reparameterize(
        mean: Float[Array, "*b d"],
        std: Float[Array, "*b d"],
        rng: PRNGKeyArray,
    ) -> Float[Array, "*b d"]:
        """Sample mean + std * eps with eps ~ N(0, I)."""
        return mean + std * jax.random.normal(rng, shape=std.shape)
