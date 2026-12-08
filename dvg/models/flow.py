"""Conditional RealNVP normalizing-flow world model with LU mixing."""

from typing import Dict, Optional, Tuple

from beartype import beartype
import distrax
import flax.linen as nn
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray, jaxtyped

from dvg.models.cvae import get_activation


class IdentityTransform(nn.Module):
    """Identity transform with zero log-det."""

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self, x: Float[Array, "b d"], inverse: bool = False
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        return x, jnp.zeros(x.shape[0], dtype=x.dtype)


class ActNorm(nn.Module):
    """Learnable per-dim shift and scale (ActNorm)."""

    init_scale: float = 0.0

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self, x: Float[Array, "b d"], inverse: bool = False
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        dim = x.shape[-1]
        bias = self.param("bias", nn.initializers.zeros, (dim,))
        logs = self.param("logs", nn.initializers.constant(self.init_scale), (dim,))
        if not inverse:
            y = (x + bias) * jnp.exp(logs)
            logdet = jnp.sum(logs) * jnp.ones(x.shape[0], dtype=x.dtype)
        else:
            y = x * jnp.exp(-logs) - bias
            logdet = -jnp.sum(logs) * jnp.ones(x.shape[0], dtype=x.dtype)
        return y, logdet


class InvertibleLinearPLU(nn.Module):
    """Invertible LU linear layer."""

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self, x: Float[Array, "b d"], inverse: bool = False
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        dim = x.shape[-1]
        matrix = self.param("matrix", lambda rng, shape: jnp.eye(dim), (dim, dim))
        bias = self.param("bias", nn.initializers.zeros, (dim,))
        bijector = distrax.LowerUpperTriangularAffine(matrix=matrix, bias=bias)
        if not inverse:
            return bijector.forward_and_log_det(x)
        return bijector.inverse_and_log_det(x)


class ConditionerMLP(nn.Module):
    """MLP outputting shift and log-scale for an affine coupling."""

    hidden: Tuple[int, ...]
    out_dim: int
    activation: str = "silu"
    use_layernorm: bool = True
    context_dim: int = 0

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        x_pass: Float[Array, "b d"],
        context: Optional[Float[Array, "b *c"]] = None,
    ) -> Float[Array, "b out_dim"]:
        act = get_activation(self.activation)
        h = x_pass
        if self.context_dim > 0:
            if context is None:
                context = jnp.zeros((x_pass.shape[0], self.context_dim), dtype=x_pass.dtype)
            if context.ndim == 1:
                context = context[:, None]
            h = jnp.concatenate([x_pass, context], axis=-1)

        for width in self.hidden:
            h = act(nn.Dense(width)(h))
            if self.use_layernorm:
                h = nn.LayerNorm()(h)

        # Zero-initialize the output head so each coupling starts as the identity map.
        return nn.Dense(
            self.out_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h)


class AffineCoupling(nn.Module):
    """RealNVP affine coupling layer conditioned on context."""

    mask: Bool[Array, "d"]
    hidden: Tuple[int, ...]
    activation: str = "silu"
    stable_scale: bool = True
    scale_clip: float = 5.0
    use_layernorm: bool = True
    context_dim: int = 0

    @nn.compact
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        x: Float[Array, "b d"],
        context: Optional[Float[Array, "b *c"]] = None,
        inverse: bool = False,
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        dim = x.shape[-1]
        mask = self.mask.astype(x.dtype)
        x_pass = x * mask

        # Conditioner outputs concatenated (log_scale, shift) of shape (b, 2 * d).
        st = ConditionerMLP(
            hidden=self.hidden,
            out_dim=2 * dim,
            activation=self.activation,
            use_layernorm=self.use_layernorm,
            context_dim=self.context_dim,
        )(x_pass, context)
        s, t = jnp.split(st, 2, axis=-1)

        if self.stable_scale:
            s = jnp.tanh(s) * self.scale_clip

        if not inverse:
            y = x * mask + (1.0 - mask) * (x * jnp.exp(s) + t)
            logdet = jnp.sum((1.0 - mask) * s, axis=-1)
        else:
            y = x * mask + (1.0 - mask) * ((x - t) * jnp.exp(-s))
            logdet = -jnp.sum((1.0 - mask) * s, axis=-1)
        return y, logdet


class FlowBlock(nn.Module):
    """One flow block: optional ActNorm, LU linear layer, and two couplings."""

    dim: int
    hidden: Tuple[int, ...]
    activation: str = "silu"
    use_actnorm: bool = False
    use_linear: bool = True
    use_layernorm_in_conditioner: bool = True
    context_dim: int = 0
    stable_scale: bool = True
    scale_clip: float = 5.0

    def setup(self) -> None:
        m1 = jnp.concatenate(
            [jnp.ones(self.dim // 2), jnp.zeros(self.dim - self.dim // 2)]
        ).astype(bool)
        m2 = jnp.logical_not(m1)

        self.norm = ActNorm() if self.use_actnorm else IdentityTransform()
        self.mix = InvertibleLinearPLU() if self.use_linear else IdentityTransform()
        self.coup1 = AffineCoupling(
            mask=m1,
            hidden=self.hidden,
            activation=self.activation,
            use_layernorm=self.use_layernorm_in_conditioner,
            context_dim=self.context_dim,
            stable_scale=self.stable_scale,
            scale_clip=self.scale_clip,
        )
        self.coup2 = AffineCoupling(
            mask=m2,
            hidden=self.hidden,
            activation=self.activation,
            use_layernorm=self.use_layernorm_in_conditioner,
            context_dim=self.context_dim,
            stable_scale=self.stable_scale,
            scale_clip=self.scale_clip,
        )

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        x: Float[Array, "b d"],
        context: Optional[Float[Array, "b *c"]] = None,
        inverse: bool = False,
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        total_logdet = jnp.zeros(x.shape[0], dtype=x.dtype)
        h = x
        if not inverse:
            h, ld = self.norm(h, inverse=False)
            total_logdet = total_logdet + ld
            h, ld = self.mix(h, inverse=False)
            total_logdet = total_logdet + ld
            h, ld = self.coup1(h, context=context, inverse=False)
            total_logdet = total_logdet + ld
            h, ld = self.coup2(h, context=context, inverse=False)
            total_logdet = total_logdet + ld
        else:
            h, ld = self.coup2(h, context=context, inverse=True)
            total_logdet = total_logdet + ld
            h, ld = self.coup1(h, context=context, inverse=True)
            total_logdet = total_logdet + ld
            h, ld = self.mix(h, inverse=True)
            total_logdet = total_logdet + ld
            h, ld = self.norm(h, inverse=True)
            total_logdet = total_logdet + ld
        return h, total_logdet


class RealNVPFlow(nn.Module):
    """Conditional RealNVP flow with a standard normal base."""

    n_blocks: int
    dim: int
    hidden: Tuple[int, ...] = (512, 512)
    activation: str = "silu"
    use_actnorm: bool = False
    use_linear: bool = True
    use_layernorm_in_conditioner: bool = True
    context_dim: int = 0
    stable_scale: bool = True
    scale_clip: float = 5.0

    def setup(self) -> None:
        self.blocks = [
            FlowBlock(
                dim=self.dim,
                hidden=self.hidden,
                activation=self.activation,
                use_actnorm=self.use_actnorm,
                use_linear=self.use_linear,
                use_layernorm_in_conditioner=self.use_layernorm_in_conditioner,
                context_dim=self.context_dim,
                stable_scale=self.stable_scale,
                scale_clip=self.scale_clip,
            )
            for _ in range(self.n_blocks)
        ]
        self.base_dist = distrax.MultivariateNormalDiag(
            loc=jnp.zeros(self.dim),
            scale_diag=jnp.ones(self.dim),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[Array, "b d"],
        context: Optional[Float[Array, "b *c"]] = None,
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        """Map data x to latent z and return total log-det."""
        total_logdet = jnp.zeros(x.shape[0], dtype=x.dtype)
        h = x
        for block in self.blocks:
            h, ld = block(h, context=context, inverse=False)
            total_logdet = total_logdet + ld
        return h, total_logdet

    @jaxtyped(typechecker=beartype)
    def inverse(
        self,
        z: Float[Array, "b d"],
        context: Optional[Float[Array, "b *c"]] = None,
    ) -> Tuple[Float[Array, "b d"], Float[Array, "b"]]:
        """Map latent z to data x and return total log-det."""
        total_logdet = jnp.zeros(z.shape[0], dtype=z.dtype)
        h = z
        for block in reversed(self.blocks):
            h, ld = block(h, context=context, inverse=True)
            total_logdet = total_logdet + ld
        return h, total_logdet

    @jaxtyped(typechecker=beartype)
    def logprob(
        self,
        x: Float[Array, "b d"],
        context: Optional[Float[Array, "b *c"]] = None,
    ) -> Float[Array, "b"]:
        """Exact conditional log-prob log p(x | context)."""
        z, ld = self.forward(x, context)
        return self.base_dist.log_prob(z) + ld

    @jaxtyped(typechecker=beartype)
    def sample(
        self,
        rng: PRNGKeyArray,
        n: int,
        context: Optional[Float[Array, "n *c"]] = None,
    ) -> Float[Array, "n d"]:
        """Draw n conditional samples x ~ p(x | context)."""
        z = self.base_dist.sample(seed=rng, sample_shape=(n,))
        x, _ = self.inverse(z, context)
        return x


class FlowWorldModel(nn.Module):
    """Conditional RealNVP world model for p(reward, delta_state | s, a)."""

    num_layers: int
    layer_width: int
    output_dim: int
    x_dim: int
    activation: str = "silu"
    use_actnorm: bool = False
    use_linear: bool = True
    conditioner_use_layernorm: bool = True
    stable_scale: bool = True
    scale_clip: float = 5.0

    def setup(self) -> None:
        self.flow = RealNVPFlow(
            n_blocks=self.num_layers,
            dim=self.output_dim,
            hidden=(self.layer_width, self.layer_width),
            activation=self.activation,
            use_actnorm=self.use_actnorm,
            use_linear=self.use_linear,
            use_layernorm_in_conditioner=self.conditioner_use_layernorm,
            context_dim=self.x_dim,
            stable_scale=self.stable_scale,
            scale_clip=self.scale_clip,
        )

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
    def __call__(
        self,
        y: Float[Array, "b out_dim"],
        s: Float[Array, "b s_dim"],
        a: Float[Array, "b a_dim"],
        rng: Array,
    ) -> Dict[str, Array]:
        """Initialize the flow and return batch NLL and log-probs."""
        x = jnp.concatenate([s, a], axis=-1)
        logp = self.logprob(y, x)
        return {"nll": -jnp.mean(logp), "logprob": logp}

    @jaxtyped(typechecker=beartype)
    def logprob(
        self,
        y: Float[Array, "b out_dim"],
        x: Float[Array, "b x_dim"],
    ) -> Float[Array, "b"]:
        """Evaluate conditional log-density log p(y | x)."""
        return self.flow.logprob(y, context=x)

    @jaxtyped(typechecker=beartype)
    def encode(
        self,
        y: Float[Array, "b out_dim"],
        s: Float[Array, "b s_dim"],
        a: Float[Array, "b a_dim"],
    ) -> Tuple[Float[Array, "b out_dim"], Float[Array, "b"]]:
        """Map packed target y conditioned on (s, a) to base latent z."""
        x = jnp.concatenate([s, a], axis=-1)
        return self.flow.forward(y, context=x)

    @jaxtyped(typechecker=beartype)
    def decode(
        self,
        s: Float[Array, "*b s_dim"],
        a: Float[Array, "*b a_dim"],
        z: Optional[Float[Array, "*b out_dim"]] = None,
        rng: Optional[PRNGKeyArray] = None,
    ) -> Float[Array, "*b out_dim"]:
        """Map latent z (or a base sample) given (s, a) to packed [reward, delta_state]."""
        x = jnp.concatenate([s, a], axis=-1)
        if z is None:
            if rng is None:
                raise ValueError("Provide either latent z or rng.")
            if x.ndim == 1:
                z = self.flow.base_dist.sample(seed=rng, sample_shape=(1,))
                y, _ = self.flow.inverse(z, context=x[None, :])
                return jnp.squeeze(y, axis=0)
            z = self.flow.base_dist.sample(seed=rng, sample_shape=(x.shape[0],))
        y, _ = self.flow.inverse(z, context=x)
        return y

    @jaxtyped(typechecker=beartype)
    def flow_forward(
        self,
        y: Float[Array, "b out_dim"],
        x: Float[Array, "b x_dim"],
    ) -> Tuple[Float[Array, "b out_dim"], Float[Array, "b"]]:
        """Forward flow y -> z (callable via module.apply)."""
        return self.flow.forward(y, context=x)

    @jaxtyped(typechecker=beartype)
    def flow_inverse(
        self,
        z: Float[Array, "b out_dim"],
        x: Float[Array, "b x_dim"],
    ) -> Tuple[Float[Array, "b out_dim"], Float[Array, "b"]]:
        """Inverse flow z -> y (callable via module.apply)."""
        return self.flow.inverse(z, context=x)
