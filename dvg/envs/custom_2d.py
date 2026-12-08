"""Stochastic 2D point-mass RL benchmark (Custom2D-v0) from Section 6.1."""

from functools import partial
from typing import Dict, NamedTuple, Optional, Tuple, Union

from beartype import beartype
import gymnasium as gym
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, jaxtyped
import numpy as np


class PipelineState(NamedTuple):
    """Physics and bonus state for Custom2DEnv."""

    position: Float[Array, "2"]
    velocity: Float[Array, "2"]
    steps: Int[Array, ""]
    collision_memory: Bool[Array, "m"]
    goal_reached: Bool[Array, ""]
    waiting_steps: Int[Array, ""]
    waiting: Bool[Array, ""]
    bonus_positions: Float[Array, "2"]
    bonus_positions_index: Int[Array, ""]


class EnvState(NamedTuple):
    """Full JAX state for Custom2DEnv."""

    pipeline_state: PipelineState
    done: Bool[Array, ""]
    truncated: Bool[Array, ""]


@jaxtyped(typechecker=beartype)
def generate_polygon_vertices(n_modes: int, radius: float = 2.0) -> Float[Array, "m 2"]:
    """Place n_modes points evenly on a circle of given radius."""
    angles = jnp.linspace(0.0, 2.0 * jnp.pi, num=n_modes, endpoint=False)
    return jnp.stack([radius * jnp.cos(angles), radius * jnp.sin(angles)], axis=-1)


class Custom2DEnv:
    """2D point-mass environment with a hidden goal among M bonus locations.

    On reset, the agent spawns uniformly in [-limit_init, limit_init]^2 and one
    of M bonus locations on a circle is active. Visiting a location marks it in
    the observation. Hitting the active bonus gives reward 10 and ends the
    episode. Leaving [-limit, limit]^2 ends the episode with reward 0.
    """

    def __init__(
        self,
        m: float = 1.0,
        c: float = 0.5,
        c_b: float = 0.5,
        f: float = 1.0,
        mu: float = 0.1,
        dt: float = 0.5,
        reward_value: float = 10.0,
        limit: float = 3.0,
        limit_init: float = 1.0,
        max_steps: Optional[int] = 2500,
        augmented_memory: bool = True,
        random_init: bool = True,
        possible_bonus_positions: Optional[Float[Array, "m 2"]] = None,
    ) -> None:
        self.m = m
        self.c = c
        self.c_b = c_b
        self.f = f
        self.mu = mu
        self.dt = dt
        self.reward_value = reward_value
        self.limit = limit
        self.limit_init = limit_init
        self.max_steps = max_steps
        self.augmented_memory = augmented_memory
        self.random_init = random_init
        self.possible_bonus_positions = (
            generate_polygon_vertices(5, 2.0)
            if possible_bonus_positions is None
            else possible_bonus_positions
        )

        obs_dim = 4 + len(self.possible_bonus_positions) if self.augmented_memory else 4
        self.action_space = gym.spaces.Box(low=-self.f, high=self.f, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

    @jaxtyped(typechecker=beartype)
    def _get_random_position(self, key: PRNGKeyArray) -> Float[Array, "2"]:
        return jax.random.uniform(key, shape=(2,), minval=-self.limit_init, maxval=self.limit_init)

    @jaxtyped(typechecker=beartype)
    def _get_random_bonus_position(
        self, key: PRNGKeyArray
    ) -> Tuple[Float[Array, "2"], Int[Array, ""]]:
        index = jax.random.choice(key, jnp.arange(len(self.possible_bonus_positions)))
        return self.possible_bonus_positions[index], index

    @jaxtyped(typechecker=beartype)
    def _get_obs(self, state: EnvState) -> Float[Array, "obs_dim"]:
        # Observation layout: [pos_x, pos_y, vel_x, vel_y, visit_flags (m)].
        obs = jnp.concatenate(
            [state.pipeline_state.position, state.pipeline_state.velocity], axis=-1
        )
        if self.augmented_memory:
            obs = jnp.concatenate(
                [obs, state.pipeline_state.collision_memory.astype(obs.dtype)], axis=-1
            )
        return obs

    @jaxtyped(typechecker=beartype)
    def _check_collision(self, position: Float[Array, "2"]) -> Bool[Array, "m"]:
        return jnp.linalg.norm(position - self.possible_bonus_positions, axis=1) <= (
            0.5 * self.c + 0.5 * self.c_b
        )

    @jaxtyped(typechecker=beartype)
    def _check_goal_reached(self, state: EnvState, position: Float[Array, "2"]) -> Bool[Array, ""]:
        return jnp.linalg.norm(position - state.pipeline_state.bonus_positions) <= (
            0.5 * self.c + 0.5 * self.c_b
        )

    @jaxtyped(typechecker=beartype)
    def _check_done(self, state: EnvState, position: Float[Array, "2"]) -> Bool[Array, ""]:
        reached_bonus = self._check_goal_reached(state, position)
        out_of_bounds = jnp.logical_or(
            jnp.abs(position[0]) > self.limit, jnp.abs(position[1]) > self.limit
        )
        return jnp.logical_or(reached_bonus, out_of_bounds)

    @jaxtyped(typechecker=beartype)
    def is_done_from_obs_and_reward(
        self, obs: Float[Array, "obs_dim"], reward: Float[Array, ""]
    ) -> Bool[Array, ""]:
        """Check if an imagined (obs, reward) pair is terminal."""
        position = obs[:2]
        out_of_bounds = jnp.logical_or(
            jnp.abs(position[0]) > self.limit, jnp.abs(position[1]) > self.limit
        )
        reward_threshold = reward > (0.75 * self.reward_value)
        return jnp.logical_or(out_of_bounds, reward_threshold)

    @jaxtyped(typechecker=beartype)
    def reset(
        self, key: PRNGKeyArray, init_state: Optional[Dict[str, Array]] = None
    ) -> Tuple[EnvState, Float[Array, "obs_dim"], Float[Array, "1"], Bool[Array, ""]]:
        """Reset point mass position, visit memory, and active bonus location."""
        if init_state is None:
            init_state = {}

        key, _, _ = jax.random.split(key, 3)
        position = init_state.get(
            "position",
            self._get_random_position(key) if self.random_init else jnp.zeros((2,)),
        )
        velocity = init_state.get("velocity", jnp.zeros((2,)))
        steps = init_state.get("steps", jnp.array(0))
        collision_memory = init_state.get(
            "collision_memory",
            jnp.zeros(len(self.possible_bonus_positions), dtype=bool),
        )
        goal_reached = init_state.get("goal_reached", jnp.array(False))
        waiting_steps = init_state.get("waiting_steps", jnp.array(0))
        waiting = init_state.get("waiting", jnp.array(False))

        default_pos, default_idx = self._get_random_bonus_position(key)
        bonus_positions = init_state.get("bonus_positions", default_pos)
        bonus_positions_index = init_state.get("bonus_positions_index", default_idx)

        done = init_state.get("done", jnp.array(False))
        truncated = init_state.get("truncated", jnp.array(False))
        reward = jnp.zeros(1)

        pipeline_state = PipelineState(
            position=position,
            velocity=velocity,
            steps=steps,
            collision_memory=collision_memory,
            goal_reached=goal_reached,
            waiting_steps=waiting_steps,
            waiting=waiting,
            bonus_positions=bonus_positions,
            bonus_positions_index=bonus_positions_index,
        )
        state = EnvState(pipeline_state=pipeline_state, done=done, truncated=truncated)
        return state, self._get_obs(state), reward, done

    @partial(jax.jit, static_argnums=(0,))
    @jaxtyped(typechecker=beartype)
    def step(
        self, state: EnvState, actions: Float[Array, "2"], key: PRNGKeyArray
    ) -> Tuple[EnvState, Float[Array, "obs_dim"], Float[Array, ""], Bool[Array, ""]]:
        """Take one semi-implicit Euler step."""
        forces = jnp.clip(actions, -self.f, self.f)
        acc = forces / self.m - (self.mu / self.m) * state.pipeline_state.velocity
        new_velocity = state.pipeline_state.velocity + acc * self.dt
        new_position = state.pipeline_state.position + new_velocity * self.dt

        collision = self._check_collision(new_position)
        new_collision_memory = jnp.logical_or(state.pipeline_state.collision_memory, collision)

        done = self._check_done(state, new_position)
        new_steps = jnp.where(
            state.pipeline_state.waiting_steps <= 1,
            state.pipeline_state.steps + 1,
            state.pipeline_state.steps,
        )
        if self.max_steps is not None:
            truncated = new_steps >= self.max_steps
            done = jnp.logical_or(truncated, done)
        else:
            truncated = jnp.array(False)

        new_waiting_steps = state.pipeline_state.waiting_steps + state.pipeline_state.waiting
        new_waiting = jnp.logical_or(state.pipeline_state.waiting, done)
        done = jnp.logical_or(state.done, done)

        new_position = jnp.where(new_waiting_steps == 0, new_position, state.pipeline_state.position)
        new_velocity = jnp.where(new_waiting_steps == 0, new_velocity, state.pipeline_state.velocity)

        new_goal_reached = jnp.logical_or(
            state.pipeline_state.goal_reached,
            jnp.logical_and(self._check_goal_reached(state, new_position), new_waiting_steps == 0),
        )

        new_pipeline_state = state.pipeline_state._replace(
            position=new_position,
            velocity=new_velocity,
            steps=new_steps,
            collision_memory=new_collision_memory,
            goal_reached=new_goal_reached,
            waiting_steps=new_waiting_steps,
            waiting=new_waiting,
        )
        new_state = state._replace(
            pipeline_state=new_pipeline_state,
            done=done,
            truncated=truncated,
        )

        reward = jnp.where(
            new_goal_reached,
            jnp.array(self.reward_value, dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )
        reward = jnp.where(new_waiting_steps > 0, jnp.zeros_like(reward), reward)
        return new_state, self._get_obs(new_state), reward, done


class Custom2DGymEnv(gym.Env):
    """Gymnasium wrapper for Custom2DEnv with M bonus locations on a circle."""

    metadata = {"render_modes": []}

    def __init__(self, n_modes: int = 5, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.render_mode = render_mode
        self._cpu = jax.devices("cpu")[0]
        with jax.default_device(self._cpu):
            self.custom_env = Custom2DEnv(
                possible_bonus_positions=generate_polygon_vertices(n_modes, radius=2.0)
            )
            self.key = jax.random.PRNGKey(0)
        self.action_space = self.custom_env.action_space
        self.observation_space = self.custom_env.observation_space
        self.state: Optional[EnvState] = None

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[Float[np.ndarray, "obs_dim"], dict]:
        """Reset the environment on CPU and return the initial observation."""
        # Keep the scalar toy state on CPU to avoid unnecessary GPU transfers.
        with jax.default_device(self._cpu):
            if seed is not None:
                self.key = jax.random.PRNGKey(seed)
            self.key, subkey = jax.random.split(self.key)
            self.state, obs, _, _ = self.custom_env.reset(subkey)
        return np.array(obs, dtype=np.float32), {}

    def step(
        self, action: Union[Float[np.ndarray, "2"], Float[Array, "2"]]
    ) -> Tuple[Float[np.ndarray, "obs_dim"], float, bool, bool, dict]:
        """Step the environment on CPU and return (obs, reward, terminated, truncated, info)."""
        with jax.default_device(self._cpu):
            self.key, subkey = jax.random.split(self.key)
            act = jax.device_put(jnp.asarray(action, dtype=jnp.float32), self._cpu)
            self.state, obs, reward, done = self.custom_env.step(self.state, act, subkey)
        return (
            np.array(obs, dtype=np.float32),
            float(reward),
            bool(done),
            bool(self.state.truncated),
            {},
        )


def register_custom_envs() -> None:
    """Register Custom2D-v0 in Gymnasium if not already registered."""
    if "Custom2D-v0" not in gym.registry:
        gym.register(
            id="Custom2D-v0",
            entry_point="dvg.envs.custom_2d:Custom2DGymEnv",
            max_episode_steps=25,
        )
