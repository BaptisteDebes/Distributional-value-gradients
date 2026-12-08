"""Stochastic observation and MuJoCo dynamics noise wrappers."""

from typing import Any, Callable, Dict, Optional, Tuple

from beartype import beartype
import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics
from jaxtyping import Float, jaxtyped
import numpy as np

from dvg.envs.custom_2d import register_custom_envs

try:
    import mujoco
except ImportError:
    mujoco = None


# Gaussian dynamics noise standard deviations following Khraishi & Okhrati (2023)
# and Luo et al. (2021), keyed by base MuJoCo task name.
BASE_DYNAMICS_NOISE: Dict[str, Dict[str, float]] = {
    "InvertedPendulum": {"sigma_qpos": 0.02, "sigma_qvel": 0.02},
    "InvertedDoublePendulum": {"sigma_qpos": 0.01, "sigma_qvel": 0.01},
    "Reacher": {"sigma_qpos": 0.01, "sigma_qvel": 0.01},
    "Walker2d": {"sigma_qpos": 0.005, "sigma_qvel": 0.005},
    "HalfCheetah": {"sigma_qpos": 0.005, "sigma_qvel": 0.005},
    "Ant": {"sigma_qpos": 0.01, "sigma_qvel": 0.01},
    "Hopper": {"sigma_qpos": 0.003, "sigma_qvel": 0.003},
    "Humanoid": {"sigma_qpos": 0.003, "sigma_qvel": 0.003},
}

DYNAMICS_NOISE_CONFIGS: Dict[str, Dict[str, float]] = {
    f"{task}-{ver}": cfg
    for task, cfg in BASE_DYNAMICS_NOISE.items()
    for ver in ("v2", "v3", "v4", "v5")
}

OBSERVATION_SCALE_MODES: Dict[str, Tuple[float, float]] = {
    "": (1.0, 1.0),
    "small": (0.9, 1.1),
    "medium": (0.8, 1.2),
    "large": (0.7, 1.3),
}


class RandomUniformScaleObservation(gym.ObservationWrapper):
    """Multiplies observations by a random uniform scale (adapted from noisyenv).

    Samples a scalar from [low, high] once per episode (or every step if
    resample_each_step is True).
    """

    def __init__(
        self,
        env: gym.Env,
        noise_rate: float = 1.0,
        low: float = 0.8,
        high: float = 1.2,
        size: Optional[int] = 1,
        resample_each_step: bool = False,
    ) -> None:
        super().__init__(env)
        self.noise_rate = noise_rate
        self.low = low
        self.high = high
        self.size = size
        self.resample_each_step = resample_each_step
        self.current_scale: Optional[np.ndarray] = None

    def reset(self, **kwargs: Any) -> Tuple[Float[np.ndarray, "..."], dict]:
        """Reset the underlying environment and sample a new per-episode scale."""
        obs, info = self.env.reset(**kwargs)
        if not self.resample_each_step:
            self._sample_scale(obs)
        return self.observation(obs), info

    def _sample_scale(self, observation: Float[np.ndarray, "..."]) -> None:
        if np.random.rand() <= self.noise_rate:
            shape = observation.shape if self.size is None else self.size
            self.current_scale = np.random.uniform(low=self.low, high=self.high, size=shape)
        else:
            self.current_scale = None

    @jaxtyped(typechecker=beartype)
    def observation(self, observation: Float[np.ndarray, "..."]) -> Float[np.ndarray, "..."]:
        """Apply the active multiplicative scale factor to an observation."""
        if self.resample_each_step:
            self._sample_scale(observation)
        if self.current_scale is not None:
            return observation * self.current_scale
        return observation


class MujocoStateNoise(gym.Wrapper):
    """Adds Gaussian noise to MuJoCo (qpos, qvel) after every step.

    Works with both Gymnasium mujoco (model/data) and legacy mujoco-py (sim).
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        sigma_qpos: float,
        sigma_qvel: float,
        apply_on_reset: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(env)
        self.sigma_qpos = float(sigma_qpos)
        self.sigma_qvel = float(sigma_qvel)
        self.apply_on_reset = bool(apply_on_reset)
        self.rng = np.random.default_rng(seed)

        unwrapped = self.env.unwrapped
        self._has_mj_new = (
            hasattr(unwrapped, "model")
            and hasattr(unwrapped, "data")
            and mujoco is not None
        )
        self._has_mj_py = hasattr(unwrapped, "sim") and hasattr(
            getattr(unwrapped, "sim", None), "data"
        )
        if not (self._has_mj_new or self._has_mj_py):
            raise TypeError(
                "MujocoStateNoise requires a MuJoCo-backed environment (mujoco or mujoco_py)."
            )

        self._set_state = getattr(unwrapped, "set_state", None)
        self._get_obs = getattr(unwrapped, "_get_obs", None)

    def reset(self, **kwargs: Any) -> Tuple[Float[np.ndarray, "..."], dict]:
        """Reset the env and optionally add Gaussian noise to the initial state."""
        obs, info = self.env.reset(**kwargs)
        if self.apply_on_reset and (self.sigma_qpos > 0.0 or self.sigma_qvel > 0.0):
            obs = self._inject_and_refresh(obs)
        return obs, info

    def step(
        self, action: Float[np.ndarray, "..."]
    ) -> Tuple[Float[np.ndarray, "..."], Any, bool, bool, dict]:
        """Step the env and add Gaussian noise to (qpos, qvel)."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.sigma_qpos > 0.0 or self.sigma_qvel > 0.0:
            obs = self._inject_and_refresh(obs)
        return obs, reward, terminated, truncated, info

    @jaxtyped(typechecker=beartype)
    def _inject_and_refresh(
        self, obs_fallback: Float[np.ndarray, "..."]
    ) -> Float[np.ndarray, "..."]:
        unwrapped = self.env.unwrapped
        if self._has_mj_py:
            sim = unwrapped.sim
            qpos = sim.data.qpos.copy()
            qvel = sim.data.qvel.copy()
            if self.sigma_qpos > 0.0:
                qpos += self.rng.normal(0.0, self.sigma_qpos, size=qpos.shape)
            if self.sigma_qvel > 0.0:
                qvel += self.rng.normal(0.0, self.sigma_qvel, size=qvel.shape)
            if callable(self._set_state):
                self._set_state(qpos, qvel)
            else:
                sim.data.qpos[:] = qpos
                sim.data.qvel[:] = qvel
                sim.forward()
            return self._get_obs() if callable(self._get_obs) else obs_fallback

        data = unwrapped.data
        model = unwrapped.model
        qpos = np.array(data.qpos, copy=True)
        qvel = np.array(data.qvel, copy=True)
        if self.sigma_qpos > 0.0:
            qpos += self.rng.normal(0.0, self.sigma_qpos, size=qpos.shape)
        if self.sigma_qvel > 0.0:
            qvel += self.rng.normal(0.0, self.sigma_qvel, size=qvel.shape)
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(model, data)
        return self._get_obs() if callable(self._get_obs) else obs_fallback


def _maybe_register_legacy_mujoco(env_id: str) -> None:
    if env_id.endswith(("-v2", "-v3")):
        try:
            import gymnasium_robotics

            gym.register_envs(gymnasium_robotics)
        except ImportError as exc:
            base = env_id.rsplit("-", 1)[0]
            raise ImportError(
                f"Legacy environment {env_id} requires gymnasium-robotics and mujoco-py. "
                f"Install the mujoco-v2 extra or use {base}-v5 instead."
            ) from exc


def make_env_factory(
    env_id: str,
    seed: int,
    custom_env_n_modes: int = 5,
    observation_noise_type: str = "",
    observation_noise_mode: str = "",
    dynamics_noise_type: str = "",
    dynamics_noise_mode: str = "",
    record_stats: bool = True,
) -> Callable[[], gym.Env]:
    """Return a thunk that builds a Gym env with optional noise wrappers.

    Args:
        env_id: Gym env ID (e.g. Ant-v5, Humanoid-v2, Custom2D-v0).
        seed: Random seed for action space and dynamics noise.
        custom_env_n_modes: Number of bonus locations for Custom2D-v0.
        observation_noise_type: Empty string or "multiplicative".
        observation_noise_mode: Empty string, "small", "medium", or "large".
        dynamics_noise_type: Empty string or "gaussian".
        dynamics_noise_mode: Empty string or "medium".
        record_stats: Whether to wrap with RecordEpisodeStatistics.

    Returns:
        Callable that creates one configured Gym env.
    """
    register_custom_envs()
    _maybe_register_legacy_mujoco(env_id)

    if observation_noise_type and dynamics_noise_type:
        raise ValueError("Specify at most one of observation_noise_type or dynamics_noise_type.")
    if observation_noise_type not in ("", "multiplicative"):
        raise ValueError(f"Unsupported observation_noise_type: {observation_noise_type}")
    if observation_noise_mode not in OBSERVATION_SCALE_MODES:
        raise ValueError(f"Unsupported observation_noise_mode: {observation_noise_mode}")
    if dynamics_noise_type not in ("", "gaussian"):
        raise ValueError(f"Unsupported dynamics_noise_type: {dynamics_noise_type}")
    if dynamics_noise_mode not in ("", "medium"):
        raise ValueError(f"Unsupported dynamics_noise_mode: {dynamics_noise_mode}")
    if env_id == "Custom2D-v0" and (observation_noise_type or dynamics_noise_type):
        raise ValueError("Observation and dynamics noise wrappers apply to MuJoCo tasks only.")
    if dynamics_noise_type == "gaussian" and env_id not in DYNAMICS_NOISE_CONFIGS:
        raise ValueError(f"No Gaussian dynamics noise configuration for {env_id}.")

    def thunk() -> gym.Env:
        env_kwargs = {"n_modes": custom_env_n_modes} if env_id == "Custom2D-v0" else {}
        env = gym.make(env_id, **env_kwargs)
        if record_stats:
            env = RecordEpisodeStatistics(env)
        env.action_space.seed(seed)

        if observation_noise_type == "multiplicative":
            low, high = OBSERVATION_SCALE_MODES[observation_noise_mode]
            env = RandomUniformScaleObservation(
                env,
                noise_rate=1.0,
                low=low,
                high=high,
                size=1,
                resample_each_step=False,
            )
        elif dynamics_noise_type == "gaussian":
            cfg = DYNAMICS_NOISE_CONFIGS[env_id]
            env = MujocoStateNoise(
                env,
                sigma_qpos=cfg["sigma_qpos"],
                sigma_qvel=cfg["sigma_qvel"],
                seed=seed,
            )
        return env

    return thunk
