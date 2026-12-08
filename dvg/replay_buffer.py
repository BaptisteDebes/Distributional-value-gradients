"""Fixed-size n-step replay buffer for continuous-control RL."""

from collections import deque
from typing import NamedTuple, Optional, Tuple, Union

from beartype import beartype
from jaxtyping import Float, jaxtyped
import numpy as np

ScalarFloat = Union[float, np.floating]


class SampleBatch(NamedTuple):
    """Mini-batch of transitions sampled from the replay buffer."""

    observations: Float[np.ndarray, "b s_dim"]
    actions: Float[np.ndarray, "b a_dim"]
    next_observations: Float[np.ndarray, "b s_dim"]
    rewards: Float[np.ndarray, "b 1"]
    dones: Float[np.ndarray, "b"]


class NstepReturnReplayBuffer:
    """Fixed-size circular replay buffer with n-step returns."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_size: int,
        gamma: float,
        n_step: int = 1,
        parallel_env: int = 1,
    ) -> None:
        # Pre-allocated transition arrays.
        self.state_buffer = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action_buffer = np.zeros((max_size, action_dim), dtype=np.float32)
        self.reward_buffer = np.zeros((max_size, 1), dtype=np.float32)
        self.next_state_buffer = np.zeros((max_size, state_dim), dtype=np.float32)
        self.done_buffer = np.zeros((max_size,), dtype=np.float32)

        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.n_step = n_step
        self.parallel_env = parallel_env
        self.n_step_buffer = [deque(maxlen=n_step) for _ in range(parallel_env)]
        self.env_cursor = 0
        self.gamma = np.array([gamma], dtype=np.float32)
        self.state_dim = state_dim
        self.action_dim = action_dim

    @jaxtyped(typechecker=beartype)
    def add(
        self,
        state: Float[np.ndarray, "s_dim"],
        next_state: Float[np.ndarray, "s_dim"],
        action: Float[np.ndarray, "a_dim"],
        reward: ScalarFloat,
        done: ScalarFloat,
    ) -> Tuple[
        Optional[Float[np.ndarray, "s_dim"]],
        Optional[Float[np.ndarray, "1"]],
        Optional[Float[np.ndarray, "s_dim"]],
    ]:
        """Add one transition and write an n-step entry once n steps are buffered."""
        if self.env_cursor == self.parallel_env:
            self.env_cursor = 0

        buf = self.n_step_buffer[self.env_cursor]
        buf.append((state, action, reward, next_state, done))

        n_step_obs = None
        n_step_reward = None
        n_step_next_obs = None

        if len(buf) == self.n_step:
            n_step_obs, n_step_action, n_step_reward, n_step_next_obs, n_step_done = (
                self._calc_multistep_return(buf)
            )
            self.state_buffer[self.ptr] = n_step_obs
            self.action_buffer[self.ptr] = n_step_action
            self.reward_buffer[self.ptr] = n_step_reward
            self.next_state_buffer[self.ptr] = n_step_next_obs
            self.done_buffer[self.ptr] = n_step_done

            self.ptr = (self.ptr + 1) % self.max_size
            self.size = min(self.size + 1, self.max_size)

        self.env_cursor += 1
        return n_step_obs, n_step_reward, n_step_next_obs

    def _calc_multistep_return(
        self, n_step_buffer: deque
    ) -> Tuple[
        Float[np.ndarray, "s_dim"],
        Float[np.ndarray, "a_dim"],
        Float[np.ndarray, "1"],
        Float[np.ndarray, "s_dim"],
        ScalarFloat,
    ]:
        rew, next_obs, done = n_step_buffer[-1][-3:]
        rew_acc = np.array([rew], dtype=np.float32)

        for transition in reversed(list(n_step_buffer)[:-1]):
            r, n_o, d = transition[-3:]
            rew_acc = np.array([r], dtype=np.float32) + self.gamma * rew_acc * (1.0 - d)
            if d:
                next_obs, done = n_o, d

        return n_step_buffer[0][0], n_step_buffer[0][1], rew_acc, next_obs, done

    @jaxtyped(typechecker=beartype)
    def sample(self, batch_size: int) -> SampleBatch:
        """Sample a random batch of transitions with replacement."""
        indices = np.random.choice(self.size, size=batch_size, replace=True)
        return SampleBatch(
            observations=self.state_buffer[indices],
            actions=self.action_buffer[indices],
            next_observations=self.next_state_buffer[indices],
            rewards=self.reward_buffer[indices],
            dones=self.done_buffer[indices],
        )

    def __len__(self) -> int:
        return self.size
