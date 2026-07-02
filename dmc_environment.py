"""Standalone environment wrapper for dm_control-backed tasks.

Mirrors the delegate interface consumed by the CARES-side ``SARLEnvironment``
wrapper (see ``drone_gym`` / ``DroneEnvironment``) without importing
``cares_reinforcement_learning``. Reusable by any dm_control-derived domain in
this project.

The wrapper works in the *native* dm_control action space
(``[min_action_value, max_action_value]``); action normalization is the concern
of the downstream CARES wrapper, not this package.

It is constructed with a ``build_fn(seed) -> dm_control control.Environment`` so
that ``set_seed`` can rebuild the underlying simulation with a new seed (the
equivalent of re-running ``suite.load`` in the original DMCS wrapper).
"""

from typing import Any, Callable

import cv2
import numpy as np
from dm_control.utils import containers


class DMCEnvironment:
    """Wraps a dm_control ``control.Environment`` behind a gym-style interface."""

    def __init__(
        self,
        build_fn: Callable[[int], Any],
        seed: int = 0,
        camera_id: int = 0,
    ) -> None:
        
        self._build_fn = build_fn
        self._camera_id = camera_id
        self._observation_space: int | None = None
        self.set_seed(seed)

    @classmethod
    def from_suite(
        cls,
        suite: containers.TaggedTasks,
        task: str,
        extra_kwargs: dict | None = None,
        camera_id: int = 0,
    ) -> "DMCEnvironment":
        """Builds a wrapper from a dm_control ``TaggedTasks`` SUITE.

        ``extra_kwargs`` is forwarded verbatim to the dm_control task function
        (e.g. ``time_limit``), except for the special ``max_episode_steps`` key:
        dm_control caps episodes by ``time_limit`` (seconds), not step count, so
        it is translated to ``time_limit = max_episode_steps * control_timestep``.
        The ``- 0.5`` nudge keeps the internal step limit
        (``time_limit / control_timestep``) safely within ``(N-1, N]`` so exactly
        ``N`` steps are taken regardless of floating-point rounding.

        The random seed is owned by ``set_seed`` via ``build_fn``, so callers must
        not pass ``random`` in ``extra_kwargs``.
        """
        extra_kwargs = dict(extra_kwargs or {})
        max_episode_steps = extra_kwargs.pop("max_episode_steps", None)

        if max_episode_steps is not None:
            if "time_limit" in extra_kwargs:
                raise ValueError(
                    "Pass either 'max_episode_steps' or 'time_limit', not both."
                )
            # control_timestep is independent of the seed; probe once to read it.
            control_timestep = suite[task](random=0, **extra_kwargs).control_timestep()
            extra_kwargs["time_limit"] = (max_episode_steps - 0.5) * control_timestep

        def build_fn(seed):
            return suite[task](random=seed, **extra_kwargs)

        return cls(build_fn, camera_id=camera_id)

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self.env = self._build_fn(seed)

    @property
    def min_action_value(self) -> np.ndarray:
        return self.env.action_spec().minimum

    @property
    def max_action_value(self) -> np.ndarray:
        return self.env.action_spec().maximum

    @property
    def action_num(self) -> int:
        return self.env.action_spec().shape[0]

    @property
    def observation_space(self) -> int:
        if self._observation_space is None:
            time_step = self.env.reset()
            observation = np.hstack(list(time_step.observation.values()))
            self._observation_space = len(observation)
        return self._observation_space

    def sample_action(self) -> np.ndarray:
        return np.random.uniform(
            self.min_action_value, self.max_action_value, size=self.action_num
        )

    def reset(self, training: bool = True) -> np.ndarray:
        time_step = self.env.reset()
        # e.g. position, orientation, joint_angles
        return np.hstack(list(time_step.observation.values()))

    def step(self, action: np.ndarray) -> tuple:
        time_step = self.env.step(action)
        state = np.hstack(list(time_step.observation.values()))
        # for consistency with open ai gym just add false for truncated
        return state, time_step.reward, time_step.last(), False, {}

    def grab_frame(self, height: int = 240, width: int = 300) -> np.ndarray:
        frame = self.env.physics.render(
            camera_id=self._camera_id, height=height, width=width
        )
        # Convert to BGR for use with OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame

    def get_overlay_info(self) -> dict:
        # TODO: Add overlay information for gyms as needed
        return {}
