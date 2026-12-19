"""Optional openenv-core bindings. The HTTP server does not require OpenEnv."""

import secrets
import uuid

from openenv.core.env_server import Action, Environment, Observation, State

from .protocol import OmarchyRLEnv


class ToolAction(Action):
    name: str
    arguments: dict


class ToolObservation(Observation):
    observation: str
    tools: list[dict] = []
    truncated: bool = False


class OpenEnvAdapter(Environment[ToolAction, ToolObservation, State]):
    def __init__(self, env_family, tier=1, **options):
        super().__init__()
        self.env = OmarchyRLEnv(**options)
        self.family, self.tier = env_family, tier
        self._state = State()

    @property
    def state(self):
        return self._state

    def reset(self, seed=None, episode_id=None, **kwargs):
        if seed is None:
            from .firewall import SEED_NAMESPACES

            low, high = SEED_NAMESPACES[self.env.gate.split]
            seed = low + secrets.randbelow(high - low)
        obs, info = self.env.reset(self.family, seed, kwargs.get("tier", self.tier))
        self._state = State(episode_id=episode_id or uuid.uuid4().hex)
        return ToolObservation(observation=obs, **info)

    def step(self, action, timeout_s=None, **kwargs):
        result = self.env.step(action.model_dump())
        self._state.step_count += 1
        return ToolObservation(
            observation=result.observation,
            reward=result.reward,
            done=result.terminated or result.truncated,
            truncated=result.truncated,
        )

    def close(self):
        self.env.close()
