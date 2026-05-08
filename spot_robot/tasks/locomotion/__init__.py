"""Locomotion tasks for the Spot Robot project."""

import gymnasium as gym

from spot_robot.tasks.locomotion.agents.rsl_rl_ppo_cfg import (
    SpotRobotFlatPPORunnerCfg,
    SpotRobotRoughPPORunnerCfg,
)
from spot_robot.tasks.locomotion.flat_env_cfg import (
    SpotRobotFlatEnvCfg,
    SpotRobotFlatEnvCfg_PLAY,
)
from spot_robot.tasks.locomotion.rough_env_cfg import (
    SpotRobotRoughEnvCfg,
    SpotRobotRoughEnvCfg_PLAY,
)

##
# Register Gym environments
##

gym.register(
    id="Isaac-Spot-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SpotRobotFlatEnvCfg,
        "rsl_rl_cfg_entry_point": SpotRobotFlatPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Spot-Flat-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SpotRobotFlatEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": SpotRobotFlatPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Spot-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SpotRobotRoughEnvCfg,
        "rsl_rl_cfg_entry_point": SpotRobotRoughPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Spot-Rough-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SpotRobotRoughEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": SpotRobotRoughPPORunnerCfg,
    },
)
