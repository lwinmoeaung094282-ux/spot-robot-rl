"""Spot flat-terrain locomotion environment.

Builds directly on the Isaac Lab SpotFlatEnvCfg so you get all the
Spot-specific reward shaping, observation set, and event randomisation
out of the box.  Override whatever you need here.
"""

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.flat_env_cfg import (
    SpotFlatEnvCfg,
    SpotFlatEnvCfg_PLAY,
)


@configclass
class SpotRobotFlatEnvCfg(SpotFlatEnvCfg):
    """Spot flat-terrain environment for the SpotRobot project."""

    def __post_init__(self):
        super().__post_init__()

        # ------------------------------------------------------------------ #
        # Training scale                                                       #
        # ------------------------------------------------------------------ #
        self.scene.num_envs = 4096
        self.scene.env_spacing = 2.5

        # ------------------------------------------------------------------ #
        # Curriculum: start with modest terrain difficulty                     #
        # ------------------------------------------------------------------ #
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.difficulty_range = (0.0, 0.75)


@configclass
class SpotRobotFlatEnvCfg_PLAY(SpotFlatEnvCfg_PLAY):
    """Play version — small scene, no randomisation."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
