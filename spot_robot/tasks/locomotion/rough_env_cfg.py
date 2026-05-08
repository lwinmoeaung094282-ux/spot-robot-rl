"""Spot rough-terrain locomotion environment.

Inherits the full LocomotionVelocityRoughEnvCfg base (height scanner,
curriculum terrains, etc.) and layers on the Spot-specific MDP elements
from the flat env config.
"""

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp as spot_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

# Bring in the flat env's Action / Command / Event / Reward / Termination configs
from spot_robot.tasks.locomotion.flat_env_cfg import (
    SpotRobotFlatEnvCfg,
)

##
# Pre-defined configs
##
from isaaclab_assets.robots.spot import SPOT_CFG  # isort: skip
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip


@configclass
class SpotRoughObservationsCfg:
    """Observations for rough terrain — adds height scan on top of flat obs."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        )
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SpotRobotRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Spot on rough / curriculum terrains with height-scan observations."""

    # Re-use the Spot-specific MDP configs from the flat env
    observations: SpotRoughObservationsCfg = SpotRoughObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # ---- robot -------------------------------------------------------- #
        self.scene.robot = SPOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # ---- simulation --------------------------------------------------- #
        self.decimation = 10        # 50 Hz policy
        self.episode_length_s = 20.0
        self.sim.dt = 0.002         # 500 Hz physics
        self.sim.render_interval = self.decimation
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "multiply"
        self.sim.physics_material.restitution_combine_mode = "multiply"

        # ---- sensors ------------------------------------------------------ #
        self.scene.contact_forces.update_period = self.sim.dt
        # Height scanner already configured by LocomotionVelocityRoughEnvCfg

        # ---- terrain ------------------------------------------------------ #
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=ROUGH_TERRAINS_CFG,
            max_init_terrain_level=5,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            debug_vis=False,
        )

        # ---- training scale ----------------------------------------------- #
        self.scene.num_envs = 4096
        self.scene.env_spacing = 3.0

        # ---- Spot-specific MDP: copy from flat env ------------------------- #
        from spot_robot.tasks.locomotion.flat_env_cfg import SpotRobotFlatEnvCfg as _FlatCfg

        _flat = _FlatCfg()
        _flat.__post_init__()

        self.actions = _flat.actions
        self.commands = _flat.commands
        self.rewards = _flat.rewards
        self.terminations = _flat.terminations
        self.events = _flat.events


@configclass
class SpotRobotRoughEnvCfg_PLAY(SpotRobotRoughEnvCfg):
    """Play version — small scene, no randomisation."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
