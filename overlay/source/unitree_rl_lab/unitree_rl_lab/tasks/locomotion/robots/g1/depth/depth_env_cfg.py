"""G1-29dof 端到端深度感知运控。

两个环境:
  * DepthTeacherEnvCfg  : 老师, 看真值高度扫描 (特权), 从 0 用 PPO 训练
  * DepthDistillEnvCfg  : 在老师环境上加 D435 深度相机 + 学生观测组, 用于 DAgger 蒸馏
"""

import math
import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCameraCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp

from . import mdp_depth as dm

FEET = ".*_ankle_roll_link"

# D435 相对 torso_link 的外参 (来自 g1_29dof_rev_1_0.urdf d435_joint)
D435_POS = (0.0576235, 0.01753, 0.42987)
D435_PITCH = 0.8307767239493009  # 向下约 47.6°
D435_ROT = (math.cos(D435_PITCH / 2), 0.0, math.sin(D435_PITCH / 2), 0.0)  # world 约定 (x 前, z 上)

# -------------------------------------------------------------------------------------- 地形
DEPTH_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        # 中心是坑, 往外走 = 上楼梯
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.30, step_height_range=(0.03, 0.25), step_width=0.30, platform_width=3.0, border_width=1.0
        ),
        # 中心是台, 往外走 = 下楼梯
        "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.25, step_height_range=(0.03, 0.25), step_width=0.30, platform_width=3.0, border_width=1.0
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15, grid_width=0.45, grid_height_range=(0.02, 0.12), platform_width=2.0
        ),
        "rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.0, 0.05), noise_step=0.01, border_width=0.25
        ),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, 0.3), platform_width=2.0, border_width=0.25
        ),
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.05),
    },
)

# G1_NARROW=1: 加入窄楼梯 (宽 0.8-1.6m, 2-4 级, 顶部平台 0.4-1.0m, 踏面 0.24-0.32m), 其他地形按比例缩小
V8 = os.environ.get("G1_V8", "0") == "1"  # v8: 静止站立/指令变化/家居场景/多尺寸楼梯/推人背负/真机深度伪影
NARROW = os.environ.get("G1_NARROW", "0") == "1" or V8
if NARROW:
    from .narrow_stairs import MatsTerrainCfg, NarrowStairsTerrainCfg

    for _k, _v in {"stairs_up": 0.18, "stairs_down": 0.14, "boxes": 0.08, "rough": 0.10, "slope": 0.07, "flat": 0.05}.items():
        DEPTH_TERRAINS_CFG.sub_terrains[_k].proportion = _v
    DEPTH_TERRAINS_CFG.sub_terrains["mats"] = MatsTerrainCfg(proportion=0.12)
    DEPTH_TERRAINS_CFG.sub_terrains["narrow"] = NarrowStairsTerrainCfg(proportion=0.26)

if V8:
    from .narrow_stairs import HouseholdTerrainCfg

    _T = DEPTH_TERRAINS_CFG
    _T.num_cols = 26
    _S = _T.sub_terrains
    _up = dict(step_height_range=(0.03, 0.23), platform_width=3.0, border_width=1.0)
    _S["stairs_up_s"] = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05, step_width=0.25, **_up)
    _S["stairs_up_l"] = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05, step_width=0.38, **_up)
    _S["stairs_down_s"] = terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.04, step_width=0.25, **_up)
    _S["stairs_down_l"] = terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.04, step_width=0.38, **_up)
    _S["household"] = HouseholdTerrainCfg(proportion=0.12)
    for _k, _v in {"stairs_up": 0.09, "stairs_down": 0.08, "boxes": 0.05, "rough": 0.07, "slope": 0.06, "flat": 0.08,
                   "mats": 0.07, "narrow": 0.20}.items():
        _S[_k].proportion = _v
    _S["narrow"].tread_range = (0.22, 0.40)
    _S["narrow"].width_range = (0.6, 3.0)
    _S["narrow"].steps_range = (1, 6)


def _foot_ray(link: str) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + link,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.0, 0.0]),
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )


@configclass
class DepthSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=DEPTH_TERRAINS_CFG,
        max_init_terrain_level=2,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # 老师的特权高度扫描: pelvis 下 yaw 对齐, x∈[-0.6,1.0], y∈[-0.5,0.5], 0.1m → 17×11=187
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.2, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )
    left_foot_scanner = _foot_ray("left_ankle_roll_link")
    right_foot_scanner = _foot_ray("right_ankle_roll_link")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0))


# -------------------------------------------------------------------------------------- 事件 (域随机化)
@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 5.0),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    reset_base = EventTerm(
        func=dm.reset_root_state_narrow,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ["x", "y", "z", "roll", "pitch", "yaw"]},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(6.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


# -------------------------------------------------------------------------------------- 指令
@configclass
class CommandsCfg:
    # heading 指令: 采样目标朝向, wz = 0.5×朝向误差 → 基本走直线, 才能走出 4m 升级地形
    base_velocity = (dm.make_v8_velocity_command_cfg if V8 else dm.make_narrow_velocity_command_cfg)(mdp.UniformVelocityCommandCfg)(
        asset_name="robot",
        resampling_time_range=(3.0, 8.0) if V8 else (20.0, 20.0),
        rel_standing_envs=0.15 if V8 else 0.05,
        rel_heading_envs=0.5 if V8 else 1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.5), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class ActionsCfg:
    JointPositionAction = (dm.make_delayed_joint_position_action_cfg(mdp.JointPositionActionCfg) if V8 else mdp.JointPositionActionCfg)(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


# -------------------------------------------------------------------------------------- 观测
H = 5  # 本体感受历史帧数 (老师)


@configclass
class TeacherObsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2), history_length=H)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), history_length=H)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"}, history_length=H)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), history_length=H)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5), history_length=H)
        last_action = ObsTerm(func=mdp.last_action, history_length=H)
        # 奖励依赖全局步态时钟 → 策略必须能观测到它
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
        height_scan = ObsTerm(func=dm.height_scan_rel, noise=Unoise(n_min=-0.02, n_max=0.02))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
        height_scan = ObsTerm(func=dm.height_scan_rel)
        joint_torque = ObsTerm(func=mdp.joint_effort, scale=0.01)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# -------------------------------------------------------------------------------------- 奖励
@configclass
class RewardsCfg:
    # 任务
    # v3: 原来在"指令朝向系"里跟踪, 策略学会了不转身、侧着/倒着走 (老师角速度跟踪只有 25%)。
    #     改为机体系跟踪 + 朝向对准奖励。
    track_lin_vel = RewTerm(func=dm.track_lin_vel_body_exp, weight=1.5, params={"std": 0.5})
    heading_align = RewTerm(func=dm.heading_alignment, weight=0.5, params={"std": 0.5})
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.75, params={"command_name": "base_velocity", "std": 0.5}
    )
    # v2: 原来每步总奖励为负 → 策略学会"越早摔越好"。提高存活奖励 + 摔倒惩罚
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    termination = RewTerm(func=mdp.is_terminated, weight=-100.0)
    # 姿态 (拟人)
    pelvis_flat = RewTerm(func=mdp.flat_orientation_l2, weight=-3.0)
    torso_upright = RewTerm(func=dm.body_upright_l2, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")})
    base_height = RewTerm(func=dm.base_height_terrain_l2, weight=-5.0, params={"target_height": 0.78})
    arm_swing = RewTerm(func=dm.arm_swing_contralateral, weight=0.3)
    joint_deviation_waist = RewTerm(
        func=mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist.*"])}
    )
    joint_deviation_hips = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint"])},
    )
    joint_deviation_wrists = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.2, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_wrist_.*"])}
    )
    # 脚
    gait = RewTerm(
        func=dm.feet_gait_gated,
        weight=0.5,
        params={"period": 0.8, "offset": [0.0, 0.5], "threshold": 0.55, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
    )
    feet_clearance = RewTerm(
        func=dm.feet_clearance_terrain, weight=1.0, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET), "target_height": 0.10}
    )
    feet_flat = RewTerm(
        func=dm.feet_flat_contact,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET), "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET), "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
    )
    feet_stumble = RewTerm(func=dm.feet_stumble, weight=-1.0, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    feet_too_near = RewTerm(func=mdp.feet_too_near, weight=-1.0, params={"threshold": 0.15, "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])},
    )
    # 平滑 / 能耗
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    # 相对脚下地形 (下楼梯的坑底本身就低于 0, 不能用绝对高度)
    pelvis_low = DoneTerm(func=dm.pelvis_below_terrain, params={"minimum_height": 0.35})


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class DepthTeacherEnvCfg(ManagerBasedRLEnvCfg):
    scene: DepthSceneCfg = DepthSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: TeacherObsCfg = TeacherObsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        for s in ["height_scanner", "left_foot_scanner", "right_foot_scanner"]:
            getattr(self.scene, s).update_period = self.decimation * self.sim.dt
        self.scene.terrain.terrain_generator.curriculum = True
        if V8:
            _apply_v8(self)
        _il = os.environ.get("G1_INIT_LEVEL")  # 续训时地形课程从这一级起步 (否则每次续训要 ~400 轮从 2 级爬回 5.5 级)
        if _il:
            self.scene.terrain.max_init_terrain_level = int(_il)
        _ud = os.environ.get("G1_USD_DIR")  # 根分区满时把 URDF→USD 缓存放到别的盘 (每个进程一个目录, 避免并发写冲突)
        if _ud:
            self.scene.robot.spawn.usd_dir = os.path.join(_ud, f"rank{os.environ.get('LOCAL_RANK', '0')}_{os.getpid()}")


def _apply_v8(cfg):
    ev = cfg.events
    ev.push_robot.interval_range_s = (4.0, 8.0)
    ev.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (-0.6, 0.6)}
    ev.add_base_mass.params["mass_distribution_params"] = (-1.0, 6.0)  # 背 5kg 以内
    ev.base_com.params["com_range"] = {"x": (-0.08, 0.04), "y": (-0.03, 0.03), "z": (-0.03, 0.10)}  # 背包: 重心偏后偏上
    ev.actuator_gains.params["stiffness_distribution_params"] = (0.85, 1.15)
    ev.actuator_gains.params["damping_distribution_params"] = (0.85, 1.15)
    rw = cfg.rewards
    rw.heading_align.weight = 0.2  # 0.5 时策略学会"比指令转得快" (wz 0.5 → 实测 0.96)
    rw.track_lin_vel_fine = RewTerm(func=dm.track_lin_vel_body_exp, weight=1.0, params={"std": 0.25})
    rw.track_ang_vel_fine = RewTerm(func=dm.track_ang_vel_z_fine, weight=0.75, params={"std": 0.25})
    # v8b: 0.25 的容差对 0.1m/s 级别的横向漂移几乎没有梯度 (MuJoCo 里老师 14s 横漂 0.8-1.7m) → 再加 0.1 容差的紧跟踪
    rw.track_lin_vel_tight = RewTerm(func=dm.track_lin_vel_body_exp, weight=1.0, params={"std": 0.1})
    rw.track_ang_vel_tight = RewTerm(func=dm.track_ang_vel_z_fine, weight=0.5, params={"std": 0.1})
    if os.environ.get("G1_V8C", "0") == "1":
        rw.track_ang_vel_tight.weight = 1.0
        rw.narrow_heading = RewTerm(func=dm.narrow_heading_err_sq, weight=-1.0, params={"max_err": 1.0})
        rw.narrow_offline = RewTerm(func=dm.narrow_offline, weight=-3.0, params={"free": 0.15, "max_dev": 0.8})
        rw.stand_still_base = RewTerm(func=dm.stand_still_base, weight=float(os.environ.get("G1_SSB_W", "-2.0")))
    if os.environ.get("G1_V8F", "0") == "1":
        rw.spin_progress = RewTerm(func=dm.spin_progress, weight=4.0 if os.environ.get("G1_V8G", "0") == "1" else 1.5)
        if os.environ.get("G1_V8G", "0") == "1":
            rw.slow_lin_progress = RewTerm(func=dm.slow_lin_progress, weight=1.5)
    if os.environ.get("G1_V8H", "0") == "1":
        rw.spin_gait = RewTerm(
            func=dm.spin_gait,
            weight=1.5,
            params={"period": 0.8, "offset": [0.0, 0.5], "threshold": 0.55, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
        )
    if os.environ.get("G1_V8I", "0") == "1":
        rw.track_lin_l1 = RewTerm(func=dm.track_lin_l1, weight=float(os.environ.get("G1_L1_W", "-1.0")))
    if os.environ.get("G1_V8Q", "0") == "1":  # 支撑脚跨台阶边沿惩罚 (脚跟/中/尖三射线)
        for side in ("left", "right"):
            setattr(cfg.scene, f"{side}_foot_edge", RayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + f"{side}_ankle_roll_link",
                offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 0.5)),
                ray_alignment="yaw",
                pattern_cfg=patterns.GridPatternCfg(resolution=0.085, size=[0.17, 0.0]),
                mesh_prim_paths=["/World/ground"],
                debug_vis=False,
                update_period=cfg.decimation * cfg.sim.dt,
            ))
        rw.foot_edge = RewTerm(func=dm.foot_edge, weight=float(os.environ.get("G1_EDGE_W", "-3.0")),
                               params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "threshold": 0.03})
    rw.stand_still = RewTerm(
        func=dm.stand_still_motion,
        weight=float(os.environ.get("G1_SSM_W", "-1.0")),
        params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET),
                "leg_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_.*", ".*_ankle_.*"])},
    )
    if os.environ.get("G1_V8F", "0") == "1" and "G1_SSM_W" not in os.environ:
        rw.stand_still.weight = -2.0
    if "G1_SSS_W" in os.environ:  # v8x: 楼梯急停专用静止惩罚
        rw.stair_stop_still = RewTerm(func=dm.stair_stop_still, weight=float(os.environ["G1_SSS_W"]),
                                      params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
    rw.stand_contact = RewTerm(func=dm.stand_still_contact, weight=0.5, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})


# -------------------------------------------------------------------------------------- 蒸馏环境
@configclass
class StudentObsCfg(ObsGroup):
    """学生: 只用当前帧本体感受 (历史交给 GRU) + D435 深度图。"""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action = ObsTerm(func=mdp.last_action)
    gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
    depth = ObsTerm(func=dm.depth_image, params={"noise": True})  # 必须放最后, 蒸馏脚本按此切分

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class ScanTargetCfg(ObsGroup):
    """辅助监督: 无噪声高度扫描 (学生需要重建它)。"""

    height_scan = ObsTerm(func=dm.height_scan_rel)
    # 远视距高度图 (x∈[1.0,2.2], y∈[-0.3,0.3], 13×7=91): 只用于学生辅助重建 + 地形限速 (提前约 1s 看到楼梯)
    lookahead = ObsTerm(func=dm.height_scan_rel, params={"sensor_name": "lookahead_scanner"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class DistillObsCfg(TeacherObsCfg):
    student: StudentObsCfg = StudentObsCfg()
    scan_target: ScanTargetCfg = ScanTargetCfg()


@configclass
class DepthDistillEnvCfg(DepthTeacherEnvCfg):
    observations: DistillObsCfg = DistillObsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.lookahead_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(1.6, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.2, 0.6]),
            mesh_prim_paths=["/World/ground"],
            update_period=self.decimation * self.sim.dt,
            debug_vis=False,
        )
        p = dm.DepthParams
        hfov = math.radians(87.0)
        self.scene.depth_camera = RayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            offset=RayCasterCameraCfg.OffsetCfg(pos=D435_POS, rot=D435_ROT, convention="world"),
            pattern_cfg=patterns.PinholeCameraPatternCfg(
                focal_length=10.0, horizontal_aperture=20.0 * math.tan(hfov / 2), width=p.width, height=p.height
            ),
            data_types=["distance_to_image_plane"],
            depth_clipping_behavior="zero",
            max_distance=p.far + 0.5,
            mesh_prim_paths=["/World/ground"],
            update_period=0.04,  # 25Hz, 每 2 个策略步换一帧
            debug_vis=False,
        )


@configclass
class DepthPlayEnvCfg(DepthDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 6
