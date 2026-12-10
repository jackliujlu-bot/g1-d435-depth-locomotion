import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Depth-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.depth_env_cfg:DepthTeacherEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.depth_env_cfg:DepthPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Depth-Distill",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.depth_env_cfg:DepthDistillEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.depth_env_cfg:DepthPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:TeacherPPORunnerCfg",
    },
)
