from gymnasium.envs.registration import register


def register_envs():
    # No max_episode_steps: SectorEnv truncates itself on simulated time
    # (episode_time_limit), so the episode budget is independent of action_frequency.
    register(
        id="SectorEnv-v0",
        entry_point="bluesky_gym.envs.sector_env:SectorEnv",
    )
