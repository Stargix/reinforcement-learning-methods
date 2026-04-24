import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from ActorCriticNetworks import ActorNetwork, CriticNetwork, copy_target, soft_update
from ReplayBuffer import ReplayBuffer
from helper import video_agent
import numpy as np
from Noise import OrnsteinUhlenbeckActionNoise
from gymnasium.wrappers import RecordVideo

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class TD3:
    """Twin Delayed Deep Deterministic Policy Gradient (TD3)."""

    def __init__(
        self, env, replay_size=1000000, batch_size=64, gamma=0.99,
        policy_noise=0.2, noise_clip=0.5, policy_freq=2
    ):
        self.env = env
        self.obs_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]

        self.replay_buffer = ReplayBuffer(replay_size)
        self.batch_size = batch_size
        self.gamma = gamma

        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.total_it = 0

        # -------- Networks --------
        self.Actor = ActorNetwork(self.obs_dim, self.act_dim).to(device)
        self.Target_Actor = ActorNetwork(self.obs_dim, self.act_dim).to(device)
        copy_target(self.Target_Actor, self.Actor)

        self.Critic1 = CriticNetwork(self.obs_dim, self.act_dim).to(device)
        self.Critic2 = CriticNetwork(self.obs_dim, self.act_dim).to(device)
        self.Target_Critic1 = CriticNetwork(self.obs_dim, self.act_dim).to(device)
        self.Target_Critic2 = CriticNetwork(self.obs_dim, self.act_dim).to(device)
        copy_target(self.Target_Critic1, self.Critic1)
        copy_target(self.Target_Critic2, self.Critic2)

        # -------- Optimizers --------
        self.optim_actor = optim.Adam(self.Actor.parameters(), lr=3e-4)
        self.optim_critic1 = optim.Adam(self.Critic1.parameters(), lr=3e-4)
        self.optim_critic2 = optim.Adam(self.Critic2.parameters(), lr=3e-4)


    def learn(self, timesteps):
        """Run TD3 training loop."""
        obs, _ = self.env.reset()

        all_rewards = []
        episode_rewards = []
        all_rewards_eval = []

        noise = OrnsteinUhlenbeckActionNoise(mu=np.zeros(self.act_dim))

        for timestep in range(1, timesteps + 1):

            # Select action
            action = self.choose_action(obs)
            action = np.clip(action + noise.sample(), -1, 1)

            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            self.replay_buffer.put(obs, action, reward, next_obs, terminated, truncated)

            obs = next_obs
            episode_rewards.append(reward)

            # ---------------- EPISODE END ----------------
            if terminated or truncated:
                eval_reward = self.eval_episodes()
                all_rewards_eval.append(eval_reward)

                print(
                    "\rTimestep:", timestep, "/", timesteps,
                    " Episode reward:", np.round(eval_reward),
                    "Episode:", len(all_rewards),
                    "Mean R", np.mean(all_rewards_eval[-100:]),
                    end=""
                )

                all_rewards.append(sum(episode_rewards))
                obs, _ = self.env.reset()
                episode_rewards = []

            # Train when buffer is ready
            if len(self.replay_buffer) > self.batch_size:
                batch = self.replay_buffer.get(self.batch_size)
                self.update(batch)

            # Early stop (same as DDPG)
            if len(all_rewards_eval) > 10 and np.mean(all_rewards_eval[-5:]) > 220:
                break

        return all_rewards, all_rewards_eval


    def choose_action(self, s):
        state = torch.FloatTensor(s).unsqueeze(0).to(device)
        with torch.no_grad():
            action = self.Actor(state).cpu().numpy()[0]
        return action


    # ----------- TD3 UPDATE STEP -----------
    def update(self, batch):
        states, actions, rewards, next_states, terminated, truncated = batch

        states = torch.FloatTensor(states).to(device)
        actions = torch.FloatTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(next_states).to(device)

        dones_np = np.logical_or(terminated, truncated).astype(np.float32)
        dones = torch.FloatTensor(dones_np).unsqueeze(1).to(device)

        # ------- Target Q -------
        with torch.no_grad():
            next_actions = self.Target_Actor(next_states)

            noise = (
                torch.randn_like(next_actions) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)

            next_actions = (next_actions + noise).clamp(-1, 1)

            target_q1 = self.Target_Critic1(next_states, next_actions)
            target_q2 = self.Target_Critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)

            q_target = rewards + (1 - dones) * self.gamma * target_q

        # ------- Critic 1 -------
        q1 = self.Critic1(states, actions)
        critic1_loss = nn.MSELoss()(q1, q_target)

        self.optim_critic1.zero_grad()
        critic1_loss.backward()
        self.optim_critic1.step()

        # ------- Critic 2 -------
        q2 = self.Critic2(states, actions)
        critic2_loss = nn.MSELoss()(q2, q_target)

        self.optim_critic2.zero_grad()
        critic2_loss.backward()
        self.optim_critic2.step()

        # ------- Delayed actor update -------
        self.total_it += 1
        if self.total_it % self.policy_freq == 0:
            actor_actions = self.Actor(states)
            actor_loss = -self.Critic1(states, actor_actions).mean()

            self.optim_actor.zero_grad()
            actor_loss.backward()
            self.optim_actor.step()

            soft_update(self.Target_Actor, self.Actor, tau=0.005)
            soft_update(self.Target_Critic1, self.Critic1, tau=0.005)
            soft_update(self.Target_Critic2, self.Critic2, tau=0.005)


    # ----------- EVALUATION -----------
    def eval_episodes(self, n=3):
        total = []
        for _ in range(n):
            obs, _ = self.env.reset()
            ep_r = 0
            while True:
                action = self.choose_action(obs)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                ep_r += reward
                if terminated or truncated:
                    break
            total.append(ep_r)
        return np.mean(total)


    def save_models(self, path):
        torch.save(self.Actor.state_dict(), path + "_actor.pth")
        torch.save(self.Critic1.state_dict(), path + "_critic1.pth")
        torch.save(self.Critic2.state_dict(), path + "_critic2.pth")


# ================================================================
#                           MAIN SCRIPT
# ================================================================
if __name__ == "__main__":
    env = gym.make("LunarLander-v3", continuous=True, render_mode="rgb_array")

    td3 = TD3(env, replay_size=1000000, batch_size=64, gamma=0.99)

    td3.learn(500000)
    td3.save_models("td3_lunarlander")

    env = RecordVideo(
        gym.make("LunarLander-v3", continuous=True, render_mode="rgb_array"),
        "video_td3",
        episode_trigger=lambda x: True,
        fps=30,
    )

    video_agent(env, td3, n_episodes=5)
    env.close()
