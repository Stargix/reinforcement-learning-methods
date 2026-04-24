# Reinforcement Learning Methods

This repository contains coursework and implementations for:

- Discrete model-free reinforcement learning methods
- Off-policy actor-critic methods for continuous control

## Repository Structure

- Discrete Model-free methods/
  - Grid.py: custom grid environment (RussellGrid)
  - MonteCarlo.py: Monte Carlo control/evaluation workflow
  - Q-learning.py: Q-learning on RussellGrid
  - Q-learning_taxi.py: Q-learning variant for Taxi environment
  - Sarsa.py: SARSA implementation
  - utils.py: helper utilities (for example, policy printing)
  - Discrete Model-free methods report.pdf

- Off-policy Actor-Critic methods/
  - ActorCriticNetworks.py: actor/critic network definitions and target updates
  - ReplayBuffer.py: replay memory for off-policy learning
  - Noise.py: exploration noise processes (Gaussian/OU)
  - DDPG.py: Deep Deterministic Policy Gradient implementation
  - TD3.py: Twin Delayed DDPG implementation
  - helper.py: plotting/video helpers
  - RunDDPG_Colab.ipynb and RunTd3_Colab.ipynb: notebook runners
  - plots/: learning curves
  - video_ddpg/ and video_td3/: saved evaluation episodes
  - Off-policy Actor-Critic methods report.pdf

## Implemented Algorithms

### Discrete Environments

- Monte Carlo
- SARSA
- Q-learning

### Continuous Control (LunarLander-v3 Continuous)

- DDPG
- TD3
- Replay buffer training with target networks and soft updates

## Suggested Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install gymnasium torch numpy matplotlib
```

Depending on your execution path, you may also need:

- movie/video extras for Gymnasium recording
- notebook dependencies (if running Colab-style notebooks locally)

## How to Run

### Discrete methods

Run scripts directly from the corresponding folder:

```bash
python "Discrete Model-free methods/Q-learning.py"
python "Discrete Model-free methods/Sarsa.py"
python "Discrete Model-free methods/MonteCarlo.py"
```

### Actor-Critic methods

```bash
python "Off-policy Actor-Critic methods/DDPG.py"
python "Off-policy Actor-Critic methods/TD3.py"
```

Or open:

- Off-policy Actor-Critic methods/RunDDPG_Colab.ipynb
- Off-policy Actor-Critic methods/RunTd3_Colab.ipynb

## Outputs Included

- Learning curve plots under Off-policy Actor-Critic methods/plots/
- Recorded agent videos under Off-policy Actor-Critic methods/video_ddpg/ and Off-policy Actor-Critic methods/video_td3/
- Report PDFs for both RL blocks

## Notes

- Some scripts are educational implementations and include TODO comments already completed in code.
- Paths include spaces; quote them when using shell commands.
