import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# Q-learning for Taxi environment

env = gym.make('Taxi-v3', render_mode='ansi')
env.reset()

# Q-values inicialization
Q = np.zeros([env.observation_space.n, env.action_space.n])
gamma = 0.999

# You can change these values to see how they affect the results
lr=0.01
epsilon = 0.2

G = 0
print('Training...')

for episode in range(1, 10001):

    # TODO: Implement the Q-learning algorithm that decides actions using the epsilon-greedy policy
    state, _ = env.reset()
    done = False
    while not done:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()  # Explore
        else:
            action = np.argmax(Q[state])  # Exploit

        next_state, reward, done, _, _ = env.step(action)

        # Update Q-value using the Q-learning formula
        best_next_action = np.argmax(Q[next_state])
        td_target = reward + gamma * Q[next_state][best_next_action]
        td_delta = td_target - Q[state][action] 
        Q[state][action] += lr * td_delta

        state = next_state
        G += reward
    
    # End TODO

    # Every 500 episodes, print the average collected reward during training (stored in variable G)
    if episode % 500 == 0:
        print('Episode {} Total Reward: {}'.format(episode,G/500), 'Epsilon =', epsilon, 'lr =', lr)
        G=0

print('End training...')
env.close()

# Test in human mode
env_test = gym.make('Taxi-v3', render_mode='human')
print('Testing the policy...')

G=0
max_steps = 100
for i in range(3):
    print("Episode:", i)
    state, _ = env_test.reset()
    done = False
    steps = 0
    while not done and steps < max_steps:
        action = np.argmax(Q[state])
        state, reward, done, _, _ = env_test.step(action)
        env_test.render()
        G += reward
print('Average reward of the policy while testing:', G/3)

env_test.close()

