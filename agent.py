from pickletools import optimize

import torch
import torch.nn as nn
import torch.optim as optim
import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml 
import os 
import argparse
import random



if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent:
    def __init__(self, params_set):
        self.params_set = params_set

        with open("parameters.yaml", "r") as f:
            all_params_set = yaml.safe_load(f)
            params = all_params_set[params_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None  # Initialize the optimizer as None, will be set after creating the DQN model

        self.LOG_FILE= os.path.join(RUNS_DIR, f"{self.params_set}.log")  # Log file for the current run 
        self.Model_FILE= os.path.join(RUNS_DIR, f"{self.params_set}.pt")

    def run(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states = env.observation_space.shape[0]  # i/p dim
        num_actions = env.action_space.n  # o/p dim

        policy_dqn = DQN(num_states, num_actions).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon=self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            #copy the wieghts of policy_dqn to target_dqn
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps=0

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)  # Set the optimizer after creating the DQN model

            best_rewards=float('-inf')  # Initialize best rewards to negative infinity
        else:
            #best policy load
            policy_dqn.load_state_dict(torch.load(self.Model_FILE))  # Load the model for testing
            policy_dqn.eval()  # Set the model to evaluation mode   



        for episode in itertools.count():
            state, _ = env.reset()
            state=torch.tensor(state, dtype=torch.float32).to(device)  # Convert state to tensor and move to device


            episode_reward = 0
            terminated = False 

            while (not terminated and episode_reward < self.reward_threshold):
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()  #explore
                    action=torch.tensor(action, dtype=torch.long).to(device) 
                else:
                    with torch.no_grad():
                      action=policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()   #exploit
                


                # Processing: terminated => done
                next_state, reward, terminated, _, _ = env.step(action.item())
                episode_reward += reward


                #create tensor for next_state and move to device    
                reward=torch.tensor(reward, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
                next_state=torch.tensor(next_state, dtype=torch.float32).to(device)  # Convert next_state to tensor and move to device
                

                if is_training:
                    # Store the experience in replay memory
                    memory.append((state, action, next_state, reward, terminated))
                    steps += 1



                state = next_state
                

            print(f"Episode: {episode+1}, Total Reward: {episode_reward} & epsilon: {epsilon}  ")

            

            if is_training:
                #epsilon decay
                epsilon=max(epsilon*self.epsilon_decay,self.epsilon_min) 

                if episode_reward > best_rewards:
                    log_msg=f"best rewards = {episode_reward}  for episode ={episode+1} \n  "
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n") 

                torch.save(policy_dqn.state_dict(), self.Model_FILE)  # Save the model after each episode   
                best_rewards =  episode_reward  # Update best rewards if current episode rewards are higher        


            if is_training and len(memory) >= self.mini_batch_size:
                #get sample
                mini_batch = memory.sample(self.mini_batch_size)

                self.optimize(mini_batch, policy_dqn, target_dqn)

                #sync the network
                if steps>self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps=0



            # env.close() =>manually close the env  

    def optimize(self, mini_batch, policy_dqn, target_dqn):  
        #get experience =>batch train
        states, actions, next_states, rewards, terminations = zip(*mini_batch)       
        states = torch.stack(states)
        actions = torch.stack(actions)  
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations, dtype=torch.float32).to(device)  # Convert to tensor and move to device

        #compute target Q-values -if terminations=true =>zero
        with torch.no_grad():
            target_q = rewards + self.gamma * (1 - terminations) * target_dqn(next_states).max(dim=1)[0]

        #compute y_pred i.e Q-value from current policy
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()   

        #compute loss
        loss=self.loss_fn(current_q, target_q)

        #optimize model
        self.optimizer.zero_grad()
        loss.backward()  
        self.optimizer.step()   

if __name__ == "__main__":
    #parse command line inputs
    parser=argparse.ArgumentParser(description="Train or test the DQN agent on Flappy Bird")
    parser.add_argument('hyperparameters',help='')
    parser.add_argument('--train',action='store_true',help='Train the agent')
    args=parser.parse_args()

    dql=Agent(params_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True) 
    else:
        dql.run(is_training=False,render=True)     


            

    

