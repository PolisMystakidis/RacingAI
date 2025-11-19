import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import gym
import gym_deepracer
import time
import numpy as np

from torch import nn , reshape
from stable_baselines3.ppo import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results ,ts2xy
from stable_baselines3.common.torch_layers import NatureCNN
from matplotlib import pyplot as plt
import torch
print("GPU available : ",torch.cuda.is_available())
from stable_baselines3.common.callbacks import BaseCallback
from deepracer_env.Utils import reward_f , dist_reward , speed_reward_f , speed_dist_reward
from Utils import SaveOnBestTrainingRewardCallback , eval
from gym import spaces

height,width,channels = 128 , 128 , 3

for space in ['disc','cont']:
    for train_map_n in [1,2,3,4,5]:
        if space=='cont':
            env =  gym.make('deepracer-v0')   # starts as 1000x600
        elif space == 'disc':
            env =  gym.make('deepracerDiscrete-v0')
        env.change_track(train_map_n)

        log_dir = os.curdir+f"/training_logs/speed_test_for_all_maps/ppo_{space}_speed_f_reward_ent01_lr00001_track{train_map_n}/"
        test_log_file = os.curdir + f"/test_logs/ppo_{space}_speed_f_reward_ent01_lr00001_track{train_map_n}"
        best_model_filename = f"speed_test_for_all_maps/ppo_{space}_speed_f_reward_ent01_lr00001_track{train_map_n}_best_model"
        end_model_filename = f"speed_test_for_all_maps/ppo_{space}_speed_f_reward_ent01_lr00001_track{train_map_n}_end_model"

        #os.makedirs(log_dir, exist_ok=False)
        env = Monitor(env,log_dir)

        env.update_reward_func(speed_reward_f)#lambda x:speed_dist_reward(x,env.max_distance_from_center))
        env.set_max_ep_steps(2000)
        env.update_random_settings({'car_rand_loc':True})

        env.resize(height,width) # resize to 128x128 for learning
        #print("Obs space :",env.observation_space.shape)


        state = env.reset()
        total_training = 1000000
        model = PPO(env=env,policy="CnnPolicy",batch_size=64,n_steps=30,n_epochs=10,ent_coef=0.1,device="cuda",gamma=0.999,learning_rate=0.0001)
        #print(model.policy)

        #Training
        callback = SaveOnBestTrainingRewardCallback(check_freq=1000, log_dir=log_dir , best_model_file_name= best_model_filename, total_training=total_training,env=env,reset_env=False)
        t = time.time()
        model.learn(total_timesteps=total_training,callback=callback)
        model.save(end_model_filename)
        print("Dt : ",time.time()-t)

        #Validation
        env.set_max_ep_steps(np.inf)

        print(f"---- Map : {train_map_n} Space : {space}----")
        end_model = PPO.load(end_model_filename)

        for test_map_n in [1,2,3,4,5]:
            print()
            print("End model Validation for map : ",test_map_n)
            with open(test_log_file, 'a') as file:
                file.write("End model Validation for map : "+str(test_map_n)+"\n")
            eval(end_model,action_space=space,n_ep=100,random_car_location=True,track_n=test_map_n,test_logs_file = test_log_file)

        best_model = PPO.load(best_model_filename)
        for test_map_n in [1,2,3,4,5]:
            print()
            print("Best model Validation for map : ",test_map_n)
            with open(test_log_file, 'a') as file:
                file.write("Best model Validation for map : "+str(test_map_n)+"\n")
            eval(best_model,action_space=space,n_ep=100,random_car_location=True,track_n=test_map_n,test_logs_file = test_log_file)