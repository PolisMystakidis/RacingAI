import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import gym
import gym_deepracer
# import time
# import numpy as np
#
# from torch import nn , reshape
from stable_baselines3.ppo import PPO
# from stable_baselines3.common.monitor import Monitor
# from stable_baselines3.common.results_plotter import load_results ,ts2xy
# from stable_baselines3.common.torch_layers import NatureCNN
# from matplotlib import pyplot as plt
import torch
print("GPU available : ",torch.cuda.is_available())
# from stable_baselines3.common.callbacks import BaseCallback
# from deepracer_env.Utils import reward_f , dist_reward , speed_reward_f , speed_dist_reward
from Utils import SaveOnBestTrainingRewardCallback , eval
# from gym import spaces

#f"speed_test_for_all_maps/ppo_{space}_speed_f_reward_ent01_lr00001_track{train_map_n}_best_model"


model_names =[#f"test_for_all_maps\ppo_disc_f_reward_ent01_lr00001_track2_best_model",
              #f"test_for_all_maps\ppo_disc_f_reward_ent01_lr00001_track4_best_model",
              #f"test_for_all_maps\ppo_disc_f_reward_ent01_lr00001_track5_best_model",
              #f"test_for_all_maps\ppo_disc_dist_reward_ent01_lr00001_track1_best_model",
              #f"test_for_all_maps\ppo_disc_dist_reward_ent01_lr00001_track2_best_model",
              #f"test_for_all_maps\ppo_disc_dist_reward_ent01_lr00001_track4_best_model",
              #f"test_for_all_maps\ppo_disc_dist_reward_ent01_lr00001_track5_best_model",
              #f"test_for_all_maps\ppo_cont_dist_reward_ent001_lr00001_track1_best_model",
              #f"test_for_all_maps\ppo_cont_dist_reward_ent001_lr00001_track2_best_model",
              # f"test_for_all_maps\ppo_cont_dist_reward_ent001_lr00001_track4_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_f_reward_ent01_lr00001_track2_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_f_reward_ent01_lr00001_track3_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_f_reward_ent01_lr00001_track4_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_dist_reward_ent01_lr00001_track1_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_dist_reward_ent01_lr00001_track2_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_dist_reward_ent01_lr00001_track3_best_model",
              #f"speed_test_for_all_maps\ppo_disc_speed_dist_reward_ent01_lr00001_track4_best_model",
              #f"speed_test_for_all_maps\ppo_cont_speed_f_reward_ent01_lr00001_track2_best_model",
              #f"speed_test_for_all_maps\ppo_cont_speed_f_reward_ent01_lr00001_track4_best_model",
              #f"speed_test_for_all_maps\ppo_cont_speed_f_reward_ent01_lr00001_track5_best_model",
              #f"speed_test_for_all_maps\ppo_cont_speed_dist_reward_ent01_lr00001_track2_best_model",
              #f"speed_test_for_all_maps\ppo_cont_speed_dist_reward_ent01_lr00001_track5_best_model",
              f"train_for_all_maps\ppo_all_maps_disc_f_reward_ent01_lr00001_best_model",
              #f"train_for_all_maps\ppo_all_maps_disc_dist_reward_ent01_lr00001_best_model",
              #f"train_for_all_maps\ppo_all_maps_cont_f_reward_ent01_lr00001_best_model",
              #f"train_for_all_maps\ppo_all_maps_cont_dist_reward_ent01_lr00001_best_model",
              #f"speed_train_for_all_maps\ppo_all_maps_disc_speed_f_reward_ent01_lr00001_best_model",
              #f"speed_train_for_all_maps\ppo_all_maps_disc_speed_dist_reward_ent01_lr00001_best_model",
              #f"speed_train_for_all_maps\ppo_all_maps_cont_speed_f_reward_ent01_lr00001_best_model",
              #f"speed_train_for_all_maps\ppo_all_maps_cont_speed_dist_reward_ent01_lr00001_best_model"
                ]

for model_name in model_names:
    curpath = os.path.abspath(os.curdir)
    test_log_file = curpath+f"\mass_test_models_results\{model_name}"
    best_model = PPO.load(model_name)
    if "cont" in model_name:
        space = 'cont'
    else:
        space = 'disc'

    for test_map_n in [1, 2, 3, 4, 5]:
        print()
        print("Model: "+model_name)
        print("Best model Validation for map : ", test_map_n)
        with open(test_log_file, 'a') as file:
            file.write("Best model Validation for map : " + str(test_map_n) + "\n")
        eval(best_model, action_space=space, n_ep=100, random_car_location=True, track_n=test_map_n,
             test_logs_file=test_log_file)