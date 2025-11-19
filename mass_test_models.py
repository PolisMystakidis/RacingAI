import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import gym
import gym_deepracer
from stable_baselines3.ppo import PPO
import torch
print("GPU available : ",torch.cuda.is_available())
from Utils import SaveOnBestTrainingRewardCallback , eval

model_names =[f"ppo_all_maps_disc_f_reward_ent01_lr00001_best_model"]

for model_name in model_names:
    curpath = os.path.abspath(os.curdir)
    test_log_file = curpath+f"{model_name}"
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
