import yaml
import zmq
import pickle
import numpy as np
import os
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import argparse
from pathlib import Path
import sys
import importlib.util
import torch
import time
import gc
import torch
import os
import argparse
import sys
import h5py
from functools import partial
import robotic as ry

TRAIN_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TRAIN_EVAL_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# sys.path.append(os.path.join(BASE_DIR))
# sys.path.append(EXPERIMENT_DIR)
if os.path.join(BASE_DIR) not in sys.path:
    sys.path.append(os.path.join(os.path.dirname(BASE_DIR)))
    sys.path.append(os.path.join(BASE_DIR))
if EXPERIMENT_DIR not in sys.path:
    sys.path.append(EXPERIMENT_DIR)
# print(sys.path)
from thesis_experiments.utils.shapenet import ShapenetSceneBuilder
from thesis_experiments.utils.grasp_planner import GraspPlanner
from thesis_experiments.utils.utils import *
from dataclasses import dataclass
from thesis_experiments.utils.summary import Summary
from thesis_experiments.utils.summary import ExperimentLog
from thesis_experiments.utils.simulator import Simulator

os.environ["PYOPENGL_PLATFORM"] = "egl"
def train_eval(MODEL:str , MODEL_CKPT: str, epoch:int = 0, CONFIG_FILE: str = None, NAME: str = None):
    print('-'*50)
    print(f'{"-"*10} EVALUATING {MODEL} AT CHECKPOINT  {os.path.basename(MODEL_CKPT)} AT EPOCH {epoch}{"-"*10} ' )
    print('-'*50)
    CONFIG = load_config(os.path.join(TRAIN_EVAL_DIR,"train_eval_experiment.yaml"))
    SHAPENET_CONFIG = load_config(os.path.join(TRAIN_EVAL_DIR,"train_eval_scenes.yaml"))
    
    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
    TEST_SCENES = ["evaluation", "primitive_evaluation"]
    SCENES = SHAPENET_CONFIG["SCENES"]
    # OBJECTS = SHAPENET_CONFIG["SCENES"]['primitive_evaluation']
    PHYSIX = CONFIG['PHYSX']
    SIM = CONFIG['EXPERIMENT']['run_as_simulation']
    ry.params_clear()
    ry.params_add(PHYSIX)
    ry.params_print()
    SEED = CONFIG['SEED']
    model_object = None
    if MODEL == "ContactGraspNet":
        model_object = dynamic_import("ContactGraspNetInference", "contact_grasp_net_inference", MODEL_DIR)
        
    elif MODEL == "ContactFormer":
        model_object = dynamic_import("ContactFormerInference", "contact_former_inference", MODEL_DIR)
    elif MODEL == "GSNet":
        model_object = dynamic_import("GSNetInference", "gsnet_inference", MODEL_DIR)
    elif MODEL == "OriginalContactGraspNet":
        model_object = dynamic_import("ContactGraspNetInference", "tf_contact_grasp_net_inference", MODEL_DIR)
        NotImplementedError("OriginalContactGraspNet is not implemented")
   
    print(f'{ry.compiled()} Version {ry.__version__}')
    
   
    if model_object and MODEL == 'GSNet':
        model = model_object(ckpt_dir=MODEL_CKPT)
        CKPT_LOG_DIR = os.path.dirname(MODEL_CKPT)
    elif model_object and MODEL == 'ContactFormer':
        model = model_object(ckpt_dir=MODEL_CKPT, config_file=CONFIG_FILE, name= NAME)#model_object(ckpt_dir=os.path.dirname(os.path.dirname(MODEL_CKPT)))
        CKPT_LOG_DIR = MODEL_CKPT
    else:
        model = model_object(ckpt_dir=MODEL_CKPT, config_file=CONFIG_FILE)#model_object(ckpt_dir=os.path.dirname(os.path.dirname(MODEL_CKPT)))
        CKPT_LOG_DIR = MODEL_CKPT
    builder = ShapenetSceneBuilder(DATA_PATH, SHAPENET_CONFIG)
    summary = Summary( CKPT_LOG_DIR, MODEL, MODEL_CKPT)
    if CONFIG['EXPERIMENT']['calibrate_workspace'] and not SIM:
        C = ry.Config()
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)

        builder.initialize_workspace(C,bot, VISUALIZE_VIEW=False, save_workspace_coords=True)
    
        del bot 
        del C
        time.sleep(2)
    else:
        print("Loading workspace coordinates from .npy file")
        builder.initialize_workspace_offline() # requires .npy workspace coordinates
    for shape_type, OBJECTS in [('shapenet', SCENES['evaluation']), ('rai-primitives',SCENES['primitive_evaluation'])]:
        for name, object in OBJECTS.items():
            experiment_log = ExperimentLog()

            C = ry.Config()
            planner = GraspPlanner(C,CONFIG, log=experiment_log, MODEL=MODEL) 

            C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
            
            

            object_idx = object["idx"]
            object_scale = object["scale"]
            object_rotation = object["rotation"]
            

            if shape_type=='rai-primitives':
                object_dimensions= object["dimensions"]
                object_mass = object["mass"]
                builder.place_primitive_object(object_idx, object_dimensions, object_rotation, object_mass)
                frame = builder.add_primitive_objects_to_scene(C)
            elif shape_type=='shapenet':
                builder.place_object(object_idx, object_scale, object_rotation)
                frame = builder.add_objects_to_scene(C)
            else:
                raise ValueError(f"Unknown shape type: {shape_type}")
            
            builder.render_scene()
            scene_data= builder.log_scene_details(OBJECTS)
            experiment_log.log_scene_data(scene_data)
            builder.delete_scene()
            if SIM:
                sim = Simulator(C, cam_frame= C.getFrame("topCamera"), 
                                real_time_sim=CONFIG['SIMULATOR']['run_realtime_simulation'], 
                                tau=CONFIG['SIMULATOR']['tau'])
                sim.reset()
                sim.sync_objects()  
            else:
                bot = ry.BotOp(C, useRealRobot=False)
                bot.sync(C, 2)
            

            C.view(VISUALIZE_VIEW)
            
            if SIM:
                
                _, _, points = sim.get_sim_pcl()
               
                
                
            else:
                image, depth, points = bot.getImageDepthPcl("topCamera")

            boundary_points = remove_boundary_points(points)
            pcloud= convert_to_set(points)
            C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])

            C.view(VISUALIZE_VIEW)
            
            for i in range(CONFIG['EXPERIMENT']['max_inference_attempts']):
                grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)
                experiment_log.log_inference_count()
                #np.savez('grasps.npz', grasps=grasps)
                # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
                if VISUALIZE_BEST and not RUN_HEADLESS:
                    o3d_visualize(grasps[0], pcl)
                if len(grasps)==0:
                    print("No grasps found")
                    if i==CONFIG['EXPERIMENT']['max_inference_attempts']-1:
                        print("No grasps found after max attempts")
                        experiment_log.log_successful_grasps(0)
                        experiment_log.log_grasps([], [], 0)
                        continue
                    else:
                        print("No grasps found, trying again")
                        continue
                    
                
                path, back_path = planner.plan(C,grasps, boundary_points=boundary_points, VIEW=not RUN_HEADLESS)
                if path is None and back_path is None:
                    if i==CONFIG['EXPERIMENT']['max_inference_attempts']-1:
                        print("No path found after max attempts")
                        experiment_log.log_successful_grasps(0)
                        
                        continue
                    else:
                        print("No path found, trying again")
                        continue
                    
                if SIM:
                    planner.sim_execute_pick(sim,path, back_path)
                    planner.evaluate_train_eval_grasp(C,frame)
                else:
                    planner.execute_pick(C, bot, path, back_path)
                    planner.evaluate_train_eval_grasp(C,frame)
                    planner.execute_drop(C, bot)
                time.sleep(2)
                break
            summary.add_experiment(experiment_log, experiment_name=name)
            if SIM:
                sim.delete()
            else:
                del bot
            del C 
            time.sleep(2)
    print(summary.get_scene_objects_report())
    # Create a unique timestamp for the experiment name
    
    success_rate, object_grasp_ratio, avg_num_grasps = summary.get_train_eval_metrics()
    file_name = f"experiment_{epoch}.pkl"
    # Create a directory for experiment results in the MODEL_CKPT path
    if  MODEL == "GSNet":
        results_dir = os.path.join(os.path.dirname(MODEL_CKPT), "train_eval_results")
    else:
        results_dir = os.path.join(MODEL_CKPT, "train_eval_results")

    # Create the directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)
    

    # Save the experiment file to the results directory
    
    file_path = os.path.join(results_dir, file_name)
    summary.pickle_save(file_path)
    print(f" {40*'-'}")
    print(f"Saved experiment results to {file_path}")
    print(f" {40*'-'}")
    return success_rate, object_grasp_ratio, avg_num_grasps



def virtual_train_eval(MODEL: str, MODEL_CKPT: str, epoch: int = 0, CONFIG_FILE: str = None, NAME: str = None):
    # Create virtual display
    
    success_rate, object_grasp_ratio, avg_num_grasps = train_eval(MODEL, MODEL_CKPT, epoch=epoch, CONFIG_FILE=CONFIG_FILE, NAME=NAME)
    # Stop virtual display  
    
            
    return success_rate, object_grasp_ratio, avg_num_grasps

if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description='Train and evaluate a model for robotic grasping')
    # parser.add_argument('--model', type=str, default='GSNet', choices=['GSNet', 'ContactGraspNet', 'ContactFormer', 'OriginalContactGraspNet'],
    #                     help='Model to use for training and evaluation')
    # parser.add_argument('--ckpt', type=str, required=True,
    #                     help='Path to model checkpoint')
   

    # args = parser.parse_args()
    # MODEL = args.model
    # MODEL_CKPT = args.ckpt

    MODEL = 'ContactFormer' #'ContactFormer'##
    MODEL_CKPT = '/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval' #'/home/raphael/thesis/graspness_implementation/checkpoints/debug/minkuresunet_epoch01.tar' #'/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-1' #'/home/raphael/thesis/contact_former/checkpoints/ptv2-retrain(1)'#'
    NAME = 'ptv2'
    CONFIG_FILE = 'transformer_config.yaml'
    # sum = Summary.from_pickle('/home/raphael/thesis/graspness_implementation/checkpoints/retrain_1004/train_eval_results/experiment_0.pkl')
    # sum.summary()
    from pyvirtualdisplay import Display
    display = Display(visible=0, size=(1400, 900))
    display.start()
    print(train_eval(MODEL, MODEL_CKPT,CONFIG_FILE=CONFIG_FILE, NAME=NAME))
    display.stop()

   
    