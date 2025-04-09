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
from pyvirtualdisplay import Display

import os
import argparse
import sys
import h5py

import robotic as ry

TRAIN_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TRAIN_EVAL_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")

sys.path.append(EXPERIMENT_DIR)
from utils.shapenet import ShapenetSceneBuilder
from utils.grasp_planner import GraspPlanner
from utils.utils import *
from dataclasses import dataclass
from utils.summary import Summary
from utils.summary import ExperimentLog
from utils.simulator import Simulator


def train_eval(MODEL:str , MODEL_CKPT: str, epoch:int = 0):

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
   
    print(ry.compiled())
    
    
    if model_object:
        model = model_object(ckpt_dir=MODEL_CKPT)
        
    builder = ShapenetSceneBuilder(DATA_PATH, SHAPENET_CONFIG)
    summary = Summary(CONFIG['EXPERIMENT']['log_dir'], MODEL, MODEL_CKPT)

    C = ry.Config()
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)
    builder.initialize_workspace(C,bot, VISUALIZE_VIEW=False)
    del bot 
    del C
    for i, OBJECTS in enumerate([SCENES['evaluation'], SCENES['primitive_evaluation']]):
        for name, object in OBJECTS.items():
            experiment_log = ExperimentLog()

            C = ry.Config()
            planner = GraspPlanner(C,CONFIG, log=experiment_log, MODEL=MODEL) 

            C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
            bot = ry.BotOp(C, useRealRobot=False)
            bot.sync(C, 2)


            object_idx = object["idx"]
            object_scale = object["scale"]
            object_rotation = object["rotation"]

            if i==1:
                object_dimensions= object["dimensions"]
                object_mass = object["mass"]
                builder.place_primitive_object(object_idx, object_dimensions, object_rotation, object_mass)
                frame = builder.add_primitive_objects_to_scene(C)
            else:
                builder.place_object(object_idx, object_scale, object_rotation)
                frame = builder.add_objects_to_scene(C)

            builder.render_scene()
            scene_data= builder.log_scene_details(OBJECTS)
            experiment_log.log_scene_data(scene_data)
            builder.delete_scene()

            C.view(not RUN_HEADLESS)
            bot = ry.BotOp(C, useRealRobot=False)
            bot.sync(C, 2)

            if VISUALIZE_VIEW and not RUN_HEADLESS:
                C.view(True)
            
            image, depth, points = bot.getImageDepthPcl("topCamera")
            boundary_points = remove_boundary_points(points)
            pcloud= convert_to_set(points)
            C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])

            if VISUALIZE_VIEW and not RUN_HEADLESS:
                C.view(True)
            
            for i in range(3):
                grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)
                experiment_log.log_inference_count()
                #np.savez('grasps.npz', grasps=grasps)
                # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
                if VISUALIZE_BEST and not RUN_HEADLESS:
                    o3d_visualize(grasps[0], pcl)
                if len(grasps)==0:
                    print("No grasps found")
                    continue
                
                path, back_path = planner.plan(C,grasps, boundary_points=boundary_points, VIEW=not RUN_HEADLESS)
                if path is None and back_path is None:
                    print('running inference again')    
                    continue
                if SIM:
                    sim = Simulator(C, engine=ry.SimulationEngine.physx, verbose=0)
                    sim.run_trajectory(path, n_steps=3, real_time=False)
                    sim.run_gripper( n_steps=3)
                    sim.run_trajectory(back_path, n_steps=3, real_time=False)
                else:
                    planner.execute_pick(C, bot, path, back_path)
                    planner.evaluate_train_eval_grasp(C,frame)
                    planner.execute_drop(C, bot)
                time.sleep(2)
                break
            summary.add_experiment(experiment_log, experiment_name=name)
            del bot
            del C 
            time.sleep(2)
    print(summary.get_scene_objects_report())
    # Create a unique timestamp for the experiment name
    
    success_rate, object_grasp_ratio = summary.get_train_eval_metrics()
    file_name = f"experiment_{epoch}.pkl"
    # Create a directory for experiment results in the MODEL_CKPT path
    ckpt_dir = os.path.dirname(MODEL_CKPT)
    results_dir = os.path.join(ckpt_dir, "train_eval_results")

    # Create the directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)

    # Save the experiment file to the results directory
    file_path = os.path.join(results_dir, file_name)
    summary.pickle_save(file_path)
    print(f"Saved experiment results to {file_path}")
    
    return success_rate, object_grasp_ratio



def virtual_train_eval(MODEL:str , MODEL_CKPT: str, epoch:int = 0):
    
    with Display(visible=0, size=(1024, 768)):
        success_rate, object_grasp_ratio = train_eval(MODEL, MODEL_CKPT)
    return success_rate, object_grasp_ratio

if __name__ == "__main__":
   
    MODEL = 'GSNet'
    MODEL_CKPT = '/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar'
    print(virtual_train_eval(MODEL, MODEL_CKPT))

   
    