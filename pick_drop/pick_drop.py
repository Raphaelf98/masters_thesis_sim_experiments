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
import time

import os
import argparse
import sys
import h5py

import robotic as ry
ry.params_add({
        'physx/angularDamping': 0.1,
        'physx/defaultFriction': 3.,  #reduce -> slip
        'physx/defaultRestitution': .7, #quit bouncy
        'physx/motorKp': 1000.,
        'physx/motorKd': 100.,
        'botsim/hyperSpeed': 1.,
        'botsim/verbose': 4})
GRASP_SHAKE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(GRASP_SHAKE_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")

sys.path.append(EXPERIMENT_DIR)
from utils.shapenet import ShapenetSceneBuilder
from utils.grasp_planner import GraspPlanner
from utils.utils import *
from dataclasses import dataclass
from utils.summary import Summary
from utils.summary import ExperimentLog
from utils.remote_client import RemoteModelClient

if __name__ == "__main__":

   

    base_path = Path(__file__).resolve().parent
    transformer_config_path = base_path / "transformer_config.yaml"
    model_file_path = base_path / "conatact_graspnet_model.py"
   
    CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"pick_drop_experiment.yaml"))
    SHAPENET_CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"pick_drop_scenes.yaml"))
    MODEL = CONFIG['MODEL']['name']
    MODEL_SPEC = CONFIG['MODEL']['spec']
    MODEL_CKPT = CONFIG['MODEL']['ckpt_dir']
    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
    OBJECTS = SHAPENET_CONFIG["SCENES"]['evaluation']
    PHYSIX = CONFIG['PHYSX']
    BOTSIM = CONFIG['BOTSIM']
    SEED = CONFIG['SEED']
    
    model_object = None
    if not CONFIG['EXPERIMENT']['run_remote_inference']:
        import torch
        if torch.cuda.is_available():
            print("CUDA is available! 🎉")
            print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Device Count: {torch.cuda.device_count()}")
            print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
            print("CUDA version:", torch.version.cuda)
        else:
            print("CUDA is not available. Please check your installation.")
        if MODEL == "ContactGraspNet":
            model_object = dynamic_import("ContactGraspNetInference", "contact_grasp_net_inference", MODEL_DIR)

        elif MODEL == "ContactFormer":
            model_object = dynamic_import("ContactFormerInference", "contact_former_inference", MODEL_DIR)

        elif MODEL == "GSNet":
            model_object = dynamic_import("GSNetInference", "gsnet_inference", MODEL_DIR)

        elif MODEL == "OriginalContactGraspNet":
            model_object = dynamic_import("ContactGraspNetInference", "tf_contact_grasp_net_inference", MODEL_DIR)

            NotImplementedError("OriginalContactGraspNet is not implemented")
        if model_object:
            model = model_object(ckpt_dir=MODEL_CKPT)
    else:
        print('running remote inference')
        inference_client = RemoteModelClient()
        
        inference_client.launch_model_server(MODEL)

    print(ry.compiled())
    builder = ShapenetSceneBuilder(DATA_PATH, SHAPENET_CONFIG)
    summary = Summary(CONFIG['EXPERIMENT']['log_dir'])

    C = ry.Config()
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)

    
    builder.initialize_workspace(C,bot=bot)
    del bot
    del C
    time.sleep(2)
    
    for name, object in OBJECTS.items():
        experiment_log = ExperimentLog(name, object)
        
        C = ry.Config()
        # ry.params_add(PHYSIX )
         #1 to see simulation display (not
        ry.params_print()
        # ry.params_add(BOTSIM)
        planner = GraspPlanner(C,CONFIG, log=experiment_log, MODEL=MODEL) 
        
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        
        object_idx = object["idx"]
        object_scale = object["scale"]
        object_rotation = object["rotation"]
        
        builder.place_object(object_idx, object_scale, object_rotation)
        builder.render_scene()
        frame = builder.add_objects_to_scene(C)
        # builder.log_scene_details()
        builder.delete_scene()
     
        
        for i in range(CONFIG['EXPERIMENT']['max_num_picks']):
            C.view(not RUN_HEADLESS)
            bot = ry.BotOp(C, useRealRobot=False)
            bot.sync(C, 2)
            if VISUALIZE_VIEW and not RUN_HEADLESS:
                C.view(True)
            else:
                C.view(False)
            image, depth, points = bot.getImageDepthPcl("topCamera")
            boundary_points = remove_boundary_points(points)
            pcloud= convert_to_set(points)
            C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
            
            if VISUALIZE_VIEW and not RUN_HEADLESS:
                C.view(True)
            else:
                C.view(False)
            path, back_path = None, None
            for _ in range(CONFIG['EXPERIMENT']['max_inference_attempts']):
                if CONFIG['EXPERIMENT']['run_remote_inference']:
                    print('running remote inference')
                    grasps, pcl = inference_client.request_inference(MODEL, pcloud)
                else: 
                    grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)

                experiment_log.log_inference_count()
                #np.savez('grasps.npz', grasps=grasps)
                # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
                if VISUALIZE_BEST and not RUN_HEADLESS:
                    o3d_visualize(grasps[0], pcl)
                if len(grasps)==0:
                    print("No grasps found ")
                    continue
                else:
                    print("Grasps found")
                    
                path, back_path = planner.pick_drop_plan(C,grasps, boundary_points=boundary_points, drop_point=CONFIG['EXPERIMENT']['drop_point'], VIEW=not RUN_HEADLESS)
                if path is None and back_path is None:
                    print('running inference again')    
                    continue
                else:
                    print('Path and grasp found')
                    break
            
            if path is None and back_path is None or len(grasps)==0:
                if i == CONFIG['EXPERIMENT']['max_num_picks'] - 1:
                    print("No grasps for object found, switching objects .. ")
                else:        
                    print("No grasps for object found, regenerate pointcloud .. ")
                continue
            else:
                planner.execute_pick(C, bot, path, back_path)
                grasp_success = planner.evaluate_pick_drop_grasp(C,frame)
                planner.execute_drop(C, bot)
                if grasp_success:
                    print('Grasp successful')
                    break
                else:
                    if i == CONFIG['EXPERIMENT']['max_num_picks'] - 1:
                        print(f"No successful grasps in {CONFIG['EXPERIMENT']['max_num_picks']} attempts for object found, switching objects .. ")
                    else:
                        print('Grasp failed, trying again')
            
            
        # time.sleep(2)
        summary.add_experiment(experiment_log)
        del bot
        del C 
        time.sleep(2)
        summary.summary()
    summary.save()
    
    