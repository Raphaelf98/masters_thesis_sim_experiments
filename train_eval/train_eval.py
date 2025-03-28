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


import os
import argparse
import sys
import h5py

import robotic as ry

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
if __name__ == "__main__":
    if torch.cuda.is_available():
        print("CUDA is available! 🎉")
        print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Device Count: {torch.cuda.device_count()}")
        print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
        print("CUDA version:", torch.version.cuda)
    else:
        print("CUDA is not available. Please check your installation.")

    base_path = Path(__file__).resolve().parent
    transformer_config_path = base_path / "transformer_config.yaml"
    model_file_path = base_path / "conatact_graspnet_model.py"
   
    CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"experiment.yaml"))
    SHAPENET_CONFIG = load_config(os.path.join(EXPERIMENT_DIR,"scenes.yaml"))
    MODEL = CONFIG['MODEL']['name']
    MODEL_SPEC = CONFIG['MODEL']['spec']
    MODEL_CKPT = CONFIG['MODEL']['ckpt_dir']
    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
    OBJECTS = SHAPENET_CONFIG["SCENES"]['evaluation']
    PHYSIX = CONFIG['PHYSX']
    SEED = CONFIG['SEED']
    model_object = None
    if MODEL == "ContactGraspNet":
        if MODEL_SPEC == 'ptv2':
            pass
            model_object = dynamic_import("ContactFormerInference", "contact_former_inference", MODEL_DIR)
        elif MODEL_SPEC == 'ptv3':
            model_object = dynamic_import("ContactFormerInference", "contact_former_inference", MODEL_DIR)
        else:
            model_object = dynamic_import("ContactGraspNetInference", "contact_grasp_net_inference", MODEL_DIR)
    elif MODEL == "GSNet":
        model_object = dynamic_import("GSNetInference", "gsnet_inference", MODEL_DIR)
    elif MODEL == "OriginalContactGraspNet":
        model_object = dynamic_import("ContactGraspNetInference", "tf_contact_grasp_net_inference", MODEL_DIR)
        NotImplementedError("OriginalContactGraspNet is not implemented")
   
    print(ry.compiled())
    
    if model_object:
        model = model_object(ckpt_dir=MODEL_CKPT)
    
    builder = ShapenetSceneBuilder(DATA_PATH, SHAPENET_CONFIG)
    summary = Summary(CONFIG['EXPERIMENT']['log_dir'])

    C = ry.Config()
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)
    _, _, points = bot.getImageDepthPcl("topCamera")
    camera_center = C.getFrame("topCamera").getPosition()
    top_right = points[0,-1,:]
    top_left = points[0,0,:]
    bottom_right = points[-1,-1,:]
    bottom_left = points[-1,0,:]
    top_right = np.append(top_right, 1).reshape((4,1))
    top_left = np.append(top_left, 1).reshape((4,1))
    bottom_right = np.append(bottom_right, 1).reshape((4,1))
    bottom_left = np.append(bottom_left, 1).reshape((4,1))
    ws_coors = np.array([top_left, top_right, bottom_left,  bottom_right])
    H_I_C = C.getFrame("topCamera").getTransform()
    ws_coors_I = np.matmul(H_I_C, ws_coors)
    ws_coors_I = ws_coors_I[:,:3]
    center = builder.set_workspace_body([ws_coors_I[0].flatten() , ws_coors_I[1].flatten() , ws_coors_I[2].flatten() , ws_coors_I[3].flatten()], camera_center=camera_center)
    C.addFrame('center').setPosition(center).setShape(ry.ST.marker, [.1])
    C.addFrame('top_left').setPosition(ws_coors_I[0]).setShape(ry.ST.marker, [.1])
    C.addFrame('top_right').setPosition(ws_coors_I[1]).setShape(ry.ST.marker, [.1])
    C.addFrame('bottom_left').setPosition(ws_coors_I[2]).setShape(ry.ST.marker, [.1])
    C.addFrame('bottom_right').setPosition(ws_coors_I[3]).setShape(ry.ST.marker, [.1])
    pcloud= convert_to_set(points)
    C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
    C.view(not RUN_HEADLESS)
        
    # builder.place_object(OBJECTS['cube']['idx'],OBJECTS['cube']['scale'], OBJECTS['cube']['rotation'])
    # builder.render_scene()
    # builder.add_objects_to_scene(C)
    # builder.log_scene_details(OBJECTS)
    # C.view(not RUN_HEADLESS)
        
    print("Workspace corners in camera frame: ", ws_coors_I)
    
    
    builder.delete_scene()
    for name, object in OBJECTS.items():
        experiment_log = ExperimentLog(name, object)
        C = ry.Config()
        ry.params_add(PHYSIX)
        planner = GraspPlanner(C, log=experiment_log, MODEL=MODEL) 
        
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        object_idx = object["idx"]
        object_scale = object["scale"]
        object_rotation = object["rotation"]
        
        builder.place_object(object_idx, object_scale, object_rotation)
        builder.render_scene()
        frame = builder.add_objects_to_scene(C)
        builder.delete_scene()
     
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
               
            planner.execute(C, bot, path, back_path, grasp_width=0.01)
            planner.evaluate_grasp(C,frame)
            time.sleep(2)
            print('Grasp was successful')
            break
        # time.sleep(2)
        summary.add_experiment(experiment_log)
        del bot
        del C 
        time.sleep(2)
    summary.summary()
    
    