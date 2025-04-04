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
   
    CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"grasp_shake_experiment.yaml"))
    SCENES = load_config(os.path.join(GRASP_SHAKE_DIR,"grasp_shake_scenes.yaml"))
    
    MODEL = CONFIG['MODEL']['name']
    MODEL_SPEC = CONFIG['MODEL']['spec']
    MODEL_CKPT = CONFIG['MODEL']['ckpt_dir']
    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
    OBJECTS = SCENES["SCENES"]['evaluation']

    PHYSIX = CONFIG['PHYSX']
    EXPERIMENT_CONFIG = CONFIG['EXPERIMENT']
    SEED = CONFIG['SEED']

    model_object = None
    if not CONFIG['MODEL']['run_remote_inference']:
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
   
    builder = ShapenetSceneBuilder(DATA_PATH, SCENES, load_scene=True)#,SCENES['SETTINGS']['workspace_origin'], SCENES['SETTINGS']['workspace_dimensions'], seed=22)
    summary = Summary(CONFIG['EXPERIMENT']['log_dir'])
    
    C = ry.Config()
    ry.params_add(PHYSIX)

    # C.addFile(ry.raiPath('scenarios/pandaFloatingGripper.g'))
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    C.addFrame('O').setPosition([0,0,0]).setShape(ry.ST.marker, [.1]).setQuaternion(getQuaternionFromRotation(0,0,90))
     
    C.view(False)
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)
    builder.initialize_workspace(C,bot=bot)
    del bot
    del C 
    time.sleep(2)
    for name, object in OBJECTS.items():

        experiment_log = ExperimentLog(name, object)
        C = ry.Config()
        planner = GraspPlanner(C,CONFIG, log=experiment_log, MODEL=MODEL)
        ry.params_add(PHYSIX)
        # C.addFile(ry.raiPath('scenarios/pandaFloatingGripper.g'))
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))

        object_idx = object["idx"]
        object_scale = object["scale"]
        object_rotation = object["rotation"]
        
        builder.place_object(object_idx, object_scale, object_rotation)

        builder.render_scene()
        frame = builder.add_objects_to_scene(C)
        builder.log_scene_details(OBJECTS)
        builder.delete_scene()
      
        C.view(not RUN_HEADLESS)

        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        
        if VISUALIZE_VIEW:
            C.view(True)
        else:
            C.view(False)
        put_next_object = False
        for i in range(CONFIG['EXPERIMENT']['max_num_picks']):
            image, depth, points = bot.getImageDepthPcl("topCamera")
            boundary_points = remove_boundary_points(points)

            pcloud= convert_to_set(points)
            C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
        
            if VISUALIZE_VIEW and not RUN_HEADLESS:
                C.view(True)
            else:
                C.view(False)

        
            # grasps, pcl = request_card_processing(CONTACT_GRASPNET, pcloud , verbose=1)
            paths = None
            for _ in range(EXPERIMENT_CONFIG['max_inference_attempts']):
                bot.sync(C, 2)

                if CONFIG['MODEL']['run_remote_inference']:
                    print('running remote inference')
                    grasps, pcl = inference_client.request_inference(MODEL, pcloud)
                else: 
                    grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)

                experiment_log.log_inference_count()
                np.savez('grasps.npz', grasps=grasps)
                # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
                if VISUALIZE_BEST:
                    o3d_visualize(grasps[0], pcl)
                if len(grasps)==0:
                    print("No grasps found")
                    continue
                paths = planner.grasp_shake_plan(C, grasps, boundary_points=boundary_points, shake_plan=EXPERIMENT_CONFIG['shake_plan'])
                if paths is None:
                    print('running inference again - no path could be found' )
                    continue
                else:
                    print('Path and grasp found')
                    break
            if paths is None or len(grasps)==0:
                if i == CONFIG['EXPERIMENT']['max_num_picks'] - 1:
                    print("No grasps for object found, switching objects .. ")
                else:        
                    print("No grasps for object found, regenerate pointcloud .. ")
                continue
            else:
                planner.execute_grasp(C, bot,paths)
                object_frame = C.getFrame(frame[0]).getPosition()
                gripper_mesh = C.getFrame('l_gripper').getPosition()
                pre_shake_offset = np.linalg.norm(object_frame-gripper_mesh)
                planner.execute_shake(C, bot, paths)
                grasp_success = planner.evaluate_grasp_shake(C, frame, pre_shake_offset)
                planner.execute_drop(C, bot)
                if grasp_success:
                    break
                else:
                    if i == CONFIG['EXPERIMENT']['max_num_picks'] - 1:
                        print(f"No successful grasps in {CONFIG['EXPERIMENT']['max_num_picks']} attempts for object found, switching objects .. ")
                    else:
                        print('Grasp failed, trying again')
            
        summary.add_experiment(experiment_log)
        del bot
        del C 
        time.sleep(2)
        summary.summary()
    summary.save()