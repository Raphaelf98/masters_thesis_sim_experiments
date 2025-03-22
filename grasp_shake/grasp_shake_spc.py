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
    SCENES = load_config(os.path.join(EXPERIMENT_DIR,"scenes.yaml"))
    MODEL = CONFIG['MODEL']['name']
    MODEL_SPEC = CONFIG['MODEL']['spec']
    MODEL_CKPT = CONFIG['MODEL']['ckpt_dir']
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
    
    
    

    
    
    model = model_object(ckpt_dir=MODEL_CKPT)
    builder = ShapenetSceneBuilder(DATA_PATH,SCENES['SETTINGS']['workspace_origin'], SCENES['SETTINGS']['workspace_dimensions'], seed=22)
  
    for scene in SCENES["SCENES"].values():
        C = ry.Config()
        planner = GraspPlanner(C, MODEL=1)

        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))

        ry.params_add({
            'physx/angularDamping': 0.1,
            'physx/defaultFriction': 3.,  #reduce -> slip
            'physx/defaultRestitution': .7, #quit bouncy
            'physx/motorKp': 1000.,
            'physx/motorKd': 100.,
            'botsim/hyperSpeed': 1.,
            'botsim/verbose': 0}) #1 to see simulation display (not just sync'ed config); 4 to see physx internal model
        builder.place_multiple_objects(scene)
        builder.add_objects_to_scene(C)
        # mpoints1, mcolors = loadMeshFromH5(scene_objects.get_path_to_object(object))

        # chair1 = C.addFrame('chair1', '', f'mesh: <{path}>') \
        # .setPosition([.0, .3, 0.9]) \
        # .setQuaternion([1, 1, 1, 0]) \
        # .setMass(.3)
        
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        C.view(True)

        image, depth, points = bot.getImageDepthPcl("topCamera")
        
        pcloud= convert_to_set(points)
        C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
        builder.delete_scene()
        
        # grasps, pcl = request_card_processing(CONTACT_GRASPNET, pcloud , verbose=1)
        grasps, pcl = model.predict(pcloud)
        #np.savez('grasps.npz', grasps=grasps)
        #grasps = np.load('grasps.npz', allow_pickle=True)['grasps']
        #o3d_visualize(grasps[0], pcl)
        if len(grasps)==0:
            print("No grasps found")
            continue
        
        grasp_rotation = grasps[0]['rotation']
        grasp_depth = grasps[0]['depth'] if grasps[0]['depth'] is not None else 0.0
        grasp_translation = grasps[0]['translation'] #grasp_depth

        if MODEL == "ContactGraspNet":
            quat_trafo = getQuaternionFromRotation(0,180,0)
        elif MODEL == "GSNet":
            quat_trafo = getQuaternionFromRotation(90,-90,0)
        elif MODEL == "OriginalContactGraspNet":
            quat_trafo = getQuaternionFromRotation(0,0,180)
        
        
        # if client_input['model_id'] == TF_CONTACT_GRASPNET:
        #     output = tf_cgn.inference(client_input['point_cloud'], boundary_pts=client_input['boundary_pts'])
        grasp_goal = C.addFrame('grasp','pcl' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)
        # C.view(True, 'CGN grasp')
        way2 = C.addFrame('way2','grasp').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp_depth])
        
        # C.addFrame('grasp') \
        # .setShape(ry.ST.marker, [.3]) \
        # .setPosition(pose[0:3]) \
        # .setQuaternion(pose[3:7])

        # C.addFile(ry.raiPath('scenarios/pandaFloatingGripper.g'))
        offset_rotation = getQuaternionFromRotation(-90,0,0)
        gripper_quat= QuaternionProduct(grasp_goal.getQuaternion(),offset_rotation)
        C.getFrame('l_gripper') \
        .setPosition(grasp_goal.getPosition()) \
        .setQuaternion(gripper_quat)

        pose = np.concatenate([grasp_goal.getPosition(), gripper_quat])
        C.view(True)
        

        path_forth, path_back = planner.plan(C, 'grasp',grasp_depth )
        planner.execute(C, bot, path_forth, path_back)    
        # SG.getConfig().view(True, 'after gripper pose set')
        # f = SG.getConfig().getFrame('l_gripper')
        # offset_pos = grasp_goal.getPosition() 
        # #offset_pos[2] += 0.06
        # f.setPosition(offset_pos).setQuaternion(gripper_quat)
        # print('gripper pose:', f.getPosition())
        # print('gripper pose:', C.getFrame('l_gripper').getPosition())

        # SG.getConfig().view(True, 'after gripper pose fixed by Sayantan')

        # scores = SG.evaluateGrasp()
        # print(f'valid: {min(scores)>0.}\n  scores: {scores}\n')
        # SG.getConfig().view(True, 'after evaluation')