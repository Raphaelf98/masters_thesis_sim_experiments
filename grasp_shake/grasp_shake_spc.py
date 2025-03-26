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
    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']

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
    object_settings = SCENES["OBJECTS"]
    builder = ShapenetSceneBuilder(DATA_PATH, object_workspace_ratio=object_settings['object_workspace_ratio'])#,SCENES['SETTINGS']['workspace_origin'], SCENES['SETTINGS']['workspace_dimensions'], seed=22)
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
    C.view(True)
    scene = SCENES["SCENES"]['scene2']
    
    builder.place_multiple_objects(scene)
    builder.render_scene()
    builder.add_objects_to_scene(C)
    C.view(True)
    
    print("Workspace corners in camera frame: ", ws_coors_I)
    for scene in SCENES["SCENES"].values():
        C = ry.Config()
        planner = GraspPlanner(C, MODEL)

        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))

        # ry.params_add({
        #     # 'physx/zGravity': True,
        #     'physx/angularDamping': 0.1,
        #     'physx/defaultFriction': 1.,  #reduce -> slip
        #     'physx/defaultRestitution': .7, #quit bouncy
        #     'physx/motorKp': 1000.,
        #     'physx/motorKd': 100.,
        #     'botsim/hyperSpeed': 1.,
        #     'botsim/verbose': 0}) #1 to see simulation display (not just sync'ed config); 4 to see physx internal model
        builder.place_multiple_objects(scene)
        builder.render_scene()
        builder.add_objects_to_scene(C)
        
        # mpoints1, mcolors = loadMeshFromH5(scene_objects.get_path_to_object(object))

        # chair1 = C.addFrame('chair1', '', f'mesh: <{path}>') \
        # .setPosition([.0, .3, 0.9]) \
        # .setQuaternion([1, 1, 1, 0]) \
        # .setMass(.3)
        C.view(False)

        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        if VISUALIZE_VIEW:
            C.view(True)
        else:
            C.view(False)

        image, depth, points = bot.getImageDepthPcl("topCamera")
        # boundary_points = remove_boundary_points(points)

        pcloud= convert_to_set(points)
        C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
        builder.delete_scene()
        if VISUALIZE_VIEW:
            C.view(True)
        else:
            C.view(False)

        while True:
            # grasps, pcl = request_card_processing(CONTACT_GRASPNET, pcloud , verbose=1)
            grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)
            #np.savez('grasps.npz', grasps=grasps)
            # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
            if VISUALIZE_BEST:
                o3d_visualize(grasps[0], pcl)
            if len(grasps)==0:
                print("No grasps found")
                continue
            
            grasp_rotation = grasps[0]['rotation']
            grasp_depth = grasps[0]['depth'] if grasps[0]['depth'] is not None else 0.0
            grasp_translation = grasps[0]['translation'] #grasp_depth
            grasp_width = grasps[0]['width']
            # TODO: exchange with Manipulationplanner
            # path, back_path = planner.get_komo_path(C, grasp_rotation, grasp_translation,  grasp_depth)
            # planner.robot_grasp(C, bot,path, back_path, grasp_width)
            
            grasp_goal = C.addFrame('grasp','topCamera' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)
            C.view(True)
            quat_trafo = get_model_quat_offset(MODEL)
            way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
            way2 = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp_depth-0.01])
            try:
                path, back_path = planner.plan(C, grasp_rotation, grasp_translation,  grasp_depth)
                # path, back_path = planner.get_komo_path(C, grasp_rotation, grasp_translation,  grasp_depth)
                planner.execute(C, bot, path, back_path, grasp_width=grasp_width)
                # planner.robot_grasp(C, path, back_path)
                break
            except:
                print("Grasp failed")
                continue
        # time.sleep(2)
        
        del bot
        del C 
        time.sleep(2)
        # C.view(True)
        # if MODEL == "ContactGraspNet":
        #     quat_trafo = getQuaternionFromRotation(0,180,0)
        # elif MODEL == "GSNet":
        #     quat_trafo = getQuaternionFromRotation(90,-90,0)
        # elif MODEL == "OriginalContactGraspNet":
        #     quat_trafo = getQuaternionFromRotation(0,0,180)
        

        # grasp_goal = C.addFrame('grasp','pcl' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)
        '''
        # if client_input['model_id'] == TF_CONTACT_GRASPNET:
        #     output = tf_cgn.inference(client_input['point_cloud'], boundary_pts=client_input['boundary_pts'])
        # C.view(True, 'CGN grasp')
        
        grasp_goal = C.addFrame('grasp','pcl' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)

        # C.addFrame('grasp') \
        # .setShape(ry.ST.marker, [.3]) \
        # .setPosition(pose[0:3]) \
        # .setQuaternion(pose[3:7])

        # C.addFile(ry.raiPath('scenarios/pandaFloatingGripper.g'))
        offset_rotation = getQuaternionFromRotation(-90,0,0)
        gripper_quat= QuaternionProduct(grasp_goal.getQuaternion(),offset_rotation)

        # C.getFrame('l_gripper') \
        # .setPosition(grasp_goal.getPosition()) \
        # .setQuaternion(gripper_quat)
        C.addFrame('pre_grasp') \
        .setPosition(grasp_goal.getPosition()) \
        .setQuaternion(gripper_quat).setShape(ry.ST.marker, [.1])
        pose = np.concatenate([grasp_goal.getPosition(), gripper_quat])
        C.view(True)
        
        way2 = C.addFrame('way2','pre_grasp').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp_depth])
        path_forth, path_back = planner.plan(C, 'way2',grasp_depth )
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
        # SG.getConfig().view(True, 'after evaluation')'
        '''
        