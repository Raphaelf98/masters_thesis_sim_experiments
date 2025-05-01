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
from datetime import datetime
import torch

import os
import argparse
import sys
import h5py

import robotic as ry

AP_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(AP_DIR)
THESIS_DIR = os.path.dirname(EXPERIMENT_DIR)
ROOT_DIR = os.path.dirname(THESIS_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
sys.path.append(ROOT_DIR)
sys.path.append(THESIS_DIR)
sys.path.append(EXPERIMENT_DIR)
from utils.shapenet import ShapenetSceneBuilder
from utils.grasp_planner import GraspPlanner
from utils.utils import *
from dataclasses import dataclass
from utils.summary import Summary
from utils.summary import ExperimentLog
from utils.remote_client import RemoteModelClient
from graspnetAPI import GraspGroup, GraspNetEval
from torch.utils.data import DataLoader
from graspnet_dataset import GraspNetDataset




def pred_decode(uni_grasp_list):
    grasp_array = []

    for grasp in uni_grasp_list:
        score = grasp['score']
        width = grasp['width']
        height = grasp['height'] if grasp['height'] is not None else 0.02  # fallback if None
        depth = 0.0548
        rotation = grasp['rotation']  # (3, 3)
    
        translation = grasp['translation']       # 3-vector in the same (world) frame

        d = 0.1034 - depth                    # distance you want to move
        z_axis_world = rotation[:, 2]         # 3rd column → local +Z expressed in world

        translation += d * z_axis_world  
        rotation = convert_cgn_to_gsnet(rotation) # (9,)
        
        
        
        rotation = rotation.reshape(9)
        object_id = grasp['object_id']

        single_grasp = np.concatenate([
            np.array([score, width, height, depth]),
            rotation,
            translation,
            np.array([object_id])
        ])
        grasp_array.append(single_grasp)

    grasp_array = np.stack(grasp_array, axis=0)  # (N, 18)
    
    return grasp_array

def save_grasps_to_dumpdir(grasps, dir, scene_list, batch_idx, batch_size):
    

    if batch_size > 1:
        raise NotImplementedError("Batch size > 1 is not implemented")
    for i in range(batch_size):
        grasp_preds = pred_decode(grasps)
        data_idx = batch_idx * batch_size + i
        preds = grasp_preds
        gg = GraspGroup(preds)
        # collision detection
        # if cfgs.collision_thresh > 0:
        #     cloud = test_dataset.get_data(data_idx, return_raw_cloud=True)
        #     mfcdetector = collision_detector.ModelFreeCollisionDetector(cloud, voxel_size=cfgs.voxel_size_cd)
        #     collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=cfgs.collision_thresh)
        #     gg = gg[~collision_mask]
        # save grasps
        save_dir = os.path.join(dir, scene_list[data_idx], "realsense")
        save_path = os.path.join(save_dir, str(data_idx % 256).zfill(4) + '.npy')
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        gg.save_npy(save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Table Clear Experiment')
    parser.add_argument('--dataset_root', default=None, required=True)

    parser.add_argument('--model', type=str, default='GSNet', choices=['GSNet', 'ContactGraspNet', 'ContactFormer', 'OriginalContactGraspNet'],
                        help='Model to use for training and evaluation')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config_file', type=str, required=False,
                        help='Config file for the model')
    parser.add_argument('--results_dir', type=str, required=False,
                        help='Results directory to save the results')
    parser.add_argument('--exp_tag', type=str, default='',
                        help='Tag for results directory')
    parser.add_argument('--visualize', type=str, default=True,
                        help='Tag for results directory')
    parser.add_argument('--batch_size', type=str, default=1,
                        help='Tag for results directory')
    FLAGS = parser.parse_args()
  
    MODEL= FLAGS.model
    MODEL_CKPT= FLAGS.ckpt
    CONFIG_FILE= FLAGS.config_file
    RESULTS_DIR= FLAGS.results_dir
    TAG= FLAGS.exp_tag
    VISUALIZE_CANDIDATES= FLAGS.visualize
    BATCH_SIZE= FLAGS.batch_size
    model_object = None
    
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
    if model_object and MODEL == 'GSNet':
        model = model_object(ckpt_dir=MODEL_CKPT)
        CKPT_LOG_DIR = os.path.dirname(MODEL_CKPT)
    else:
        model = model_object(ckpt_dir=MODEL_CKPT, config_file=CONFIG_FILE)
        CKPT_LOG_DIR = MODEL_CKPT

    test_dataset = GraspNetDataset(FLAGS.dataset_root, split='test_debug', camera='realsense', num_points=20000,
                                   voxel_size=0.005, remove_outlier=True, augment=False, load_label=False)
    print('Test dataset length: ', len(test_dataset))
    scene_list = test_dataset.scene_list()
    
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=0)
    print('Test dataloader length: ', len(test_dataloader))
    # Init the model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for batch_idx, batch_data in enumerate(test_dataloader):
        for key in batch_data:
            if 'list' in key:
                for i in range(len(batch_data[key])):
                    for j in range(len(batch_data[key][i])):
                        batch_data[key][i][j] = batch_data[key][i][j].to(device)
            else:
                batch_data[key] = batch_data[key].to(device)
        
        pcl = batch_data["point_clouds"]
        grasps, pcl = model.predict(pcl[0].cpu().numpy(), visualize=False) 
        save_grasps_to_dumpdir(grasps, RESULTS_DIR, scene_list, batch_idx, BATCH_SIZE)
        # TODO: handle cpu / gpu transfer 
