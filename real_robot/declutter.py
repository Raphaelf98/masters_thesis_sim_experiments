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
import copy
import os
import argparse
import sys


import robotic as ry
REAL_ROBOT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(REAL_ROBOT_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")



sys.path.append(EXPERIMENT_DIR)
sys.path.append(os.path.dirname(EXPERIMENT_DIR))
print(sys.path)
from utils.grasp_planner import GraspPlanner
from utils.utils import *
from utils.remote_client import RemoteModelClient

from utils.summary import Summary
from utils.summary import ExperimentLog

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Table Clear Experiment')
    parser.add_argument('--model', type=str, default='GSNet', choices=['GSNet', 'ContactGraspNet', 'ContactFormer', 'OriginalContactGraspNet'],
                        help='Model to use for training and evaluation')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config_file', type=str, required=True,
                        help='Config file for the model')
    parser.add_argument('--results_dir', type=str, required=True,
                        help='Results directory to save the results')
    parser.add_argument('--exp_tag', type=str, default='',
                        help='Tag for results directory')
    FLAGS = parser.parse_args()
    CONFIG = load_config(os.path.join(REAL_ROBOT_DIR,"real_robot.yaml"))

    MODEL= FLAGS.model
    MODEL_CKPT= FLAGS.ckpt
    CONFIG_FILE= FLAGS.config_file
    RESULTS_DIR= FLAGS.results_dir
    TAG= FLAGS.exp_tag
    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']

    EXPERIMENT = CONFIG['EXPERIMENT']

    
    print('running remote inference')
    inference_client = RemoteModelClient()
        
    inference_client.launch_model_server(MODEL)
    print(f'{ry.compiled()} Version {ry.__version__}')

    C = ry.Config()
    C.addFile(ry.raiPath('./scenarios/pandaSingle.g'))
    C.view(False, 'this is your workspace data structure C -- NOT THE SIMULTATION')
    bot = ry.BotOp(C, useRealRobot=True)
    bot.sync(C)
    # bot.home(C)
    bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
    planner = GraspPlanner(C,CONFIG, log = None, MODEL=MODEL, mode='real' )
    planner.opti_track_calibrate(C)


    pcl = C.addFrame('pcl', "realsense_cam_trans")
    drop = C.addFrame('drop' ).setShape(ry.ST.marker, [.1]).setPosition(EXPERIMENT['drop_position'])#.setRelativeRotationMatrix(grasp["rotation"])
    filtered = False
    while bot.getKeyPressed()!=ord('q'):
        image, depth, points  = bot.getImageDepthPcl("realsense_cam_trans")
        pcloud=convert_to_set(points)
        
        if bot.getKeyPressed()==ord('f') or filtered:
            filtered= True
            _, points= convert_to_set_with_sparsification(points,num_samples=20000,std_ratio=0.4, visualize=False)
            pcloud=convert_to_set(points)

        pcl.setPointCloud(points, image)
        boundary_points = None #remove_boundary_points(points)
        #pcl.setColor([1,0,0])
        bot.sync(C, .1)

        if bot.getKeyPressed()==ord('i'):
            print("Running Inference")
            
            #pcl.setPointCloud(masked_depth, image)
            print('running remote inference')
            grasps,_ = inference_client.request_inference(MODEL, pcloud)
            if grasps == 'status':
                print('Error in inference')
                continue

            if len(grasps)==0:
                    print("No grasps found")
                    continue
            else:
                print("Grasps found")
                path1, path2, path3, path4 = planner.table_clear_plan(C, grasps, drop_position= EXPERIMENT['drop_position'],boundary_points= boundary_points)

            if path1 is None or path2 is None or path3 is None or path4 is None:
                print('No path found')
                continue
            C.view(True)
        if bot.getKeyPressed()==ord('k'):
            del bot
            del C
            exit(0)
        if bot.getKeyPressed()==ord('g'):
            if path1 is None:
                print("grasping not possible")
            else:
                print("Executing Grasp")
                # robot_grasp(C,path, back_path)
                planner.execute_table_clear(C, bot, path1, path2, path3, path4)


        C.view(True)

    del C
    del bot