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
import csv

import robotic as ry
REAL_ROBOT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(REAL_ROBOT_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")

def calibrate_offset(C:ry.Config):

    print("entered calibration mode")
    def rotation_matrix(axis, angle):
        """Returns a rotation matrix for a given axis and angle (in radians)."""
        from scipy.spatial.transform import Rotation as R
        return R.from_rotvec(angle * np.array(axis)).as_matrix()
    angle = np.deg2rad(0.5)
    while True:
        
        image, depth, points  = bot.getImageDepthPcl("realsense_cam_trans")
        bot.sync(C, .1)
        C.view(False)
        rotation_current = C.getFrame("realsense_cam_trans").getRotationMatrix()
        if bot.getKeyPressed()==ord('u'):
            print("moved up")
            position = C.getFrame("realsense_cam_trans").getPosition() + np.array([0,0,0.001])
            
            C.getFrame("realsense_cam_trans").setPosition(position)
        if bot.getKeyPressed()==ord('d'):
            print("moved down")
            position = C.getFrame("realsense_cam_trans").getPosition() - np.array([0,0,0.001])
            C.getFrame("realsense_cam_trans").setPosition(position)
        if bot.getKeyPressed() == ord('x'):
            print("rotated +x")
            R_new = rotation_matrix([1, 0, 0], angle) @ rotation_current
            C.getFrame("realsense_cam_trans").setRotationMatrix(R_new)
        if bot.getKeyPressed() == ord('X'):
            print("rotated -x")
            R_new = rotation_matrix([1, 0, 0], -angle) @ rotation_current
            C.getFrame("realsense_cam_trans").setRotationMatrix(R_new)
        if bot.getKeyPressed() == ord('y'):
            print("rotated +y")
            R_new = rotation_matrix([0, 1, 0], angle) @ rotation_current
            C.getFrame("realsense_cam_trans").setRotationMatrix(R_new)
        if bot.getKeyPressed() == ord('Y'):
            print("rotated -y")
            R_new = rotation_matrix([0, 1, 0], -angle) @ rotation_current
            C.getFrame("realsense_cam_trans").setRotationMatrix(R_new)
        if bot.getKeyPressed()==ord('q'):
            print("Exiting calibration mode and saving calibration offset.")
            frame = C.getFrame("realsense_cam_trans")
            current_position = frame.getPosition()
            current_rotation = frame.getRotationMatrix()
            calibration_offset = {"position": current_position, "rotation": current_rotation}
            np.save("calibration_offset.npy", calibration_offset)
            break
        pcl.setPointCloud(points, image)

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
    parser.add_argument('--name', type=str, default='ptv2', choices=['ptv2', 'ptv3', '.'],
                        help='Model to use for training and evaluation')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config_file', type=str, required=True,
                        help='Config file for the model')
    parser.add_argument('--results_dir', type=str, required=True,
                        help='Results directory to save the results')
    parser.add_argument('--scene', type=str, required=True,
                        help='scene1, scene2 ...')
    parser.add_argument('--num_objects', type=int, required=True,
                        help='1, 2 ...')
    parser.add_argument('--exp_tag', type=str, required=False,
                        help='CF, CGN ...')


    FLAGS = parser.parse_args()
    CONFIG = load_config(os.path.join(REAL_ROBOT_DIR,"real_robot.yaml"))

    MODEL= FLAGS.model
    MODEL_CKPT= FLAGS.ckpt
    CONFIG_FILE= FLAGS.config_file
    RESULTS_DIR= FLAGS.results_dir
    NAME = FLAGS.name # only applies for transformer
    SCENE = FLAGS.scene
    NUM_OBJECTS = FLAGS.num_objects
    EXP_TAG = FLAGS.exp_tag


    csv_path = os.path.join(RESULTS_DIR, f"{MODEL}_{SCENE}_{EXP_TAG}_results.csv")
    _, experiment_counts = initialize_or_load_csv(csv_path, SCENE, NUM_OBJECTS)

    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']

    EXPERIMENT = CONFIG['EXPERIMENT']

    home_position = np.array(EXPERIMENT['home_position'])
    home_quaternion = np.array(EXPERIMENT['home_quaternion'])
    gripper_offset = np.array(EXPERIMENT['gripper_offset'])
    print('running remote inference')
    inference_client = RemoteModelClient()
        
    inference_client.launch_model_server(MODEL, ckpt_dir=MODEL_CKPT, name=NAME, config_file=CONFIG_FILE)
    print(f'{ry.compiled()} Version {ry.__version__}')

    C = ry.Config()
    C.addFile(ry.raiPath('./scenarios/pandaSingle.g'))
    C.view(False, 'this is your workspace data structure C -- NOT THE SIMULTATION')
    bot = ry.BotOp(C, useRealRobot=True)
    bot.sync(C)
    C.delFrame('panda_collCameraWrist')


    planner = GraspPlanner(C,CONFIG, log = None, MODEL=MODEL, mode='real' )
    # planner.homing(C, bot, home_position, home_quaternion)
    planner.opti_track_calibrate(C)
    
    pcl = C.addFrame('pcl', "realsense_cam_trans")
    drop = C.addFrame('drop' ).setShape(ry.ST.marker, [.1]).setPosition(EXPERIMENT['drop_position'])#.setRelativeRotationMatrix(grasp["rotation"])
    
    if EXPERIMENT['calibration']:
        calibrate_offset(C)
    elif EXPERIMENT['continuous_mode']:
        print("in continuous mode")
    else:
        calibration_offset = np.load("calibration_offset.npy", allow_pickle=True).item()
        print(calibration_offset["position"])
        print(calibration_offset["rotation"])
        C.getFrame("realsense_cam_trans").setRotationMatrix(calibration_offset["rotation"]).setPosition(calibration_offset["position"])

    while bot.getKeyPressed()!=ord('q'):
        image, depth, points  = bot.getImageDepthPcl("realsense_cam_trans")
        
        if EXPERIMENT['max_z_range']:
            points= crop_points_by_z(points, z_min=0.1, z_max=EXPERIMENT['max_z_range'])

        if EXPERIMENT['fov_crop']:
            points = crop_point_cloud_by_percent(points, EXPERIMENT['fov_crop']['horizontal'],EXPERIMENT['fov_crop']['vertical'])
            image = crop_point_cloud_by_percent(image, EXPERIMENT['fov_crop']['horizontal'],EXPERIMENT['fov_crop']['vertical'])
        if EXPERIMENT['sparsify_point_cloud']:
            
            _, points= convert_to_set_with_sparsification(points,num_samples=EXPERIMENT['sparsify_point_cloud_pts'],std_ratio=EXPERIMENT['sparsify_point_cloud_std'], visualize=False)
            # pcloud=convert_to_set(points)
        pcloud=convert_to_set(points)
        pcl.setPointCloud(points, image)
        boundary_points = remove_boundary_points(points)
        #pcl.setColor([1,0,0])
        bot.sync(C, .1)

        if bot.getKeyPressed()==ord('i'):
            print("Running Inference")
            experiment_counts['num_inferences'] += 1
            # your inference logic ...
            update_csv(csv_path, experiment_counts)
            #pcl.setPointCloud(masked_depth, image)
            print('running remote inference')
            grasps,_ = inference_client.request_inference(MODEL, pcloud)
            grasps = grasps[:EXPERIMENT['topk']]

            if VISUALIZE_CANDIDATES:
                grasp_frames =[]
                for i, grasp in enumerate(grasps):
                    frame_name = f'grasp_{i}'
                    grasp_frames.append(C.addFrame(frame_name,"realsense_cam_trans" ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp['translation']).setRelativeRotationMatrix(grasp["rotation"]))
                C.view(True)
                [C.delFrame(frame.name) for frame in grasp_frames]
            if grasps == 'status':
                print('Error in inference')
                continue

            if len(grasps)==0:
                    print("No grasps found")
                    continue
            else:
                print("Grasps found")
                
                while True:
                    state = "continue"
                    path1, path2, path3, path4, grasps = planner.table_clear_plan(C, grasps, drop_position= EXPERIMENT['drop_position'],boundary_points= boundary_points, real_robot_offset=gripper_offset)
                    if path1 is not None and path2  is not None and path3  is not None and path4 is not None:
                        
                        while bot.getKeyPressed() !=ord('f') or bot.getKeyPressed() !=ord('c') :
                            if bot.getKeyPressed() ==ord('f'):
                                state = "fallback"
                                experiment_counts['num_fallbacks'] += 1
                                try:
                                    grasps.pop(0)
                                except:
                                    print("no grasps left")
                                    break
                                print("falling back")
                                print(f"# {len(grasps)} left")
                                time.sleep(1)
                                bot.sync(C, .1)
                                break
                            if bot.getKeyPressed() ==ord('c'):
                                state = "break"
                                print("continuing")
                                time.sleep(1)
                                bot.sync(C, .1)
                                break
                            print("waiting for decision .. ")
                            time.sleep(1)
                            bot.sync(C, .1)


                        if state == 'fallback':
                            continue
                        if state == 'break':
                            break
                    else:
                        try:
                            grasps.pop(0)
                        except:
                            print("no grasps left")
                            break # fallback to next best grasp candidate
                        experiment_counts['num_fallbacks'] += 1
                       
                        if len(grasps) == 0:
                            print("No more grasps left to fall back to")
                            break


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
                experiment_counts['num_grasp_attempts'] += 1
                # your grasp logic ...
                update_csv(csv_path, experiment_counts)
                print("Executing Grasp")
                # robot_grasp(C,path, back_path)

                planner.execute_table_clear(C, bot, path1, path2, path3, path4)
                planner.execute_table_drop(C, bot,  path4)

        if bot.getKeyPressed()==ord('s'):
            print("Logging grasp success")
           
            experiment_counts['num_successful_grasps'] += 1
            update_csv(csv_path, experiment_counts)
        C.view(True)

    del C
    del bot