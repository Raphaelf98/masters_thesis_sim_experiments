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
from pyvirtualdisplay import Display

from datetime import datetime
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
sys.path.append(os.path.dirname(EXPERIMENT_DIR))

from utils.shapenet import ShapenetSceneBuilder
from utils.grasp_planner import GraspPlanner
from utils.utils import *
from utils.summary import Summary
from utils.summary import ExperimentLog
from utils.remote_client import RemoteModelClient
from utils.simulator import Simulator
from utils.log import setup_logger
   
CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"grasp_shake_experiment.yaml"))
RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
def grasps_exist(grasps, experiment_log, CONFIG, counter):
    if len(grasps)==0:
        print("No grasps found")
        if counter==CONFIG['EXPERIMENT']['max_inference_attempts']-1:
            print("No grasps found after max attempts")
            experiment_log.log_successful_grasps(0)
            experiment_log.log_grasps([], [], 0)
            return False
        else:
            print("No grasps found, trying again")
            return False
    else:
        print("Grasps found")
        return True
def paths_valid(grasps, paths, counter):
    if paths is None or any(p is None for p in paths) or len(paths)==0:
        if counter == CONFIG['EXPERIMENT']['max_num_picks'] - 1:
            print("No grasps/paths for object found, switching objects .. ")
        else:        
            print("No grasps/paths for object found, regenerate pointcloud .. ") 
        return False
    else:
        print('Path and grasp found')
        return True   
    
def set_ry_params(PHYSIX, BOTSIM):
    ry.params_clear()
    ry.params_add(PHYSIX)
    ry.params_add(BOTSIM)
    ry.params_print()

def grasp_shake():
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
    parser.add_argument('--seed', type=int, default=22)
    FLAGS = parser.parse_args()

    MODEL= FLAGS.model
    MODEL_CKPT= FLAGS.ckpt
    CONFIG_FILE= FLAGS.config_file
    RESULTS_DIR= FLAGS.results_dir
    TAG= FLAGS.exp_tag
    SEED = FLAGS.seed

    

    timestamp = datetime.now().strftime("%d%m%Y_%H%M")
    log_file = os.path.join(RESULTS_DIR, f"grasp_shake_experiment_{MODEL}_{TAG}_{timestamp}.log")
    setup_logger(log_file)

    SHAPENET_CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"grasp_shake_scenes.yaml"))
    
    SIM = CONFIG['EXPERIMENT']['run_as_simulation']

    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
    OBJECTS = SHAPENET_CONFIG["SCENES"]['evaluation']

    PHYSIX = CONFIG['PHYSX']
    BOTSIM = CONFIG['BOTSIM']
    
    EXPERIMENT_CONFIG = CONFIG['EXPERIMENT']
    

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
            model_object = dynamic_import("TFContactGraspNetInferenceWrapper", "tf_cgn_wrapper", MODEL_DIR)

        if model_object and MODEL == 'GSNet':
            model = model_object(ckpt_dir=MODEL_CKPT)

        elif model_object and MODEL == 'ContactFormer' or MODEL == 'ContactGraspNet':
            model = model_object(ckpt_dir=MODEL_CKPT, config_file=CONFIG_FILE)
        else:
            print(f"Model {MODEL} not found in {MODEL_DIR}")
            model = model_object()
    else:
        print('running remote inference')
        inference_client = RemoteModelClient()
        
        inference_client.launch_model_server(MODEL)

   
    print(f'{ry.compiled()} Version {ry.__version__}')
    
    set_ry_params(PHYSIX, BOTSIM)
   
    builder = ShapenetSceneBuilder(DATA_PATH, SHAPENET_CONFIG, seed=SEED)
    summary = Summary(log_dir=RESULTS_DIR, model=MODEL, checkpoint=MODEL_CKPT)

    #workspace initialization
    if EXPERIMENT_CONFIG['init_workspace_online'] and not SIM:
        C = ry.Config()

        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        C.addFrame('O').setPosition([0,0,0]).setShape(ry.ST.marker, [.1]).setQuaternion(getQuaternionFromRotation(0,0,90))
        
        C.view(False)
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        builder.initialize_workspace(C,bot=bot)
        del bot
        del C 
    else:
        ws_coors_I = builder.initialize_workspace_offline()    


    for name, object in OBJECTS.items():

        experiment_log = ExperimentLog()
        C = ry.Config()
        planner = GraspPlanner(C,CONFIG, log=experiment_log, MODEL=MODEL)
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        
        builder.place_multiple_objects(object)
        builder.render_scene()
        frame = builder.add_objects_to_scene(C)
        scene_data= builder.log_scene_details(OBJECTS[name])
        experiment_log.log_scene_data(scene_data)
        builder.delete_scene()
        if SIM:
            sim = Simulator(C, cam_frame= C.getFrame("topCamera"), 
                            real_time_sim=CONFIG['SIMULATOR']['run_realtime_simulation'], 
                            tau=CONFIG['SIMULATOR']['tau'])
            sim.reset()
        else:
            bot = ry.BotOp(C, useRealRobot=False)
            bot.sync(C, 2)
        C.view(VISUALIZE_VIEW)

        put_next_object = False
        for i in range(CONFIG['EXPERIMENT']['max_num_picks']):
            C.view(VISUALIZE_VIEW)
            if not SIM:
                bot = ry.BotOp(C, useRealRobot=False)
                bot.sync(C, 2)

            if SIM:
                sim.sync_objects(factor=1)
                _, _, points = sim.get_sim_pcl()
                
                
            else:
                image, depth, points = bot.getImageDepthPcl("topCamera")
                
            boundary_points = remove_boundary_points(points)

            pcloud= convert_to_set(points)
            C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
        
            C.view(VISUALIZE_VIEW)

        
            # grasps, pcl = request_card_processing(CONTACT_GRASPNET, pcloud , verbose=1)
            paths = None
            found_valid_paths = False
            for _ in range(EXPERIMENT_CONFIG['max_inference_attempts']):
                # bot.sync(C, 2)

                if CONFIG['EXPERIMENT']['run_remote_inference']:
                    print('running remote inference')
                    grasps, pcl = inference_client.request_inference(MODEL, pcloud)
                else: 
                    grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)

                experiment_log.log_inference_count()
                np.savez('grasps.npz', grasps=grasps)
                # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
                if VISUALIZE_BEST:
                    o3d_visualize(grasps[0], pcl)

                if not grasps_exist(grasps, experiment_log, CONFIG, i):
                    continue

                paths = planner.grasp_shake_plan(C, grasps, boundary_points=boundary_points, shake_plan=EXPERIMENT_CONFIG['shake_plan'])
                found_valid_paths = paths_valid(grasps, paths, i)
                if found_valid_paths:
                    break
                else:
                    continue
            
            if found_valid_paths:
                if SIM:
                    planner.sim_execute_grasp(sim, paths)
                    object_frame = C.getFrame(frame[0]).getPosition()
                    gripper_mesh = C.getFrame('l_gripper').getPosition()
                    pre_shake_offset = np.linalg.norm(object_frame-gripper_mesh)
                    planner.sim_execute_shake( sim, paths)
                    grasp_success = planner.evaluate_grasp_shake(C, frame, pre_shake_offset)
                    planner.sim_execute_gripper_open(sim)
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
        if SIM:
            sim.delete()
        else:
            del bot
        del C 
        time.sleep(2)
        summary.summary()
    summary.pickle_save(f"grasp_shake_experiment_{MODEL}_{TAG}__SEED{SEED}_{datetime.now().strftime('%Y%m%d_%H%M')}.pkl")

def headless_grasp_shake():
    disp = Display(visible=0, size=(1024, 768))
    disp.start()
    grasp_shake()
    disp.stop()
if __name__ == "__main__":
    if RUN_HEADLESS:
        headless_grasp_shake()
    else:
        grasp_shake()