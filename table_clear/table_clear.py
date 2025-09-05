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
from pyvirtualdisplay import Display


import os
import argparse
import sys
import h5py

import robotic as ry

TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")


sys.path.append(EXPERIMENT_DIR)
sys.path.append(os.path.dirname(EXPERIMENT_DIR))
print(sys.path)
from utils.shapenet import ShapenetSceneBuilder
from utils.grasp_planner import GraspPlanner
from utils.utils import *
from dataclasses import dataclass
from utils.remote_client import RemoteModelClient
from utils.simulator import Simulator
from utils.summary import Summary
from utils.summary import ExperimentLog
from utils.log import setup_logger
CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR,"table_clear_experiment.yaml"))


PHYSIX = CONFIG['PHYSX']
BOTSIM = CONFIG['BOTSIM']
RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
SIM = CONFIG['EXPERIMENT']['run_as_simulation']
def set_ry_params(PHYSIX, BOTSIM):
    ry.params_clear()
    ry.params_add(PHYSIX)
    ry.params_add(BOTSIM)
    ry.params_print()
set_ry_params(PHYSIX, BOTSIM)

def table_clear():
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
    CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR,"table_clear_experiment.yaml"))
    SHAPENET_CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR,"table_clear_scenes.yaml"))
    # MODEL = CONFIG['MODEL']['name']
    # MODEL_CKPT = CONFIG['MODEL']['ckpt_dir']
    # CONFIG_FILE = CONFIG['MODEL']['config_file']
    MODEL= FLAGS.model
    MODEL_CKPT= FLAGS.ckpt
    CONFIG_FILE= FLAGS.config_file
    RESULTS_DIR= FLAGS.results_dir
    TAG= FLAGS.exp_tag
    SEED = FLAGS.seed

    timestamp = datetime.now().strftime("%d%m%Y_%H%M")
    log_file = os.path.join(RESULTS_DIR, f"table_clear_experiment_{MODEL}_{TAG}_{timestamp}.log")
    setup_logger(log_file)

    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    
    
    PHYSIX = CONFIG['PHYSX']
    BOTSIM = CONFIG['BOTSIM']
    
    EXPERIMENT_CONFIG = CONFIG['EXPERIMENT']
    SCENES = SHAPENET_CONFIG["SCENES"]['scenes']
    EXPERIMENT = CONFIG['EXPERIMENT']
    if not CONFIG['EXPERIMENT']['run_remote_inference']:
        import torch
        if torch.cuda.is_available():
            print("CUDA is available! ")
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
    object_settings = SHAPENET_CONFIG["OBJECTS"]

    builder = ShapenetSceneBuilder(DATA_PATH,SHAPENET_CONFIG,seed=SEED)
    summary = Summary(log_dir=RESULTS_DIR, model=MODEL, checkpoint=MODEL_CKPT)

    if EXPERIMENT_CONFIG['init_workspace_online'] and not SIM:
        C = ry.Config()
        
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
    
        builder.initialize_workspace(C,bot=bot)
        # 
        del bot
        del C
    else:
        
        ws_coors_I = builder.initialize_workspace_offline()
    for name, scene in SCENES.items():
        experiment_log = ExperimentLog()

       
        C = ry.Config()
        
        planner = GraspPlanner(C,CONFIG, MODEL=MODEL, log=experiment_log)

        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        C.delFrame('panda_collCameraWrist')
        set_ry_params(PHYSIX, BOTSIM)

        builder.place_multiple_objects(scene)
        builder.render_scene()
        frames = builder.add_objects_to_scene(C, set_contact=True)
        
        scene_data= builder.log_scene_details(SCENES[name])
        experiment_log.log_scene_data(scene_data)
        builder.delete_scene()
      
        C.view(False)
        if SIM:
            sim = Simulator(C, cam_frame= C.getFrame("topCamera"), 
                            real_time_sim=CONFIG['SIMULATOR']['run_realtime_simulation'], 
                            tau=CONFIG['SIMULATOR']['tau'])
            sim.reset()
        else:
            bot = ry.BotOp(C, useRealRobot=False)
            bot.sync(C, 2)

        C.view(VISUALIZE_VIEW)
        number_of_objects = len(frames)
        for i in range(number_of_objects+EXPERIMENT_CONFIG['extra_grasp_attempts']):
            
            if SIM:
                sim.sync_objects(factor=5)
                _, _, points = sim.get_sim_pcl()
                
                
            else:
                time.sleep(2)
                _, _, points = bot.getImageDepthPcl("topCamera")
                

            boundary_points = remove_boundary_points(points)
            pcloud= convert_to_set(points)
            C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
            
            C.view(VISUALIZE_VIEW)
            
            
            for i in range(EXPERIMENT_CONFIG['max_inference_attempts']):
                if not SIM:
                    bot.sync(C, 2)

                if CONFIG['EXPERIMENT']['run_remote_inference']:
                    print('running remote inference')
                    grasps, pcl = inference_client.request_inference(MODEL, pcloud)
                    if grasps == 'status':
                        print('Error in inference')
                        continue
                else: 
                    grasps, pcl = model.predict(pcloud, visualize=VISUALIZE_CANDIDATES)
                experiment_log.log_inference_count()

                # np.savez('grasps.npz', grasps=grasps)
                # grasps = np.load('grasps.npz', allow_pickle=True)['grasps']\
                if VISUALIZE_BEST:
                    o3d_visualize(grasps[0], pcl)
                if len(grasps)==0:
                    print("No grasps found")
                    continue
                else:
                    print("Grasps found")
                    path1, path2, path3, path4, _ = planner.table_clear_plan(C, grasps, drop_position= EXPERIMENT['drop_position'],mode_switch_frames= frames, boundary_points= boundary_points)
                
                if path1 is None or path2 is None or path3 is None or path4 is None:
                    print('running inference again')
                    continue
                C.view(VISUALIZE_VIEW)
                if SIM:
                    planner.sim_execute_table_clears( sim, path1, path2, path3)
                    frames, remove_frame = planner.evaluate_table_clear_grasp(C,frames, threshold=EXPERIMENT['success_threshold'])
                    planner.sim_execute_table_drop( sim, path4)
                    sim.sync_objects(factor=1)
                    sim.reset()
                    break
                else:
                    planner.execute_table_clear(C, bot, path1, path2, path3, path4)
                    time.sleep(2)
                    frames, remove_frame = planner.evaluate_table_clear_grasp(C,frames, threshold=EXPERIMENT['success_threshold'])
                    planner.execute_table_drop(C, bot, path4)
                    break
                    # if remove_frame is not None:
                    #     C.delFrame(remove_frame)
                        
                    
                  
            experiment_log.log_grasp_count_per_scene()
        summary.add_experiment(experiment_log)
        if SIM:
            sim.delete()
        else:
            del bot
        del C 
        time.sleep(2)
    summary.summary()
    summary.pickle_save(f"table_clear_experiment_{MODEL}_{TAG}_SEED{SEED}_{datetime.now().strftime('%Y%m%d_%H%M')}.pkl")

def headless_table_clear():
    disp = Display(visible=0, size=(1024, 768))
    disp.start()
    table_clear()
    disp.stop()
if __name__ == "__main__":
    if RUN_HEADLESS:
        headless_table_clear()
    else:
        table_clear()
    