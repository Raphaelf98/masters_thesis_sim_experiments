import numpy as np


import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONTACT_DIR = os.path.join(os.path.dirname(ROOT_DIR), "contact_graspnet_pt")


DATA_PATH = CONTACT_DIR + "/shapenet/models"
sys.path.append(os.path.join(CONTACT_DIR+"/contact_grasp_net"))

sys.path.append(CONTACT_DIR)
from contact_grasp_net import config_parser

from contact_grasp_net.visualization_utils_o3d import visualize_grasps, show_image
from contact_grasp_net.checkpoint_io import CheckpointIO
from contact_grasp_net.data import load_available_input_data
from contact_grasp_net.contact_graspnet_predictor import GraspPredictor


class ContactGraspNetInference:
    def __init__(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--ckpt_dir', default='checkpoints/test_model', help='Log dir')
        parser.add_argument('--np_path', default='/test_data/7.npy', help='Input data: npz/npy file with keys either "depth" & camera matrix "K" or just point cloud "pc" in meters. Optionally, a 2D "segmap"')
        parser.add_argument('--K', default=None, help='Flat Camera Matrix, pass as "[fx, 0, cx, 0, fy, cy, 0, 0 ,1]"')
        parser.add_argument('--z_range', default=[0.1,0.2], help='Z value threshold to crop the input point cloud') #inactive
        parser.add_argument('--local_regions', action='store_true', default=True, help='Crop 3D local regions around given segments.')
        parser.add_argument('--filter_grasps', action='store_true', default=True,  help='Filter grasp contacts according to segmap.')
        parser.add_argument('--skip_border_objects', action='store_true', default=True,  help='When extracting local_regions, ignore segments at depth map boundary.')
        parser.add_argument('--forward_passes', type=int, default=1,  help='Run multiple parallel forward passes to mesh_utils more potential contact points.')
        parser.add_argument('--arg_configs', nargs="*", type=str, default=[], help='overwrite config parameters')
    
        parser.add_argument('--single_obj', action='store_true', default=False,  help='Grasps only for a single object.')
    
        FLAGS = parser.parse_args()
    
        MODEL_DIR =os.path.join(CONTACT_DIR,  str(FLAGS.ckpt_dir))
        #$\FLAGS.np_path = BASE_DIR + FLAGS.np_path
        global_config = config_parser.load_config_inference(MODEL_DIR, batch_size=FLAGS.forward_passes,arg_configs=FLAGS.arg_configs, save=True)

        print(global_config)
        self.grasp_estimator = self.cgn_create_model(global_config=global_config,
        ckpt_dir=MODEL_DIR)

    def cgn_create_model(self,
            global_config,
            ckpt_dir,
        ):
        # Build the model
        grasp_estimator = GraspPredictor(global_config)

        # Load the weights
        model_checkpoint_dir = os.path.join(ckpt_dir, 'checkpoints')
        checkpoint_io = CheckpointIO(checkpoint_dir=model_checkpoint_dir, model=grasp_estimator.model)
        try:
            load_dict = checkpoint_io.load('model_best.pt')
        except FileNotFoundError:
            print('No model checkpoint found')
            raise

        # os.makedirs('results', exist_ok=True)

        return grasp_estimator
    def predict(self,
            pcl,
            forward_passes=1, visualize=False
        ):

        pred_grasps_cam, scores, contact_pts, gripper_openings = self.grasp_estimator.predict_scene_grasps(
                    pcl, 
                    pc_segments={},
                    local_regions=False, 
                    filter_grasps=True, 
                    forward_passes=forward_passes
                    )

        print("pred_grasps_cam")
        for k,v in pred_grasps_cam.items():
            print(k, v.shape)
            for vv in v:
                pass
                #assert is_homogeneous_transformation_matrix(vv)
    

        # Reorder predicted grasps based on scores
        for key in pred_grasps_cam.keys():
            sorted_indices = np.argsort(scores[key])[::-1]
            scores[key] = scores[key][sorted_indices]
            pred_grasps_cam[key] = pred_grasps_cam[key][sorted_indices]
            gripper_openings[key] = gripper_openings[key][sorted_indices]
            # contact_pts[key] = contact_pts[key][sorted_indices]
        if visualize:
            self.visualize_grasps(pcl,pred_grasps_cam,scores)
        # grasps = {'pred_grasps_cam': pred_grasps_cam, 'scores':scores,'gripper_openings': gripper_openings}
        uni_grasp_list = []
        for key in pred_grasps_cam.keys():
            #TODO figure out depth, height, object_id
            grasp_array = pred_grasps_cam[key]
            scores_array = scores[key]
            gripper_openings_array = gripper_openings[key]

            for i in range(len(grasp_array)):
                uni_grasp_list.append({
                        'depth': 0.1034,
                        'height': None,
                        'object_id': key, #likely key is associated with grasps generated for differenet segmentation domains
                        'rotation': grasp_array[i][:3,:3],
                        'score': scores_array[i],
                        'translation': grasp_array[i][:3,3],
                        'width': gripper_openings_array[i]
                    })
        return  uni_grasp_list,pcl
    
    def visualize_grasps(self,pcloud,pred_grasps_dict,scores_dict):
        
        visualize_grasps(
        pcloud, 
        pred_grasps_dict, 
        scores_dict, 
        plot_opencv_cam=True, 
        pc_colors=np.tile(np.array([255, 0, 0]), (pcloud.shape[0],1)),
        gripper_openings=None)

# ContactGraspNetInference()