import numpy as np


import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONTACT_DIR = os.path.join(ROOT_DIR, "contact_former")


DATA_PATH = CONTACT_DIR + "/shapenet/models"
sys.path.append(os.path.join(CONTACT_DIR+"/contact_grasp_net"))

sys.path.append(CONTACT_DIR)
from contact_grasp_net import config_parser

from contact_grasp_net.visualization_utils_o3d import visualize_grasps, show_image
from contact_grasp_net.checkpoint_io import CheckpointIO
from contact_grasp_net.data import load_available_input_data
from contact_grasp_net.contact_graspnet_predictor import GraspPredictor
import importlib.util


class ContactFormerInference:
    def __init__(
        self,
        name: str = 'ptv2',
        ckpt_dir: str = '/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval',
        np_path: str = '/test_data/7.npy',
        config_file: str = 'transformer_config.yaml',
        K: list[float] = None,
        z_range: list[float] = [0.1, 0.2],  # inactive
        local_regions: bool = True,
        filter_grasps: bool = True,
        skip_border_objects: bool = True,
        forward_passes: int = 1,
        single_obj: bool = False,
    ):
        self.name = name
        self.ckpt_dir = ckpt_dir
        self.np_path = np_path
        self.K = K
        self.z_range = z_range
        self.local_regions = local_regions
        self.filter_grasps = filter_grasps
        self.skip_border_objects = skip_border_objects
        self.forward_passes = forward_passes
        self.single_obj = single_obj
    
        MODEL_DIR =os.path.join(CONTACT_DIR,  self.ckpt_dir)
        #$\FLAGS.np_path = BASE_DIR + FLAGS.np_path
        global_config = config_parser.load_config_inference(MODEL_DIR, config_file=config_file, batch_size=self.forward_passes , save=True)
        model_file_path = os.path.join(self.ckpt_dir, 'conatact_graspnet_model.py')
        if os.path.exists(model_file_path):
            spec = importlib.util.spec_from_file_location("checkpoiont_model", model_file_path)
            conatact_graspnet_model = importlib.util.module_from_spec(spec)
            sys.modules["checkpoiont_model"] = conatact_graspnet_model
            spec.loader.exec_module(conatact_graspnet_model)
            print(f'Using model file: {self.name}')
            if self.name == 'ptv2':
                self.ContactGraspNet = conatact_graspnet_model.ContactGraspNetPtV2
            elif self.name == 'ptv3':
                self.ContactGraspNet = conatact_graspnet_model.ContactGraspNetPtV3
        else:
            raise ValueError(f'No model file found under {model_file_path}')
        print(global_config)
        self.grasp_estimator = self.cgn_create_model(global_config=global_config,
        ckpt_dir=MODEL_DIR)

    def cgn_create_model(self,
            global_config,
            ckpt_dir,
        ):
        # Build the model
        grasp_estimator = GraspPredictor(global_config, self.ContactGraspNet)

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
            forward_passes=1, boundary_pts=None, visualize=False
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
            if len(pred_grasps_cam[key]) <= 1:
                if len(pred_grasps_cam[key]) == 1:
                    gripper_openings[key] = [gripper_openings[key]] 
                    continue
                continue
            sorted_indices = np.argsort(scores[key])[::-1]
            scores[key] = scores[key][sorted_indices]
            pred_grasps_cam[key] = pred_grasps_cam[key][sorted_indices]
            gripper_openings[key] = gripper_openings[key][sorted_indices]
            contact_pts[key] = contact_pts[key][sorted_indices]
            # contact_pts[key] = contact_pts[key][sorted_indices]
        if boundary_pts is not None:
            pred_grasps_cam, scores = self.remove_boundary_grasps(pred_grasps_cam,scores, boundary_pts)
        if visualize:
            self.visualize_grasps(pcl,pred_grasps_cam,scores)
        # grasps = {'pred_grasps_cam': pred_grasps_cam, 'scores':scores,'gripper_openings': gripper_openings}
        uni_grasp_list = []
        for key in pred_grasps_cam.keys():
            #TODO figure out depth, height, object_id
            grasp_array = pred_grasps_cam[key]
            scores_array = scores[key]
            gripper_openings_array = gripper_openings[key]
            contact_pts_array = contact_pts[key]

            for i in range(len(grasp_array)):
                uni_grasp_list.append({
                        'depth': 0.1034,
                        'height': None,
                        'object_id': key, #likely key is associated with grasps generated for differenet segmentation domains
                        'rotation': grasp_array[i][:3,:3],
                        'score': scores_array[i],
                        'translation': grasp_array[i][:3,3],
                        'width': gripper_openings_array[i],
                        'contact_pts': contact_pts_array[i]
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