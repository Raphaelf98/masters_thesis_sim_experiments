import os
import sys
import argparse
import numpy as np
import time
import glob
import cv2
BASE_DIR = os.path.dirname(os.path.abspath(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONTACT_DIR = os.path.join(ROOT_DIR, "contact_graspnet")

sys.path.append(os.path.join(CONTACT_DIR ,"contact_grasp_net"))
sys.path.append(CONTACT_DIR)

import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
# physical_devices = tf.config.experimental.list_physical_devices('GPU')
# tf.config.experimental.set_memory_growth(physical_devices[0], True)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"Error setting memory growth: {e}")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR))
from contact_graspnet import config_utils
# import config_utils
from contact_graspnet.data import regularize_pc_point_count, depth2pc, load_available_input_data

from contact_graspnet.contact_grasp_estimator import GraspEstimator
from contact_graspnet.visualization_utils import visualize_grasps, show_image

class TFContactGraspNetInference:
    def __init__(self,  ckpt_dir: str, config_file: str = None):
        
        self.checkpoint_dir = ckpt_dir
        self.global_config = config_utils.load_config(self.checkpoint_dir, batch_size=1)
        
        
         # Build the model
        self.grasp_estimator = GraspEstimator(self.global_config)
        self.grasp_estimator.build_network()

        # Add ops to save and restore all the variables.
        saver = tf.train.Saver(save_relative_paths=True)

        # Create a session
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        config.allow_soft_placement = True
        self.sess = tf.Session(config=config)

        # Load weights
        self.grasp_estimator.load_weights(self.sess, saver, self.checkpoint_dir, mode='test')

    def remove_boundary_grasps(self, pred_grasps_cam,scores, boundary_pts, threshold=0.05):
        print('Removing boundary grasps...')
        
        for key in pred_grasps_cam.keys():
            filtered_indices = []
            grasp_array = pred_grasps_cam[key]
            for i in range(len(grasp_array)):
                if np.any(np.linalg.norm(grasp_array[i][:3,3] - boundary_pts, axis=1) < threshold):
                    continue
                filtered_indices.append(i)
            pred_grasps_cam[key] = pred_grasps_cam[key][filtered_indices]
            scores[key] = scores[key][filtered_indices]
        return pred_grasps_cam, scores
    
    def predict(self, pc_full, boundary_pts=None, visualize=False):
        """
        Predict 6-DoF grasp distribution for given model and input data

        :param global_config: config.yaml from checkpoint directory
        :param checkpoint_dir: checkpoint directory
        :param input_paths: .png/.npz/.npy file paths that contain depth/pointcloud and optionally intrinsics/segmentation/rgb
        :param K: Camera Matrix with intrinsics to convert depth to point cloud
        :param local_regions: Crop 3D local regions around given segments. 
        :param skip_border_objects: When extracting local_regions, ignore segments at depth map boundary.
        :param filter_grasps: Filter and assign grasp contacts according to segmap.
        :param segmap_id: only return grasps from specified segmap_id.
        :param z_range: crop point cloud at a minimum/maximum z distance from camera to filter out outlier points. Default: [0.2, 1.8] m
        :param forward_passes: Number of forward passes to run on each point cloud. Default: 1
        """

       
        print('Generating Grasps...')
        pred_grasps_cam, scores, contact_pts, gripper_openings = self.grasp_estimator.predict_scene_grasps(self.sess, pc_full) 


        # Visualize results     
        

        for key in pred_grasps_cam.keys():
            sorted_indices = np.argsort(scores[key])[::-1]
            scores[key] = scores[key][sorted_indices]
            pred_grasps_cam[key] = pred_grasps_cam[key][sorted_indices]
            if isinstance(gripper_openings[key], np.ndarray) and gripper_openings[key].ndim > 0:
                gripper_openings[key] = gripper_openings[key][sorted_indices]
            else:
                gripper_openings[key] = np.array([gripper_openings[key]])  # ensure it's always an array
            gripper_openings[key] = gripper_openings[key][sorted_indices]

        uni_grasp_list = []
        if boundary_pts is not None:
            pred_grasps_cam, scores = self.remove_boundary_grasps(pred_grasps_cam,scores, boundary_pts)
        if visualize:     
            visualize_grasps(pc_full, pred_grasps_cam, scores, plot_opencv_cam=True, pc_colors=None)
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
        
        return  uni_grasp_list , pc_full
        
import pickle
import subprocess
def predict(pc_full, visualize=False):
        # Save point cloud
    with open("input_pc.pkl", "wb") as f:
        pickle.dump(pc_full, f)

    # Run TF 1.x model in subprocess
    result = subprocess.run([
        "/home/raphael/miniconda3/envs/original_contact_graspnet_env/bin/python",
        "/home/raphael/thesis/thesis_experiments/tf_contact_grasp_net_inference.py",
        "input_pc.pkl",
        "output_grasps.pkl",
        "/home/raphael/thesis/contact_graspnet/checkpoints/scene_test_2048_bs3_hor_sigma_001"
    ], check=True)

    # Load predicted grasps
    with open("output_grasps.pkl", "rb") as f:
        result_data = pickle.load(f)

    grasps = result_data['grasps']
    pc_out = result_data['pc']
    return grasps, pc_out

def main(input_path, output_path, ckpt_dir):
        # Load input point cloud
        with open(input_path, "rb") as f:
            pc = pickle.load(f)

        # Create inference model
        model = TFContactGraspNetInference(ckpt_dir)

        # Run prediction
        grasps, pc_out = model.predict(pc, visualize=False)

        # Save output
        with open(output_path, "wb") as f:
            pickle.dump({'grasps': grasps, 'pc': pc_out}, f)

if __name__ == "__main__":
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    ckpt_dir = sys.argv[3]
    main(input_path, output_path, ckpt_dir)