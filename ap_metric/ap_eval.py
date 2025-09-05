
import numpy as np
import os
import argparse
import sys

import torch

import os
import argparse
import sys
from scipy.spatial.transform import Rotation as R
import importlib.util


AP_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(AP_DIR)
THESIS_DIR = os.path.dirname(EXPERIMENT_DIR)
ROOT_DIR = os.path.dirname(THESIS_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
sys.path.append(ROOT_DIR)
sys.path.append(THESIS_DIR)
sys.path.append(EXPERIMENT_DIR)

from graspnetAPI import GraspGroup, GraspNetEval
from torch.utils.data import DataLoader
from graspnet_dataset import GraspNetDataset
from graspness_implementation.graspness_utils import collision_detector

def dynamic_import(model_name, module_name, experiment_dir):
    """
    Dynamically imports a model inference class based on the model name.

    :param model_name: The model identifier (e.g., 'ContactGraspNetInference' or 'GSNetInference').
    :param module_name: The module filename without '.py' (e.g., 'contact_grasp_net_inference').
    :param experiment_dir: The base directory where the module file is located.
    :return: The dynamically imported model class.
    """
    model_file_path = os.path.join(experiment_dir, f"{module_name}.py")
    
    if os.path.exists(model_file_path):
        spec = importlib.util.spec_from_file_location(module_name, model_file_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        if hasattr(module, model_name):
            print(f"Using {model_name} from {module_name}")
            return getattr(module, model_name)
        else:
            raise ImportError(f"Model class '{model_name}' not found in module '{module_name}'")
    else:
        raise FileNotFoundError(f"Model file '{model_file_path}' not found.")
def QuaternionProduct(q1, q2):

    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2

    return np.array([w, x, y, z])
def convert_cgn_to_gsnet(R_cgn: np.ndarray) -> np.ndarray:
    """
    ContactGraspNet (Z-forward, Y-up) ➜ GSNet (X-forward, Z-up)
    using pure-quaternion arithmetic.
    """
    # --- 1.  Constant offset CGN ➜ GSNet as a quaternion -------------
    q_offset = R.from_euler('zyx', [-90, 0, 90], degrees=True).as_quat()

    # --- 2.  Quaternion that came with the CGN pose ------------------
    q_cgn = R.from_matrix(R_cgn).as_quat()

    # --- 3.  Apply the offset *after* the CGN rotation ---------------
    # r_gsnet = r_offset * r_cgn  (SciPy’s Rotation multiplication rule)
    q_gsnet = QuaternionProduct(q_offset, q_cgn)
    # q_gsnet = QuaternionProduct(q_cgn, q_offset )
    # --- 4.  Back to a rotation matrix -------------------------------
    return R.from_quat(q_gsnet).as_matrix()

def pred_decode(uni_grasp_list):
    grasp_array = []

    for grasp in uni_grasp_list:
        score = grasp['score']
        width = grasp['width']
        height = grasp['height'] if grasp['height'] is not None else 0.02
        depth = 0.0548  # Standard depth parameter for GSNet
        
        # ISOLATED TRANSLATION ADJUSTMENT:
        # 1. Get original data
        rotation_orig = grasp['rotation']  # Original rotation matrix
        translation_orig = grasp['translation'].copy()  # Original translation vector
        
        # 2. Calculate offset in original coordinate system
        gripper_offset = 0.1034 - depth  # Difference between coordinate systems
        
 
        # Convert rotation matrix first
        rotation_gsnet = convert_cgn_to_gsnet(rotation_orig)
        approach_vector = rotation_gsnet[:, 0]  # GSNet approach = X

        # Offset along the correct approach direction
        translation = translation_orig + gripper_offset * approach_vector
        rotation = rotation_gsnet.reshape(9)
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


def save_grasps_to_dumpdir(grasps, dir, scene_list, batch_idx, batch_size, collision_thresh):
    

    if batch_size > 1:
        raise NotImplementedError("Batch size > 1 is not implemented")
    for i in range(batch_size):
        grasp_preds = pred_decode(grasps)
        data_idx = batch_idx * batch_size + i
        preds = grasp_preds
        gg = GraspGroup(preds)
        # collision detection
        if collision_thresh > 0:
            cloud = test_dataset.get_data(data_idx, return_raw_cloud=True)
            mfcdetector = collision_detector.ModelFreeCollisionDetector(cloud, voxel_size=0.005)
            collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=collision_thresh)
            gg = gg[~collision_mask]
        # save grasps
        save_dir = os.path.join(dir, scene_list[data_idx], "realsense")
        save_path = os.path.join(save_dir, str(data_idx % 256).zfill(4) + '.npy')
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        gg.save_npy(save_path)
def evaluate(dataset_root, dump_dir, split, scene_ids):
   
         
    ge = GraspNetEval(root=dataset_root, camera='realsense', split=split)
    res = ge.parallel_eval_scenes(scene_ids = scene_ids , dump_folder = dump_dir)
    ap = np.mean(res)
    print('\nEvaluation Result:\n----------\n{}, AP Seen={}'.format("realsense", ap))
    save_dir = os.path.join(dump_dir, 'ap_realsense.npy')
    np.save(save_dir, res)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Table Clear Experiment')
    parser.add_argument('--dataset_root', default=None, required=True)
    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--infer', action='store_true', default=False)
    parser.add_argument('--eval', action='store_true', default=False)
    parser.add_argument('--model', type=str, default='GSNet', choices=['GSNet', 'ContactGraspNet', 'ContactFormer', 'OriginalContactGraspNet'],
                        help='Model to use for training and evaluation')
    parser.add_argument('--ckpt', type=str, required=False,
                        help='Path to model checkpoint')
    parser.add_argument('--config_file', type=str, required=False,
                        help='Config file for the model')
    parser.add_argument('--results_dir', type=str, required=False,
                        help='Results directory to save the results')
    parser.add_argument('--collision_thresh', type=float, default=0.01,                         
                        help='Collision Threshold in collision detection [default: 0.01]') 
    parser.add_argument('--exp_tag', type=str, default='',
                        help='Tag for results directory')
    parser.add_argument('--visualize', type=str, default=True,
                        help='Tag for results directory')
    parser.add_argument('--batch_size', type=str, default=1,
                        help='Tag for results directory')
    parser.add_argument('--split', default=None, required=True)

    FLAGS = parser.parse_args()
  
    MODEL= FLAGS.model
    MODEL_CKPT= FLAGS.ckpt
    CONFIG_FILE= FLAGS.config_file
    RESULTS_DIR= FLAGS.results_dir
    TAG= FLAGS.exp_tag
    VISUALIZE_CANDIDATES= FLAGS.visualize
    BATCH_SIZE= FLAGS.batch_size
    COLLISION_THRESH= FLAGS.collision_thresh
    EVAL_SPLIT= FLAGS.split
    model_object = None
    if FLAGS.infer:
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
            model_object = dynamic_import("TFContactGraspNetInference", "tf_contact_grasp_net_inference", MODEL_DIR)
        if model_object and MODEL == 'GSNet':
            model = model_object(ckpt_dir=MODEL_CKPT)
            CKPT_LOG_DIR = os.path.dirname(MODEL_CKPT)
        else:
            model = model_object(ckpt_dir=MODEL_CKPT, config_file=CONFIG_FILE)
            CKPT_LOG_DIR = MODEL_CKPT

        test_dataset = GraspNetDataset(FLAGS.dataset_root, split=EVAL_SPLIT, camera='realsense', num_points=20000,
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
            grasps, pcl = model.predict(pcl[0].cpu().numpy(), visualize=True) 
            save_grasps_to_dumpdir(grasps, RESULTS_DIR, scene_list, batch_idx, BATCH_SIZE, COLLISION_THRESH)
    elif FLAGS.eval:
        if FLAGS.debug:
            scene_ids=[100]
        else:
            scene_ids = list(range(100, 130)) # eval novel scenes
        evaluate(FLAGS.dataset_root, RESULTS_DIR,EVAL_SPLIT, scene_ids )
    else:
        print('inference or evaluation')