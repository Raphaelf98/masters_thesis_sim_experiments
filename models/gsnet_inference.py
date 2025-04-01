import os
import sys
import numpy as np
import argparse
from PIL import Image
import time
import scipy.io as scio
import torch
import open3d as o3d

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GSNET_DIR = os.path.join(os.path.dirname(ROOT_DIR), "graspness_implementation")

MODEL_DIR= os.path.join(GSNET_DIR,"/log/log_kn/minkuresunet_epoch10.tar")
DATA_PATH = GSNET_DIR + "/shapenet/models"
sys.path.append(GSNET_DIR)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'utils'))
from graspnetAPI.graspnet_eval import GraspGroup
from models.graspnet import GraspNet, pred_decode
from dataset.graspnet_dataset import minkowski_collate_fn
from graspness_utils.collision_detector import ModelFreeCollisionDetector
from graspness_utils.data_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask

from dataclasses import dataclass

@dataclass
class UniversalGrasp:
        depth :float
        height :float
        object_id :int
        rotation : np.ndarray
        score :float
        translation : np.ndarray
        width :float

class GSNetInference:
    def __init__(self, ckpt_dir):
        parser = argparse.ArgumentParser()
        parser.add_argument('--dataset_root', default='/home/raphael/thesis/graspness_implementation/graspnet')
        parser.add_argument('--checkpoint_path', default='/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar')
        parser.add_argument('--dump_dir', help='Dump dir to save outputs', default='/home/raphael/thesis/model_playground/gsnet_log')
        parser.add_argument('--seed_feat_dim', default=512, type=int, help='Point wise feature dim')
        parser.add_argument('--camera', default='realsense', help='Camera split [realsense/kinect]')
        parser.add_argument('--num_point', type=int, default=15000, help='Point Number [default: 15000]')
        parser.add_argument('--batch_size', type=int, default=1, help='Batch Size during inference [default: 1]')
        parser.add_argument('--voxel_size', type=float, default=0.005, help='Voxel Size for sparse convolution')
        parser.add_argument('--collision_thresh', type=float, default=-1,
                            help='Collision Threshold in collision detection [default: 0.01]')
        parser.add_argument('--voxel_size_cd', type=float, default=0.01, help='Voxel Size for collision detection')
        parser.add_argument('--infer', action='store_true', default=True)
        parser.add_argument('--vis', action='store_true', default=True)
        parser.add_argument('--scene', type=str, default='0100')
        parser.add_argument('--index', type=str, default='0000')
        self.cfgs = parser.parse_args()

# ------------------------------------------------------------------------- GLOBAL CONFIG BEG
        if not os.path.exists(self.cfgs.dump_dir):
            os.mkdir(self.cfgs.dump_dir)

    def predict(self, pcl, visualize=False):

        if len(pcl) >= self.cfgs.num_point:
            idxs = np.random.choice(len(pcl), self.cfgs.num_point, replace=False)
        else:
            idxs1 = np.arange(len(pcl))
            idxs2 = np.random.choice(len(pcl), self.cfgs.num_point - len(pcl), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = pcl[idxs]

        data_input = {'point_clouds': cloud_sampled.astype(np.float32),
                'coors': cloud_sampled.astype(np.float32) / self.cfgs.voxel_size,
                'feats': np.ones_like(cloud_sampled).astype(np.float32),
                }
        
        batch_data = minkowski_collate_fn([data_input])
        net = GraspNet(seed_feat_dim=self.cfgs.seed_feat_dim, is_training=False)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net.to(device)
        # Load checkpoint
        checkpoint = torch.load(self.cfgs.checkpoint_path)
        net.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch']
        print("-> loaded checkpoint %s (epoch: %d)" % (self.cfgs.checkpoint_path, start_epoch))

        net.eval()
        tic = time.time()

        for key in batch_data:
            if 'list' in key:
                for i in range(len(batch_data[key])):
                    for j in range(len(batch_data[key][i])):
                        batch_data[key][i][j] = batch_data[key][i][j].to(device)
            else:
                batch_data[key] = batch_data[key].to(device)
        # Forward pass
        with torch.no_grad():
            end_points = net(batch_data)
            grasp_preds = pred_decode(end_points)

        preds = grasp_preds[0].detach().cpu().numpy()
        gg = GraspGroup(preds)
        # collision detection
        if self.cfgs.collision_thresh > 0:
            cloud = data_input['point_clouds']
            mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=self.cfgs.voxel_size_cd)
            collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=self.cfgs.collision_thresh)
            gg = gg[~collision_mask]

        # save grasps
        save_dir = os.path.join(self.cfgs.dump_dir, self.cfgs.scene, self.cfgs.camera)
        save_path = os.path.join(save_dir, self.cfgs.index + '.npy')
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        gg.save_npy(save_path)

        toc = time.time()
        print('inference time: %fs' % (toc - tic))

        pc = data_input['point_clouds']
        gg = np.load(os.path.join(self.cfgs.dump_dir, self.cfgs.scene, self.cfgs.camera, self.cfgs.index + '.npy'))
        gg = GraspGroup(gg)
        gg = gg.nms()
        gg = gg.sort_by_score()
        uni_grasp_list = []
        for grasp in gg:
            uni_grasp_list.append({
                'depth': grasp.depth,
                'height': grasp.height,
                'object_id': grasp.object_id,
                'rotation': grasp.rotation_matrix,
                'score': grasp.score,
                'translation': grasp.translation,
                'width': grasp.width,
                'contact_pts': grasp.translation
            })
        
        if visualize:
            if gg.__len__() > 30:
                gg = gg[:30]
            grippers = gg.to_open3d_geometry_list()
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
            o3d.visualization.draw_geometries([cloud, *grippers])
            return uni_grasp_list, pc
        else:
            return uni_grasp_list, pc





    
