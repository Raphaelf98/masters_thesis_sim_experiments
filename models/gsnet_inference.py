import os
import sys
import numpy as np
import argparse
from PIL import Image
import time
import scipy.io as scio
import torch
import open3d as o3d


BASE_DIR = os.path.dirname(os.path.abspath(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GSNET_DIR = os.path.join(ROOT_DIR, "graspness_implementation")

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
    def __init__(
        self,
        dataset_root="/home/raphael/thesis/graspness_implementation/graspnet",
        ckpt_dir="/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar",
        dump_dir="/home/raphael/thesis/model_playground/gsnet_log",
        seed_feat_dim=512,
        camera="realsense",
        num_point=15000,
        batch_size=1,
        voxel_size=0.005,
        collision_thresh=-1,
        voxel_size_cd=0.01,
        infer=True,
        vis=True,
        scene="0100",
        index="0000"
    ):
        self.dataset_root = dataset_root
        self.checkpoint_path = ckpt_dir
        self.dump_dir = dump_dir
        self.seed_feat_dim = seed_feat_dim
        self.camera = camera
        self.num_point = num_point
        self.batch_size = batch_size
        self.voxel_size = voxel_size
        self.collision_thresh = collision_thresh
        self.voxel_size_cd = voxel_size_cd
        self.infer = infer
        self.vis = vis
        self.scene = scene
        self.index = index
        if not os.path.exists(self.dump_dir):
            os.makedirs(self.dump_dir)
        
        self.net = GraspNet(seed_feat_dim=self.seed_feat_dim, is_training=False)
        print(f'Model has {sum(p.numel() for p in self.net.parameters() if p.requires_grad)} Parameters')
    
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.net.to(self.device)
        print("-> Initializing GSNetInference with checkpoint:", self.checkpoint_path)
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path)
        print("-> Loading checkpoint from:", self.checkpoint_path)
        try:
            self.net.load_state_dict(checkpoint['model_state_dict'])
        except:
          
            raise ValueError("Checkpoint Failed: ", checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch']
        print("-> loaded checkpoint %s (epoch: %d)" % (self.checkpoint_path, start_epoch))

        self.net.eval()
        print("-> GSNetInference initialized successfully.")
    def predict(self, pcl, visualize=False):

        if len(pcl) >= self.num_point:
            idxs = np.random.choice(len(pcl), self.num_point, replace=False)
        else:
            idxs1 = np.arange(len(pcl))
            idxs2 = np.random.choice(len(pcl), self.num_point - len(pcl), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = pcl[idxs]

        data_input = {'point_clouds': cloud_sampled.astype(np.float32),
                'coors': cloud_sampled.astype(np.float32) / self.voxel_size,
                'feats': np.ones_like(cloud_sampled).astype(np.float32),
                }
        
        batch_data = minkowski_collate_fn([data_input])
        # net = GraspNet(seed_feat_dim=self.seed_feat_dim, is_training=False)
        # print(f'Model has {sum(p.numel() for p in net.parameters() if p.requires_grad)} Parameters')
    
        # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # net.to(device)
        # # Load checkpoint
        # checkpoint = torch.load(self.checkpoint_path)
        # net.load_state_dict(checkpoint['model_state_dict'])
        # start_epoch = checkpoint['epoch']
        # print("-> loaded checkpoint %s (epoch: %d)" % (self.checkpoint_path, start_epoch))

        # net.eval()

        tic = time.time()

        for key in batch_data:
            if 'list' in key:
                for i in range(len(batch_data[key])):
                    for j in range(len(batch_data[key][i])):
                        batch_data[key][i][j] = batch_data[key][i][j].to(self.device)
            else:
                batch_data[key] = batch_data[key].to(self.device)
        # Forward pass
        with torch.no_grad():
            end_points = self.net(batch_data)
            grasp_preds = pred_decode(end_points)

        preds = grasp_preds[0].detach().cpu().numpy()
        gg = GraspGroup(preds)
        # collision detection
        if self.collision_thresh > 0:
            cloud = data_input['point_clouds']
            mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=self.voxel_size_cd)
            collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=self.collision_thresh)
            gg = gg[~collision_mask]

        # save grasps
        save_dir = os.path.join(self.dump_dir, self.scene, self.camera)
        save_path = os.path.join(save_dir, self.index + '.npy')
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        gg.save_npy(save_path)

        toc = time.time()
        print('inference time: %fs' % (toc - tic))

        pc = data_input['point_clouds']
        gg = np.load(os.path.join(self.dump_dir, self.scene, self.camera, self.index + '.npy'))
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
                'contact_pts': grasp.translation + grasp.depth
            })
        
        if visualize:
            # if gg.__len__() > 30:
            #     gg = gg[:30]
            grippers = gg.to_open3d_geometry_list()
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
            o3d.visualization.draw_geometries([cloud, *grippers])
            return uni_grasp_list, pc
        else:
            return uni_grasp_list, pc





    
