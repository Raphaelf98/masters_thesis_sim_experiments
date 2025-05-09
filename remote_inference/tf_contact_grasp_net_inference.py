import zmq
import pickle
import argparse
import os
import sys
REMOTE_INFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(REMOTE_INFERENCE_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")

sys.path.append(EXPERIMENT_DIR)
from models.tf_contact_grasp_net_inference import TFContactGraspNetInference  # Adjust if needed

import zmq
import pickle
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=6002)
parser.add_argument('--ckpt_dir', default='/home/raphael/thesis/contact_graspnet/checkpoints/scene_test_2048_bs3_hor_sigma_001', help='Log dir [default: checkpoints/scene_test_2048_bs3_hor_sigma_001]')
parser.add_argument('--port', type=int, default=5555)
parser.add_argument('--name', type=str, default="noname")
parser.add_argument('--config_file', type=str, default="no config")
args = parser.parse_args()

context = zmq.Context()
socket = context.socket(zmq.REP)
# socket.setsockopt(zmq.LINGER, 0) 
socket.bind(f"tcp://127.0.0.1:{args.port}")
print(f"CKPT DIR {args.ckpt_dir}")
model = TFContactGraspNetInference(args.ckpt_dir)

while True:
    request = socket.recv()
    data = pickle.loads(request)
    pcd = data['point_cloud']
    boundary = data.get('boundary_pts', None)
    reply = model.predict(pcd, boundary_pts=boundary)
    # reply = {
    #         'model_identifier': "OriginalContactGraspNet",
    #         'grasps': grasps,
    #         'point_cloud': pcl
    #     }
    socket.send(pickle.dumps(reply))