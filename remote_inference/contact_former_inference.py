import zmq
import pickle
import argparse
import os
import sys
REMOTE_INFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(REMOTE_INFERENCE_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")

sys.path.append(EXPERIMENT_DIR)
from models.contact_former_inference import ContactFormerInference  # Adjust if needed



parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=5555)
args = parser.parse_args()

context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind(f"tcp://127.0.0.1:{args.port}")

launch_msg = pickle.loads(socket.recv())
ckpt_dir = launch_msg.get('ckpt_dir')
name = launch_msg.get('name')
config_file = launch_msg.get('config_file')

print(f"[Server] Received launch config: name={name}, ckpt_dir={ckpt_dir}, config_file={config_file}")

model = ContactFormerInference(name=name, ckpt_dir=ckpt_dir, config_file=config_file)

while True:
    request = socket.recv()
    data = pickle.loads(request)
    pcd = data['point_cloud']
    boundary = data.get('boundary_pts', None)
    reply = model.predict(pcd)
    # reply = {
    #         'model_identifier': "ContactFormer",
    #         'grasps': result[0],
    #         'point_cloud': result[1]
    #     }
    socket.send(pickle.dumps(reply))