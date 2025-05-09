import zmq
import pickle
import argparse
import os
import sys
REMOTE_INFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(REMOTE_INFERENCE_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")

sys.path.append(EXPERIMENT_DIR)
from models.gsnet_inference import GSNetInference  # Adjust if needed


parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=5555)
parser.add_argument('--name', type=str, default="noname")
parser.add_argument('--ckpt_dir', type=str, default="no ckpt")
parser.add_argument('--config_file', type=str, default="no config")
args = parser.parse_args()

context = zmq.Context()
socket = context.socket(zmq.REP)

try:
    socket.bind(f"tcp://127.0.0.1:{args.port}")
    print(f"[Server] Bound to port {args.port}")
except zmq.ZMQError as e:
    print(f"[ERROR] Failed to bind ZMQ socket: {e}")
    sys.exit(1)

try:
    
    model = GSNetInference() 
    raise "model initialized"
    print("[Server] GSNetInference model initialized.")
except Exception as e:
    print(f"[ERROR] Failed to initialize GSNetInference model: {e}")
    sys.exit(1)

while True:
    print("[Server] Waiting for input...")
    try:
        request = socket.recv()
        print("[Server] Received data.")
        data = pickle.loads(request)
        pcd = data['point_cloud']
        print(f"[Server] Running GSNet inference on {len(pcd)} points...")
        reply = model.predict(pcd)
        socket.send(pickle.dumps(reply))
    except Exception as e:
        print(f"[ERROR] Inference failed: {e}")
        socket.send(pickle.dumps({'status': 'error', 'message': str(e)}))