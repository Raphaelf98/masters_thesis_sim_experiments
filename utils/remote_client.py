
import zmq
import pickle

# Static port mapping (must match what's in the server/launcher)
MODEL_PORTS = {
    0: 5556,  # TFContactGraspNet
    1: 5557,  # GSNet
    2: 5558,  # ContactGraspNet
    3: 5559,  # ContactFormer
}

class RemoteModelClient:
    def __init__(self, launcher_port=5555, server_host="127.0.0.1"):
        self.launcher_address = f"tcp://{server_host}:{launcher_port}"
        self.server_host = server_host  # needed to build zmq addresses

    # def launch_model_server(self, model_id):
    #     """
    #     Ask the launcher to ensure the model is running.
    #     """
    #     if model_id == 'OriginalContactGraspNet':
    #         model_id = 0
    #     elif model_id == 'GSNet':
    #         model_id = 1
    #     elif model_id == 'ContactGraspNet':
    #         model_id = 2
    #     elif model_id == 'ContactFormer':
    #         model_id = 3
    #     context = zmq.Context()
    #     socket = context.socket(zmq.REQ)
    #     socket.connect(self.launcher_address)
        
    #     print(f"[Client] Requesting launcher to start model ID {model_id}")
    #     socket.send(pickle.dumps({'model_id': model_id}))
    #     response = pickle.loads(socket.recv())

    #     if response.get('status') in ['running', 'already running']:
    #         print(f"[Client] Launcher reports model {model_id} is ready on port {response['port']}")
    #     else:
    #         raise RuntimeError(f"[Client] Failed to launch model {model_id}: {response.get('message')}")
    def launch_model_server(self, model_id, ckpt_dir=None, name=None, config_file=None):
        """
        Ask the launcher to ensure the model is running, with optional arguments.
        """
        model_map = {
            'OriginalContactGraspNet': 0,
            'GSNet': 1,
            'ContactGraspNet': 2,
            'ContactFormer': 3
        }
        model_id = model_map.get(model_id, model_id)  # allow numeric or name input

        context = zmq.Context()
        socket = context.socket(zmq.REQ)
        socket.connect(self.launcher_address)

        print(f"[Client] Requesting launcher to start model ID {model_id}")
        payload = {
            'model_id': model_id,
            'ckpt_dir': ckpt_dir,
            'name': name,
            'config_file': config_file
        }
        socket.send(pickle.dumps(payload))
        response = pickle.loads(socket.recv())

        if response.get('status') in ['running', 'already running']:
            print(f"[Client] Launcher reports model {model_id} is ready on port {response['port']}")
        else:
            raise RuntimeError(f"[Client] Failed to launch model {model_id}: {response.get('message')}")
    def request_inference(self, model_id, input_pcd, boundary=None):
        """
        Send point cloud to the model-specific port (hardcoded).
        """
        if model_id == 'ContactGraspNet':
            model_id = 2
        elif model_id == 'GSNet':
            model_id = 1
        elif model_id == 'OriginalContactGraspNet':
            model_id = 0
        elif model_id == 'ContactFormer':
            model_id = 3
        if model_id not in MODEL_PORTS:
            raise ValueError(f"[Client] Unknown model ID {model_id}. Valid IDs: {list(MODEL_PORTS.keys())}")

        port = MODEL_PORTS[model_id]
        address = f"tcp://{self.server_host}:{port}"

        context = zmq.Context()
        socket = context.socket(zmq.REQ)
        socket.connect(address)

        print(f"[Client] Sending inference request to model {model_id} on port {port}")

        payload = {
            'model_id': model_id,
            'point_cloud': input_pcd,
            'boundary_pts': boundary
        }

        socket.send(pickle.dumps(payload))
        reply = socket.recv()
        return pickle.loads(reply)

# Example usage
if __name__ == "__main__":
    model_id = 1  # GSNet
    client = RemoteModelClient()

    input_pcd = {
        'points': [[1, 2, 3], [4, 5, 6]],
        'colors': [[255, 0, 0], [0, 255, 0]]
    }

    try:
        client.launch_model_server(model_id)
        result = client.request_inference(model_id, input_pcd)
        print("[Client] Inference result:", result)
    except RuntimeError as e:
        print(e)
