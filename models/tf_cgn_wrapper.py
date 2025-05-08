        
import pickle
import subprocess
class TFContactGraspNetInferenceWrapper:
    def predict(self, pc_full, visualize=False):
            # Save point cloud
        with open("input_pc.pkl", "wb") as f:
            pickle.dump(pc_full, f)

        # Run TF 1.x model in subprocess
        result = subprocess.run([
            "/home/raphael/miniconda3/envs/original_contact_graspnet_env/bin/python",
            "/home/raphael/thesis/thesis_experiments/models/tf_contact_grasp_net_inference.py",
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