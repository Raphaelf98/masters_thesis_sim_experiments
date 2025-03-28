from shapenet import ShapenetSceneBuilder
import os
from utils import *
if __name__ == "__main__":

    GRASP_SHAKE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXPERIMENT_DIR = os.path.dirname(GRASP_SHAKE_DIR)

    DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")
    SCENES = load_config(os.path.join(EXPERIMENT_DIR,"scenes.yaml"))
    builder = ShapenetSceneBuilder(DATA_PATH)
    # builder.preview_meshes_one_by_one(max_objects=800)
    builder.preview_mesh_at_index(0)