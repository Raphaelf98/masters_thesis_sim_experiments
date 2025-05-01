
# import numpy as np
# import os
# import open3d as o3d
# from scipy.spatial.transform import Rotation as R
# import argparse
# import sys

# import time
# from datetime import datetime


# import os
# import argparse
# import sys
# import h5py

# import robotic as ry

# TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
# EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)
# MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
# DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")


# sys.path.append(EXPERIMENT_DIR)
# sys.path.append(os.path.dirname(EXPERIMENT_DIR))
# print(sys.path)
# from utils.shapenet import ShapenetSceneBuilder
# from utils.utils import *



# def set_ry_params(PHYSIX, BOTSIM):
#     ry.params_clear()
#     ry.params_add(PHYSIX)
#     ry.params_add(BOTSIM)
#     ry.params_print()

# if __name__ == "__main__":
 
#     CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR,"table_clear_experiment.yaml"))
#     SHAPENET_CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR,"table_clear_scenes.yaml"))
    
    

#     VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
#     VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
#     VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
#     RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']
    
#     PHYSIX = CONFIG['PHYSX']
#     BOTSIM = CONFIG['BOTSIM']
#     SEED = CONFIG['SEED']
#     EXPERIMENT_CONFIG = CONFIG['EXPERIMENT']
#     SCENES = SHAPENET_CONFIG["SCENES"]['scenes']
#     EXPERIMENT = CONFIG['EXPERIMENT']
    
#     print(f'{ry.compiled()} Version {ry.__version__}')
#     set_ry_params(PHYSIX, BOTSIM)
#     object_settings = SHAPENET_CONFIG["OBJECTS"]

#     builder = ShapenetSceneBuilder(DATA_PATH,SHAPENET_CONFIG )
    
#     C = ry.Config()
    
#     C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    
#     bot = ry.BotOp(C, useRealRobot=False)
#     bot.sync(C, 2)
  
#     builder.initialize_workspace(C,bot=bot)
#     del bot
#     del C
#     for name, scene in SCENES.items():
        

       
#         C = ry.Config()
        

#         C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
#         set_ry_params(PHYSIX, BOTSIM)

#         builder.place_multiple_objects(scene)
#         builder.render_scene()
#         frames = builder.add_objects_to_scene(C)
#         # builder.log_scene_details()
        
#         builder.delete_scene()

#         C.view(False)

#         bot = ry.BotOp(C, useRealRobot=False)
#         bot.sync(C, 2)
#         if VISUALIZE_VIEW:
#             C.view(True)
#         else:
#             C.view(False)

#         del bot
#         del C 
import numpy as np
import os
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import argparse
import sys
import time
from datetime import datetime
import h5py

import robotic as ry

# Path setup
TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")

sys.path.append(EXPERIMENT_DIR)
sys.path.append(os.path.dirname(EXPERIMENT_DIR))
print(sys.path)

from utils.shapenet import ShapenetSceneBuilder
from utils.utils import *

def set_ry_params(PHYSIX, BOTSIM):
    ry.params_clear()
    ry.params_add(PHYSIX)
    ry.params_add(BOTSIM)
    ry.params_print()

def main(scene_arg=None):
    CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR, "table_clear_experiment.yaml"))
    SHAPENET_CONFIG = load_config(os.path.join(TABLE_CLEAR_DIR, "table_clear_scenes.yaml"))

    VISUALIZE_CANDIDATES = CONFIG['VISUALIZATION']['visualize_candidates_o3d']
    VISUALIZE_BEST = CONFIG['VISUALIZATION']['visualize_best_o3d']
    VISUALIZE_VIEW = CONFIG['VISUALIZATION']['visualize_view']
    RUN_HEADLESS = CONFIG['VISUALIZATION']['run_headless']

    PHYSIX = CONFIG['PHYSX']
    BOTSIM = CONFIG['BOTSIM']
    SEED = CONFIG['SEED']
    EXPERIMENT_CONFIG = CONFIG['EXPERIMENT']
    SCENES = SHAPENET_CONFIG["SCENES"]['scenes']
    EXPERIMENT = CONFIG['EXPERIMENT']
    object_settings = SHAPENET_CONFIG["OBJECTS"]

    print(f'{ry.compiled()} Version {ry.__version__}')
    set_ry_params(PHYSIX, BOTSIM)

    builder = ShapenetSceneBuilder(DATA_PATH, SHAPENET_CONFIG)

    # Initial setup
    C = ry.Config()
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)
    builder.initialize_workspace(C, bot=bot)
    del bot
    del C

    # Filter by scene argument
    scenes_to_run = {scene_arg: SCENES[scene_arg]} if scene_arg else SCENES

    for name, scene in scenes_to_run.items():
        C = ry.Config()
        C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
        set_ry_params(PHYSIX, BOTSIM)

        builder.place_multiple_objects(scene)
        builder.render_scene()
        frames = builder.add_objects_to_scene(C)
        # builder.log_scene_details()

        builder.delete_scene()

        C.view(False)
        bot = ry.BotOp(C, useRealRobot=False)
        bot.sync(C, 2)
        C.view(True)
        

        del bot
        del C

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, help="Name of the scene to load from YAML")
    args = parser.parse_args()
    main(scene_arg=args.scene)
