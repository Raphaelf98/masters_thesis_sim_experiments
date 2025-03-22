
# IMPORTANT: Requires open SSH Tunnel ssh -L 5555:localhost:5555 user@hal-9000.lis.tu-berlin.de

import time
import yaml
import zmq
import pickle
import numpy as np
import os
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import argparse
from pathlib import Path
import sys
import importlib.util
import torch
GRASP_SHAKE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(GRASP_SHAKE_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")

sys.path.append(EXPERIMENT_DIR)

from dataclasses import dataclass
class ShapnetObjects:

    TRUMPET = 3
    PLATE_RODS = 539
    CHAIR = 500
    TABLE = 387
    CHAIR2 = 11
    PENCIL = 77
    KNOB = 223
    GOOGLE_LOGO = 463 
    CYLINDER = 472
    LAMP = 12
    def __init__(self, path_to_shapenet:str):
        self.path = path_to_shapenet
        
    def scale_mesh_points(self, vertices, scale_factor):
        """
        Scale the mesh points (vertices) by the specified scale factor.

        Parameters
        ----------
        vertices : np.ndarray
            A NumPy array of shape (N, 3) where N is the number of vertices.
            Each row corresponds to one vertex with [x, y, z] coordinates.
        scale_factor : float
            The factor by which to scale all mesh points.

        Returns
        -------
        scaled_vertices : np.ndarray
            A NumPy array of the same shape as `vertices` containing the scaled coordinates.
        """
        # Ensure vertices is a NumPy array
        vertices = np.asarray(vertices)

        # Multiply all coordinates by the scale factor
        scaled_vertices = vertices * scale_factor

        return scaled_vertices


    def remove_boundary_points(self, points):

        top_row = points[0, :]
        bottom_row = points[-1, :]
        left_column = points[:, 0]
        right_column = points[:, -1]
        boundary = np.concatenate((top_row, bottom_row, left_column, right_column ))
        return boundary
    
    def get_object_id(self, obj_idx : int) -> str:
        files = self.get_filenames_in_directory()
        return files[obj_idx]
    
    def get_path_to_object(self, obj_idx : int) -> str:
        return DATA_PATH+"/"+self.get_object_id(obj_idx)
    
    def get_filenames_in_directory(self) -> list:
        """
        Retrieves all filenames in the specified directory.

        :param directory_path: Path to the directory to scan for files.
        :return: List of filenames in the directory.
        """
        directory_path = self.path  
        try:
            # List all files in the directory
            filenames = [file for file in os.listdir(directory_path) if os.path.isfile(os.path.join(directory_path, file))]
            return filenames
        except FileNotFoundError:
            print(f"Error: Directory '{directory_path}' not found.")
            return []
        except PermissionError:
            print(f"Error: Permission denied for directory '{directory_path}'.")
            return []
        
    def get_filenames_in_file(self) -> list:
        """
        Retrieves all filenames from a file.

        :param file_path: Path to the file to read filenames from.
        :return: List of filenames in the file.
        """
        file_path = self.path
        try:
            # Read all lines from the file
            with open(file_path, "r") as file:
                filenames = file.readlines()
            # Strip newline characters from the filenames
            filenames = [filename.strip() for filename in filenames]
            return filenames
        except FileNotFoundError:
            print(f"Error: File '{file_path}' not found.")
            return []
        except PermissionError:
            print(f"Error: Permission denied for file '{file_path}'.")
            return []

    def convert_to_set(self, points):
        point_set = []

        for  i,point_row in enumerate(points):

            for j,point in enumerate(point_row):

                point_set.append(point)

        return np.array(point_set)
    def loadMeshFromH5(self, file_path: str) -> None:
        """
        Reads mesh data from an HDF5 file and sets it in the Frame object.

        :param file_path: Path to the HDF5 file.
        :param frame: Frame object to set the mesh data into.
        """
        print(file_path)

        with h5py.File(file_path, "r") as h5:
            # Extract mesh data

            vertices = h5["mesh/vertices"].astype('float64')[:]
            faces = h5["mesh/faces"].astype('float64')[:]
            colors = h5["decomp/colors"].astype('float64')[:] 

        return vertices, colors
def loadMeshFromH5( file_path: str) -> None:
    """
    Reads mesh data from an HDF5 file and sets it in the Frame object.
    :param file_path: Path to the HDF5 file.
    :param frame: Frame object to set the mesh data into.
    """
    print(file_path)
    with h5py.File(file_path, "r") as h5:
        # Extract mesh data
        vertices = h5["mesh/vertices"].astype('float64')[:]
        faces = h5["mesh/faces"].astype('float64')[:]
        colors = h5["decomp/colors"].astype('float64')[:] 
    return vertices, colors
@dataclass
class UniversalGrasp:
        depth :float
        height :float
        object_id :int
        rotation : np.ndarray
        score :float
        translation : np.ndarray
        width :float
        
def remove_boundary_points( points):

        top_row = points[0, :]
        bottom_row = points[-1, :]
        left_column = points[:, 0]
        right_column = points[:, -1]
        boundary = np.concatenate((top_row, bottom_row, left_column, right_column ))
        return boundary
def convert_to_set(points):
    point_set = []
    for  i,point_row in enumerate(points):
        for j,point in enumerate(point_row):
            point_set.append(point)
    return np.array(point_set)

def create_mesh_box(width, height, depth, dx=0, dy=0, dz=0):
    ''' Author: chenxi-wang
    Create box instance with mesh representation.
    '''
    box = o3d.geometry.TriangleMesh()
    vertices = np.array([[0,0,0],
                         [width,0,0],
                         [0,0,depth],
                         [width,0,depth],
                         [0,height,0],
                         [width,height,0],
                         [0,height,depth],
                         [width,height,depth]])
    vertices[:,0] += dx
    vertices[:,1] += dy
    vertices[:,2] += dz
    triangles = np.array([[4,7,5],[4,6,7],[0,2,4],[2,6,4],
                          [0,1,2],[1,3,2],[1,5,7],[1,7,3],
                          [2,3,7],[2,7,6],[0,4,1],[1,4,5]])
    box.vertices = o3d.utility.Vector3dVector(vertices)
    box.triangles = o3d.utility.Vector3iVector(triangles)
    return box
def plot_gripper_pro_max(center, R, width, depth, score=1, color=None):
    '''
    Author: chenxi-wang
    
    **Input:**

    - center: numpy array of (3,), target point as gripper center

    - R: numpy array of (3,3), rotation matrix of gripper

    - width: float, gripper width

    - score: float, grasp quality score

    **Output:**

    - open3d.geometry.TriangleMesh
    '''
    x, y, z = center
    height=0.004
    finger_width = 0.004
    tail_length = 0.04
    depth_base = 0.02
    if width is None:
        width = 0.0
    if depth is None:
        depth = 0.0
    if color is not None:
        color_r, color_g, color_b = color
    else:
        color_r = score # red for high score
        color_g = 0
        color_b = 1 - score # blue for low score
    
    left = create_mesh_box(depth+depth_base+finger_width, finger_width, height)
    right = create_mesh_box(depth+depth_base+finger_width, finger_width, height)
    bottom = create_mesh_box(finger_width, width, height)
    tail = create_mesh_box(tail_length, finger_width, height)

    left_points = np.array(left.vertices)
    left_triangles = np.array(left.triangles)
    left_points[:,0] -= depth_base + finger_width
    left_points[:,1] -= width/2 + finger_width
    left_points[:,2] -= height/2

    right_points = np.array(right.vertices)
    right_triangles = np.array(right.triangles) + 8
    right_points[:,0] -= depth_base + finger_width
    right_points[:,1] += width/2
    right_points[:,2] -= height/2

    bottom_points = np.array(bottom.vertices)
    bottom_triangles = np.array(bottom.triangles) + 16
    bottom_points[:,0] -= finger_width + depth_base
    bottom_points[:,1] -= width/2
    bottom_points[:,2] -= height/2

    tail_points = np.array(tail.vertices)
    tail_triangles = np.array(tail.triangles) + 24
    tail_points[:,0] -= tail_length + finger_width + depth_base
    tail_points[:,1] -= finger_width / 2
    tail_points[:,2] -= height/2

    vertices = np.concatenate([left_points, right_points, bottom_points, tail_points], axis=0)
    vertices = np.dot(R, vertices.T).T + center
    triangles = np.concatenate([left_triangles, right_triangles, bottom_triangles, tail_triangles], axis=0)
    colors = np.array([ [color_r,color_g,color_b] for _ in range(len(vertices))])

    gripper = o3d.geometry.TriangleMesh()
    gripper.vertices = o3d.utility.Vector3dVector(vertices)
    gripper.triangles = o3d.utility.Vector3iVector(triangles)
    gripper.vertex_colors = o3d.utility.Vector3dVector(colors)
    return gripper

def o3d_visualize(grasp : dict, pc):
    
    gripper = plot_gripper_pro_max(grasp['translation'], grasp['rotation'], grasp['width'], grasp['depth'], grasp['score'])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
    o3d.visualization.draw_geometries([cloud, gripper])


def request_card_processing(model_id:int,
        input: np.ndarray,
        boundary: np.ndarray=None,
        address: str="tcp://127.0.0.1:5555",
        verbose: int=0):
    
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect(address)

    if verbose:
        print(f"Sending input {input} to be processed...")
    to_send = pickle.dumps({'model_id': model_id,'point_cloud': input, 'boundary_pts': boundary})
    socket.send(to_send)

    reply = socket.recv()
    reply = pickle.loads(reply)
    if verbose:
        print(f"Received reply {reply} [ {input} ]")
    
    return reply



import os
import argparse
import sys
import h5py


import robotic as ry


def load_config(config_path):
    """
    Loads yaml config file and overwrites parameters with function arguments and --arg_config parameters

    Arguments:
        checkpoint_dir {str} -- Checkpoint directory where config file was copied to

    Keyword Arguments:
        batch_size {int} -- [description] (default: {None})
        max_epoch {int} -- "epochs" (number of scenes) to train (default: {None})
        data_path {str} -- path to scenes with contact grasp data (default: {None})
        arg_configs {list} -- Overwrite config parameters by hierarchical command line arguments (default: {[]})
        save {bool} -- Save overwritten config file (default: {False})

    Returns:
        [dict] -- Config
    """
    print(config_path)
    
    with open(config_path,'r') as f:
        global_config = yaml.safe_load(f)
    return global_config

def rot_mat_3d(alpha,beta,gamma):

    # z,y',z''
    alpha = np.radians(alpha)
    beta = np.radians(beta)
    gamma = np.radians(gamma)

    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    R_x = np.array(((1,0,0), (0,ca,-sa),(0,sa,ca)))
    R_y1 = np.array(((cb,0,sb), (0,1,0), (-sb,0,cb)))
    R_z0 = np.array(((cg,-sg,0), (sg,cg,0), (0,0,1)))
    R_z2 = np.array(((ca,-sa,0), (sa,ca,0), (0,0,1)))

    R_x_y = np.matmul(R_z0,R_y1)
    R_x_y_z = np.matmul(R_x_y,R_z2)
    return R_x_y_z
    
def getQuaternionFromRotation(alpha,beta,gamma):
    r = R.from_euler('zyx', [alpha,beta,gamma], degrees=True)
    quat = r.as_quat() 
    return np.roll(quat,1)

def QuaternionProduct(q1, q2):

    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2

    return np.array([w, x, y, z])




# Function to read mesh data from HDF5 and set it in a Framprint(request_card_processing(pcloud))e object




def getKomoPath(C:ry.Config,ways:np.ndarray):

    komo = ry.KOMO(C,2,1,0,True) 

    komo.addControlObjective([], 0, 1e-0)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
    komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)
    komo.addObjective([1], ry.FS.poseDiff, ["l_gripper", ways[0]], ry.OT.eq, [1e1])
    komo.addObjective([2.], ry.FS.poseDiff, ["l_gripper", ways[1]], ry.OT.eq, [1e1])
    ret = ry.NLP_Solver() \
        .setProblem(komo.nlp()) \
        .setOptions(stopTolerance=1e-2, verbose=4 ) \
        .solve()
    print(ret)
    komo.set_viewer(C.get_viewer())
    komo.report(True)
    #komo.view(True, 'these are the joint space waypoints,\n which are used as control points of the BotOp spline execution')
    return komo.getPath()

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

if __name__ == "__main__":
    if torch.cuda.is_available():
        print("CUDA is available! 🎉")
        print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Device Count: {torch.cuda.device_count()}")
        print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
        print("CUDA version:", torch.version.cuda)
    else:
        print("CUDA is not available. Please check your installation.")

    base_path = Path(__file__).resolve().parent
    transformer_config_path = base_path / "transformer_config.yaml"
    model_file_path = base_path / "conatact_graspnet_model.py"
   
    CONFIG = load_config(os.path.join(GRASP_SHAKE_DIR,"experiment.yaml"))
    MODEL = CONFIG['MODEL']['name']

    if MODEL == "ContactGraspNet":
        model_object = dynamic_import("ContactGraspNetInference", "contact_grasp_net_inference", MODEL_DIR)
    elif MODEL == "GSNet":
        model_object = dynamic_import("GSNetInference", "gsnet_inference", MODEL_DIR)
    elif MODEL == "OriginalContactGraspNet":
        model_object = dynamic_import("ContactGraspNetInference", "contact_grasp_net_inference", MODEL_DIR)
        NotImplementedError("OriginalContactGraspNet is not implemented")
    
    print(ry.compiled())
    C = ry.Config()

    ry.params_add({
        'physx/angularDamping': 0.1,
        'physx/defaultFriction': 3.,  #reduce -> slip
        'physx/defaultRestitution': .7, #quit bouncy
        'physx/motorKp': 1000.,
        'physx/motorKd': 100.,
        'botsim/hyperSpeed': 1.,
        'botsim/verbose': 0}) #1 to see simulation display (not just sync'ed config); 4 to see physx internal model
    
    C.addFile(ry.raiPath('../rai-robotModels/scenarios/pandaSingleTopFrontCam.g'))
    scene_objects = ShapnetObjects(DATA_PATH)
    SG = ry.DataGen.ShapenetGrasps()
    SG.setOptions()
    SG.loadObject(shape=ShapnetObjects.LAMP, rndPose=False)
    SG.getConfig().view(True, 'after obj loaded')

    C.addFrame('marker').setPosition([0.0,0.0,0.0])

    path = scene_objects.get_path_to_object(ShapnetObjects.LAMP)
    chair1 = C.addFrame('chair1', '', f'mesh_decomp: <{path}>', f'meshscale: <{0.5}>') \
    .setPosition([.0, .3, 0.9]) \
    .setQuaternion([1, 1, 1, 0]) \
    .setMass(.3)

    
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)
    C.view(True)
    model = model_object()

    for i in range(10):
        rgb, depth, points = bot.getImageDepthPcl('topFrontCamera')

        pcloud= convert_to_set(points)
        

        boundary = remove_boundary_points(points)
        
        # grasps, pcl = request_card_processing(CONTACT_GRASPNET, pcloud , verbose=1)
        grasps, pcl = model.predict(pcloud)
        #o3d_visualize(grasps[0], pcl)
        if len(grasps)==0:
            print("No grasps found")
            continue
        
        


        grasp_rotation = grasps[0]['rotation']
        grasp_translation = grasps[0]['translation']
        grasp_depth = grasps[0]['depth'] if grasps[0]['depth'] is not None else 0.0
        grasp_width = grasps[0]['width'] if grasps[0]['width'] is not None else 0.0
        print(grasp_rotation,grasp_translation, grasp_depth)

        cam = C.addFrame('topFrontCamera').setShape(ry.ST.marker, [.1])
        # if client_input['model_id'] == TF_CONTACT_GRASPNET:
        #     output = tf_cgn.inference(client_input['point_cloud'], boundary_pts=client_input['boundary_pts'])
        grasp_goal = C.addFrame('grasp','topFrontCamera' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)
        
        
        if MODEL == "ContactGraspNet":
            quat_trafo = getQuaternionFromRotation(0,180,0)
        elif MODEL == "GSNet":
            quat_trafo = getQuaternionFromRotation(90,-90,0)
        elif MODEL == "OriginalContactGraspNet":
            quat_trafo = getQuaternionFromRotation(0,0,180)    
    
        way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
        way2 = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp_depth-0.01])

        path = getKomoPath(C, np.array([f'{way1=}'.split('=')[0], f'{way2=}'.split('=')[0]])) #TOdo fix quirky string
        print(path.shape)

        back_path = np.concatenate([path[0], C.getJointState()]) .reshape([2, C.getJointDimension()])
        print(back_path)


        
        C.view()

        bot.home(C)

        # open gripper
        bot.gripperMove(ry.ArgWord._left, +1., .5)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)

        # send a spline for execution, and wait til it's done
        bot.move(path, [2.])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        # close gripper
        bot.gripperMove(ry.ArgWord._left,grasp_width, .5)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)

        # send a spline for execution, and wait til it's done
        bot.move(back_path, [0.8]) #very fast upward motion!
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        # open gripper
        bot.gripperMove(ry.ArgWord._left, +1., .5)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        
        # wait for keypress
        bot.sync(C, 2)
    bot.wait(C, forKeyPressed=True, forTimeToEnd=False)


    # print all params used, esp PhysX related:
    ry.params_print()