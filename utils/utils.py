
import numpy as np
import h5py
import open3d as o3d
import zmq
import pickle
import yaml
from scipy.spatial.transform import Rotation as R
import os
import importlib.util
import sys
import robotic as ry
import trimesh
import multiprocessing as mp
import matplotlib.pyplot as plt
import csv



def scale_mesh_points( vertices, scale_factor):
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

        
def remove_boundary_points( points):

        top_row = points[0, :]
        bottom_row = points[-1, :]
        left_column = points[:, 0]
        right_column = points[:, -1]
        boundary = np.concatenate((top_row, bottom_row, left_column, right_column ))
        return boundary

def convert_to_set(points):
    point_set = []
    for i, point_row in enumerate(points):
        for j, point in enumerate(point_row):
            if not np.isnan(point).any():
                point_set.append(point)
    return np.array(point_set)
def convert_to_set_with_sparsification(points, num_samples=None, std_ratio=0.5, visualize=False):
    """
    Flatten a 2D array of points into a set and sparsify it using a Gaussian distribution
    centered in the image. Handles NaNs by skipping them during sampling.
    
    Args:
        points: A (H, W, 3) array or list of points.
        num_samples: Number of points to sample. If None, keep all valid points.
        std_ratio: Standard deviation relative to image dimensions. Smaller = tighter sampling.
        visualize: If True, plot before and after sparsification.

    Returns:
        sampled_points: (N, 3) NumPy array of sampled points.
        masked_points_3d: (H, W, 3) NumPy array with points zeroed out where not sampled or NaN.
    """
    points = np.array(points)
    H, W = points.shape[:2]
    flattened_points = points.reshape(-1, 3)

    # Identify valid (non-NaN) points
    valid_mask = ~np.isnan(flattened_points).any(axis=1)
    valid_points = flattened_points[valid_mask]

    # Create normalized coordinate grid and match it to flattened array
    y_coords, x_coords = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
    coords = np.stack((y_coords, x_coords), axis=-1).reshape(-1, 2)
    valid_coords = coords[valid_mask]

    # Compute Gaussian likelihoods over valid points
    sigma = std_ratio
    center_probs = np.exp(-(valid_coords[:, 0]**2 + valid_coords[:, 1]**2) / (2 * sigma**2))
    center_probs /= center_probs.sum()

    if num_samples is None or num_samples > len(valid_points):
        num_samples = len(valid_points)

    sampled_indices = np.random.choice(len(valid_points), size=num_samples, replace=False, p=center_probs)
    sampled_points = valid_points[sampled_indices]

    # Build masked 3D output array
    masked_points_flat = np.zeros_like(flattened_points)
    valid_indices = np.where(valid_mask)[0]
    sampled_flat_indices = valid_indices[sampled_indices]
    masked_points_flat[sampled_flat_indices] = flattened_points[sampled_flat_indices]
    masked_points_3d = masked_points_flat.reshape(H, W, 3)

    if visualize:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(np.nan_to_num(points[..., 2], nan=0), cmap='viridis')
        axes[0].set_title('Original Depth Map')
        axes[0].invert_yaxis()

        axes[1].imshow(masked_points_3d[..., 2], cmap='viridis')
        axes[1].set_title('Masked Depth Map (Sparse)')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.show()

    return sampled_points, masked_points_3d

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
# def convert_cgn_to_gsnet(R_cgn_grasp):
#     quat_gsnet = getQuaternionFromRotation(90, -90, 0)
#     quat_cgn   = getQuaternionFromRotation(0, 180, 0)

#     R_gsnet = R.from_quat(np.roll(quat_gsnet, -1)).as_matrix()
#     R_cgn   = R.from_quat(np.roll(quat_cgn, -1)).as_matrix()
#     R_rel = R_gsnet @ R_cgn.T

#     R_gsnet_grasp = R_rel @ R_cgn_grasp
#     return R_gsnet_grasp
# def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
#     """
#     Hamilton product of two quaternions in (x, y, z, w) order
#     as returned by scipy.spatial.transform.Rotation.as_quat().
#     """
#     x1, y1, z1, w1 = q1       # q1 = w1 + x1 i + y1 j + z1 k
#     x2, y2, z2, w2 = q2       # q2 = w2 + x2 i + y2 j + z2 k

#     w = w1*w2 - x1*x2 - y1*y2 - z1*z2
#     x = w1*x2 + x1*w2 + y1*z2 - z1*y2
#     y = w1*y2 - x1*z2 + y1*w2 + z1*x2
#     z = w1*z2 + x1*y2 - y1*x2 + z1*w2

#     return np.array([x, y, z, w], dtype=float)

def convert_cgn_to_gsnet(R_cgn: np.ndarray) -> np.ndarray:
    """
    ContactGraspNet (Z-forward, Y-up) ➜ GSNet (X-forward, Z-up)
    using pure-quaternion arithmetic.
    """
    # --- 1.  Constant offset CGN ➜ GSNet as a quaternion -------------
    q_offset = R.from_euler('zyx', [-90, 0, 90], degrees=True).as_quat()

    # --- 2.  Quaternion that came with the CGN pose ------------------
    q_cgn = R.from_matrix(R_cgn).as_quat()

    # --- 3.  Apply the offset *after* the CGN rotation ---------------
    # r_gsnet = r_offset * r_cgn  (SciPy’s Rotation multiplication rule)
    q_gsnet = QuaternionProduct(q_offset, q_cgn)

    # --- 4.  Back to a rotation matrix -------------------------------
    return R.from_quat(q_gsnet).as_matrix()

def rotate_mesh(mesh: trimesh.Trimesh, alpha: float, beta: float, gamma: float):
    # Get rotation matrix from Euler angles
    
    r = R.from_euler('zyx', [alpha, beta, gamma], degrees=True)
    rotation_matrix = r.as_matrix()

    # Construct 4x4 transformation matrix
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix

    # Apply rotation
    mesh_rotated = mesh.copy()
    mesh_rotated.apply_transform(transform)
    return mesh_rotated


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

def get_model_quat_offset(model):
    if model == "ContactGraspNet":
        quat_trafo = getQuaternionFromRotation(0,180,0)
    if model == "ContactFormer":
        quat_trafo = getQuaternionFromRotation(0,180,0)
    elif model == "GSNet":
        quat_trafo = getQuaternionFromRotation(90,-90,0)
    elif model == "OriginalContactGraspNet":
        quat_trafo = getQuaternionFromRotation(0,0,180)
    return quat_trafo
def get_model_grasp_offset(model):
    if model == "ContactGraspNet":
        grasp_offset = 0.02
    if model == "ContactFormer":
        grasp_offset = 0.0
    elif model == "GSNet":
        grasp_offset = 0.0
    elif model == "OriginalContactGraspNet":
        grasp_offset = 0.0
    return grasp_offset


def run_with_timeout(func, args=(), kwargs=None, timeout=10):
    """Run a function with timeout. Returns result or None if timed out."""
    if kwargs is None:
        kwargs = {}
    result_queue = mp.Queue()

    def target(queue, *args, **kwargs):
        try:
            result = func(*args, **kwargs)
            queue.put(("ok", result))
        except Exception as e:
            queue.put(("error", e))

    p = mp.Process(target=target, args=(result_queue, *args), kwargs=kwargs)
    p.start()
    p.join(timeout)

    if p.is_alive():
        p.terminate()
        p.join()
        return None  # or raise TimeoutError
    if not result_queue.empty():
        status, content = result_queue.get()
        if status == "ok":
            return content
        else:
            raise content
    return None
import threading

def run_with_timeout_thread(func, args=(), kwargs=None, timeout=10):
    """Run function in thread and raise TimeoutError if it takes too long."""
    if kwargs is None:
        kwargs = {}
    result = {}

    def target():
        try:
            result["value"] = func(*args, **kwargs)
        except Exception as e:
            result["error"] = e

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise TimeoutError("Function timed out")

    if "error" in result:
        raise result["error"]
    return result.get("value", None)
def crop_points_by_z(points: np.ndarray, z_min: float, z_max: float,
                     x_min: int = None, x_max: int = None,
                     y_min: int = None, y_max: int = None) -> np.ndarray:
    """
    Mask a structured point cloud (H, W, 3) to retain points within a z-range
    and optionally within an (x, y) bounding box in image coordinates.

    Args:
        points (np.ndarray): Structured point cloud of shape (H, W, 3).
        z_min (float): Minimum z-value to retain.
        z_max (float): Maximum z-value to retain.
        min_x (int, optional): Minimum x (column) index to retain.
        max_x (int, optional): Maximum x (column) index to retain.
        min_y (int, optional): Minimum y (row) index to retain.
        max_y (int, optional): Maximum y (row) index to retain.

    Returns:
        np.ndarray: Masked point cloud of shape (H, W, 3), where points outside the range are set to NaN.
    """
    assert points.shape[-1] == 3, "Expected input of shape (H, W, 3)"

    x = points[:, :, 0]
    y = points[:, :, 1]
    z = points[:, :, 2]

    mask = (z >= z_min) & (z <= z_max)

    if x_min is not None:
        mask &= (x >= x_min)
    if x_max is not None:
        mask &= (x <= x_max)
    if y_min is not None:
        mask &= (y >= y_min)
    if y_max is not None:
        mask &= (y <= y_max)

    cropped = np.full_like(points, np.nan)
    cropped[mask] = points[mask]
    return cropped


def crop_point_cloud_by_percent(points: np.ndarray, crop_x: float = 0.0, crop_y: float = 0.0) -> np.ndarray:
    """
    Crop a structured point cloud (H, W, 3) by a percentage in the x (width) and y (height) directions,
    trimming equally from both sides.

    Args:
        points (np.ndarray): Structured point cloud of shape (H, W, 3).
        crop_x (float): Fraction to crop from width (e.g., 0.2 removes 10% from left and right).
        crop_y (float): Fraction to crop from height (e.g., 0.2 removes 10% from top and bottom).

    Returns:
        np.ndarray: Cropped point cloud of shape (new_H, new_W, 3).
    """
    assert points.ndim == 3 and points.shape[2] == 3, "Input must be of shape (H, W, 3)"
    H, W, _ = points.shape

    crop_px_x = int(W * crop_x / 2)
    crop_px_y = int(H * crop_y / 2)

    x_start = crop_px_x
    x_end = W - crop_px_x
    y_start = crop_px_y
    y_end = H - crop_px_y

    return points[y_start:y_end, x_start:x_end, :]
def initialize_or_load_csv(csv_path, scene_name, num_objects):
    """
    Initializes a new CSV file with headers or loads existing values for counting.

    Returns:
        (header_written, counts): whether the header was just written, and a dictionary of counts.
    """
    header = ['scene', 'num_objects', 'num_inferences','num_fallbacks', 'num_grasp_attempts', 'num_successful_grasps']
    counts = {
        'scene': scene_name,
        'num_objects': num_objects,
        'num_inferences': 0,
        'num_fallbacks': 0,
        'num_grasp_attempts': 0,
        'num_successful_grasps': 0
    }

    # File does not exist — create and initialize it
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerow(counts)
        return True, counts

    # File exists — read the last line to resume counting
    with open(csv_path, 'r', newline='') as f:
        reader = list(csv.DictReader(f))
        if len(reader) > 0:
            last_entry = reader[-1]
            counts['num_inferences'] = int(last_entry['num_inferences'])
            counts['num_fallbacks'] = int(last_entry['num_fallbacks'])
            counts['num_grasp_attempts'] = int(last_entry['num_grasp_attempts'])
            counts['num_successful_grasps'] = int(last_entry['num_successful_grasps'])

    return False, counts

def update_csv(csv_path, counts):
    """
    Appends the latest counts as a new row in the CSV file.
    """
    header = ['scene', 'num_objects', 'num_inferences','num_fallbacks', 'num_grasp_attempts', 'num_successful_grasps']
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writerow(counts)