import os
import numpy as np
import h5py

import robotic as ry
import trimesh
import open3d as o3d
from collections import defaultdict
from utils import *
import trimesh as tri
import rtree
import shutil
import pickle
from thesis_experiments.utils.utils import getQuaternionFromRotation, rotate_mesh, convert_to_set
import time
class ShapenetSceneBuilder:
    def __init__(self, path_to_shapenet: str, shapenet_config: dict,load_scene=False, seed: int = 22):
        if load_scene:
            self.shapenet_objects = shapenet_config['SCENES']['scenes']
            self.load_scene = load_scene
        else:
            self.shapenet_objects = shapenet_config['SCENES']['evaluation']

        self.object_workspace_ratio = shapenet_config.get('OBJECTS', {}).get('object_workspace_ratio')
        self.set_true_mass = shapenet_config.get('OBJECTS', {}).get('load_true_mass')
        self.scale_mass = shapenet_config.get('OBJECTS', {}).get('scale_mass')
        self.default_mass = shapenet_config.get('OBJECTS', {}).get('default_mass')
        self.load_inertia = shapenet_config.get('OBJECTS', {}).get('load_inertia')
        self.scale_inertia = shapenet_config.get('OBJECTS', {}).get('scale_inertia')

        self.centering = shapenet_config.get('SETTINGS', {}).get('position_centering')
        self.center_radius = shapenet_config.get('SETTINGS', {}).get('centering_radius')
        self.rng = np.random.default_rng(seed)
        self.path = path_to_shapenet
        #workspace related stuff
        self.workspace_origin = []
        self.workspace_dims = []
        self.trapezoidal_workspace = False

        self.placed_aabbs = []
        self.placed_meshes = []
        self.meshes = []
        self.placed_positions = []
        self.convex_parts = []
        self.rotations = []
        self.masses=[]
        self.inertias = []
        self.object_idcs=[]
        self.object_colors = []
        self.vertex_colors = []
        self.o3d_meshes = []
        self.camera_center = []
        self.updated_h5s = []
        self.files = []
        # ry primitve objects
        self.object_ids = []
        self.primitive_scale = []
        self.dimensions = []
    def initialize_workspace(self,C:ry.Config, bot:ry.BotOp, VISUALIZE_VIEW=False,save_workspace_coords=False):
        _, _, points = bot.getImageDepthPcl("topCamera")
        camera_center = C.getFrame("topCamera").getPosition()
        top_right = points[0,-1,:]
        top_left = points[0,0,:]
        bottom_right = points[-1,-1,:]
        bottom_left = points[-1,0,:]
        top_right = np.append(top_right, 1).reshape((4,1))
        top_left = np.append(top_left, 1).reshape((4,1))
        bottom_right = np.append(bottom_right, 1).reshape((4,1))
        bottom_left = np.append(bottom_left, 1).reshape((4,1))
        ws_coors = np.array([top_left, top_right, bottom_left,  bottom_right])
        H_I_C = C.getFrame("topCamera").getTransform()
        ws_coors_I = np.matmul(H_I_C, ws_coors)
        ws_coors_I = ws_coors_I[:,:3]
        # Save workspace coordinates to .npy file
        if save_workspace_coords:
            ws_coords_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace_coords.npz")
            np.savez(ws_coords_file, ws_coors_I=ws_coors_I,camera_center=camera_center)
            print(f"Workspace coordinates saved to: {ws_coords_file}")

        center = self.set_workspace_body([ws_coors_I[0].flatten() , ws_coors_I[1].flatten() , ws_coors_I[2].flatten() , ws_coors_I[3].flatten()], camera_center=camera_center)
        C.addFrame('center').setPosition(center).setShape(ry.ST.marker, [.1])
        C.addFrame('top_left').setPosition(ws_coors_I[0]).setShape(ry.ST.marker, [.1])
        C.addFrame('top_right').setPosition(ws_coors_I[1]).setShape(ry.ST.marker, [.1])
        C.addFrame('bottom_left').setPosition(ws_coors_I[2]).setShape(ry.ST.marker, [.1])
        C.addFrame('bottom_right').setPosition(ws_coors_I[3]).setShape(ry.ST.marker, [.1])
        pcloud= convert_to_set(points)
        C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
        if VISUALIZE_VIEW:
            C.view(True)
        else:
            pass
            #C.view(False)
        # scene = SCENES["SCENES"]['scene2']
        
        # builder.place_multiple_objects(scene)
        # builder.render_scene()
        # builder.add_objects_to_scene(C)
        if VISUALIZE_VIEW:
            C.view(True)
        else:
            pass
            #C.view(False)
        print("Workspace corners in camera frame: ", ws_coors_I)

    def initialize_workspace_offline(self):
        # Load workspace coordinates from the .npy file
        camera_center = np.zeros(3)  # Default camera center

        # Check if a workspace coordinates file exists
        workspace_coords_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace_coords.npz")
        if os.path.exists(workspace_coords_file):
            # Load the workspace coordinates
            data = np.load(workspace_coords_file)
            ws_coors_I = data['ws_coors_I']
            camera_center = data['camera_center']
            

        center = self.set_workspace_body([ws_coors_I[0].flatten() , ws_coors_I[1].flatten() , ws_coors_I[2].flatten() , ws_coors_I[3].flatten()], camera_center=camera_center)
        print("Workspace corners in camera frame: ", ws_coors_I)


    def set_workspace_rectangular(self, workspace_origin: list[float]=None, workspace_dims: list[float]=None):
        self.workspace_origin = workspace_origin
        self.workspace_dims = workspace_dims

    def set_corners_workspace(self, corners: np.ndarray):
        self.trapezoidal_workspace = True
        self.corners = corners
        self.workspace_z = corners[0][2] #/2
        x_dim = np.linalg.norm(corners[2] - corners[3])  # bottom edge
        y_dim = np.linalg.norm(corners[0] - corners[2])  # right edge
        self.workspace_dims= [x_dim, y_dim, 0.0]
        x_mean = corners[0][0]+ 0.5*(corners[1][0]-corners[0][0])
        y_mean = corners[0][1]+ 0.5*(corners[2][1]-corners[0][1])                         
        self.workspace_origin=[x_mean,y_mean , self.workspace_z ]
        
        return self.workspace_origin
    def print_h5_keys(self, h5_path: str):
        """
        Recursively prints all keys (groups and datasets) in an HDF5 file.

        Parameters:
        - h5_path (str): Path to the HDF5 file.
        # """
        def recursive_print(name, obj):
            print(name)

        with h5py.File(h5_path, 'r') as f:
            print(f"Keys in '{h5_path}':")
            f.visititems(recursive_print)
    def set_workspace_body(self, corners: np.ndarray, camera_center: np.ndarray):
        """
        Define a 3D workspace body using four corners and a camera center.
        
        Parameters
        ----------
        corners : np.ndarray
            Four corner points of the workspace, shape (4, 3)
            Expected order: [top_left, top_right, bottom_left, bottom_right]
        camera_center : np.ndarray
            Position of the camera center in 3D space
        """
        self.trapezoidal_workspace = True
        self.corners = corners
        self.camera_center = camera_center
        
        # Also set the workspace origin and dimensions for compatibility
        self.workspace_z = corners[0][2]
        x_dim = np.linalg.norm(corners[2] - corners[3])  # bottom edge
        y_dim = np.linalg.norm(corners[0] - corners[2])  # right edge
        self.workspace_dims = [x_dim, y_dim, 0.0]
        
        x_mean = corners[0][0] + 0.5 * (corners[1][0] - corners[0][0])
        y_mean = corners[0][1] + 0.5 * (corners[2][1] - corners[0][1])
        self.workspace_origin = [x_mean, y_mean, self.workspace_z]
        self.trapezoidal_workspace = True
        
        return self.workspace_origin

    def scale_to_fit(self, mesh: trimesh.Trimesh, max_dim: float) -> trimesh.Trimesh:
        current_max = mesh.extents.max()
        if current_max > 0:
            scale = max_dim / current_max
            mesh.apply_scale(scale)
        return mesh
    def delete_scene(self):
        self.placed_aabbs = []
        self.placed_meshes = []
        self.meshes = []
        self.placed_positions = []
        self.convex_parts = []
        self.rotations = []
        self.masses=[]
        self.inertias = []
        self.object_idcs=[]
        self.object_colors = []
        self.vertex_colors = []
        self.o3d_meshes = []
        self.updated_h5s = []
        self.files = []
        self.object_ids = []
        self.primitive_scale = []
        self.dimensions = []
    def sample_surface_position(self, size: np.ndarray) -> np.ndarray:
        x_min = self.workspace_origin[0]
        y_min = self.workspace_origin[1]
        x_max = x_min + self.workspace_dims[0] - size[0]
        y_max = y_min + self.workspace_dims[1] - size[1]

        x = self.rng.uniform(x_min, x_max)
        y = self.rng.uniform(y_min, y_max)
        z = self.workspace_origin[2]
        return np.array([x, y, z])

    def check_collision(self, new_aabb) -> bool:
        for aabb in self.placed_aabbs:
            if np.all(new_aabb[1] > aabb[0]) and np.all(new_aabb[0] < aabb[1]):
                return True
        return False
    
   
    def sample_surface_position_from_corners(self, size: np.ndarray) -> np.ndarray:
        """
        Sample a position within a non-rectangular workspace defined by four corner points.

        Parameters
        ----------
        size : np.ndarray
            Size of the object to place [x, y, z]
        centering : bool
            If True, sample around the center of the workspace instead of the whole area
        center_radius : float
            Radius around the center to constrain sampling when centering=True

        Returns
        -------
        np.ndarray
            Sampled position [x, y, z]
        """
        if self.centering:
            # Sample in a disk around the workspace center
            center = np.array(self.workspace_origin)
            angle = self.rng.uniform(0, 2 * np.pi)
            radius = self.rng.uniform(0, self.center_radius)

            dx = radius * np.cos(angle)
            dy = radius * np.sin(angle)
            if isinstance(size, np.ndarray):
                dz = size[2]/2
            else:
                dz = size
            position = center + np.array([dx, dy, dz])
            return position

        # Sample uniformly across full trapezoidal surface
        top_left = self.corners[0]
        top_right = self.corners[1]
        bottom_left = self.corners[2]
        bottom_right = self.corners[3]

        u = self.rng.uniform(0.0, 1.0)
        v = self.rng.uniform(0.0, 1.0)

        margin_u = size[0] / (np.linalg.norm(top_right - top_left) + 1e-6)
        margin_v = size[1] / (np.linalg.norm(bottom_left - top_left) + 1e-6)

        u = margin_u + u * (1 - 2 * margin_u)
        v = margin_v + v * (1 - 2 * margin_v)

        position = (1 - u) * (1 - v) * top_left + \
                u * (1 - v) * top_right + \
                (1 - u) * v * bottom_left + \
                u * v * bottom_right

        # position[2] = self.workspace_z + (size[2] / 2)

        return position
    def update_h5_with_trimesh(self, mesh_decomp: trimesh.Trimesh, mesh: trimesh.Trimesh, source_h5_path: str, target_dir: str):
        """
        Copies an existing HDF5 file and updates 'mesh_decomp/vertices' and 'mesh_decomp/faces'
        datasets with data from a given trimesh.Trimesh object.

        Parameters:
        - mesh: trimesh.Trimesh object with .vertices and .faces
        - source_h5_path: path to the existing HDF5 file
        - target_dir: directory where the copy of the file should be saved

        Returns:
        - target_h5_path: path to the new HDF5 file
        """
        assert isinstance(mesh, trimesh.Trimesh), "mesh must be a trimesh.Trimesh object"
        assert isinstance(mesh_decomp, trimesh.Trimesh), "mesh must be a trimesh.Trimesh object"
        assert os.path.exists(source_h5_path), f"File not found: {source_h5_path}"
        assert os.path.isdir(target_dir), f"Target directory does not exist: {target_dir}"

        filename = os.path.basename(source_h5_path)
        target_h5_path = os.path.join(target_dir, filename)

        # Copy the file
        shutil.copy2(source_h5_path, target_h5_path)

        # Update the datasets
        with h5py.File(target_h5_path, 'a') as f:
            if 'decomp/vertices' in f:
                del f['decomp/vertices']
            if 'decomp/faces' in f:
                del f['decomp/faces']
            if 'mesh/vertices' in f:
                del f['mesh/vertices']
            if 'mesh/faces' in f:
                del f['mesh/faces']
           
            f.create_dataset('decomp/vertices', data=mesh_decomp.vertices, compression='gzip')
            f.create_dataset('decomp/faces', data=mesh_decomp.faces, compression='gzip')
            f.create_dataset('mesh/vertices', data=mesh.vertices, compression='gzip')
            f.create_dataset('mesh/faces', data=mesh.faces, compression='gzip')
        return target_h5_path
    def preview_meshes_one_by_one(self, max_objects=800):
        idx = [0]
        last_call_time = [0]

        mesh, _ = self.get_mesh_from_file(idx[0])
        if mesh is None:
            print(f"Could not load mesh at index {idx[0]}")
            return

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="Mesh Preview", width=800, height=600)

        current_mesh = o3d.geometry.TriangleMesh()
        current_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        current_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
        current_mesh.compute_vertex_normals()
        vis.add_geometry(current_mesh)

        def next_mesh(vis):
            now = time.time()
            if now - last_call_time[0] < 0.2:
                return False  # Skip if called too soon after the last one
            last_call_time[0] = now

            idx[0] += 1
            if idx[0] >= max_objects:
                print("Reached the end of mesh list.")
                vis.destroy_window()
                return False

            try:
                mesh, _ = self.get_mesh_from_file(idx[0])
                current_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
                current_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
                current_mesh.compute_vertex_normals()
                current_mesh.paint_uniform_color([0.6, 0.6, 0.6])
                vis.update_geometry(current_mesh)
                vis.poll_events()
                vis.update_renderer()
                print(f"Loaded mesh index: {idx[0]}")
            except Exception as e:
                print(f"Failed to load mesh {idx[0]}: {e}")
            return False

        vis.register_key_callback(32, next_mesh)

        print("Press SPACEBAR to load the next mesh.")
        vis.run()
        vis.destroy_window()
    def preview_mesh_at_index(self, index: int):
        """
        Preview a single mesh at a specific index using Open3D.

        Parameters:
        - index (int): Index of the mesh to load and display.
        """
        try:
            mesh, _ = self.get_mesh_from_file(index)
            if mesh is None:
                print(f"Mesh at index {index} could not be loaded.")
                return
            print(f"Loaded mesh at index {index}: {mesh}")
            # Convert to Open3D TriangleMesh
            o3d_mesh = o3d.geometry.TriangleMesh()
            o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
            o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
            o3d_mesh.compute_vertex_normals()
            o3d_mesh.paint_uniform_color([0.6, 0.6, 0.6])

            print(f"Displaying mesh at index {index}")
            o3d.visualization.draw_geometries([o3d_mesh], window_name=f"Mesh {index}")

        except Exception as e:
            print(f"Error displaying mesh at index {index}: {e}")

    def load_mesh_from_file(self, object_id: int) -> trimesh.Trimesh:
        
        file_path = self.get_path_to_object(object_id)
        import h5py
        # self.print_h5_keys(file_path)
        with h5py.File(file_path, "r") as h5:
            # print(h5["mesh"].keys())
            # print(h5["decomp"].keys())
            vertices = h5["mesh/vertices"][:]
            faces = h5["mesh/faces"][:]
            decomp_parts = h5["decomp/parts"][:]
            decomp_vertices = h5["decomp/vertices"][:]
            decomp_faces = h5["decomp/faces"][:]
            parts = h5["decomp/parts"][:]
            mass = h5["inertia/mass"][:][0]
            
            inertia = h5["inertia/tensor"][:]

            if "colors" in h5["decomp"].keys():
                color = h5["decomp/colors"][:]
            else:
                color = None
        return trimesh.Trimesh(vertices=decomp_vertices, faces=decomp_faces, process=False),trimesh.Trimesh(vertices=vertices, faces=faces, process=False), parts, color, mass, inertia
    def is_inside_workspace_body(self, mesh: trimesh.Trimesh) -> bool:
        """
        Check if a mesh is fully inside the 3D workspace volume defined by a convex hull
        of 4 base corners and a camera apex using trimesh.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            The object mesh to test.

        corners : np.ndarray
            Array of shape (4, 3) defining the workspace base corners (must be ordered
            consistently, e.g., [top_left, top_right, bottom_right, bottom_left]).

        camera_center : np.ndarray
            The apex of the pyramid (camera position).

        Returns
        -------
        bool
            True if the mesh is entirely within the workspace hull.
        """
        corners= self.corners
        camera_center = self.camera_center
        # Combine base corners and apex into one point cloud
        hull_points = np.vstack([corners, camera_center])

        # Build convex hull mesh
        workspace_hull = trimesh.convex.convex_hull(hull_points)

        # Ensure hull is watertight for contains() to work
        if not workspace_hull.is_watertight:
            print("Warning: Workspace hull is not watertight. Results may be unreliable.")
            return False

        # Test if all mesh vertices are inside the convex hull
        return np.all(workspace_hull.contains(mesh.vertices))
                    
    
    def is_inside_workspace(self, aabb) -> bool:
        """
        Check if an object's AABB is fully inside the workspace.

        Parameters
        ----------
        aabb : np.ndarray
            AABB of the object, shape (2, 3) with [min_bound, max_bound]

        Returns
        -------
        bool
            True if the object is fully inside the workspace
        """
        # For trapezoidal workspace, this is more complex
        if self.trapezoidal_workspace:
            # Check corners of the AABB against the workspace polygon in 2D
            # Extract the corner points of the AABB
            corners_aabb = np.array([
                [aabb[0, 0], aabb[0, 1]],  # min_x, min_y
                [aabb[1, 0], aabb[0, 1]],  # max_x, min_y
                [aabb[1, 0], aabb[1, 1]],  # max_x, max_y
                [aabb[0, 0], aabb[1, 1]],  # min_x, max_y
            ])

            # Create 2D polygon of workspace
            workspace_poly = np.array([
                [self.corners[0][0], self.corners[0][1]],  # top_left
                [self.corners[1][0], self.corners[1][1]],  # top_right
                [self.corners[3][0], self.corners[3][1]],  # bottom_right
                [self.corners[2][0], self.corners[2][1]],  # bottom_left
            ])

            # Check if all AABB corners are inside the workspace polygon
            from matplotlib.path import Path
           
            path = Path(workspace_poly)
            return np.all(path.contains_points(corners_aabb))

        else:
            # For rectangular workspace, check against min/max bounds
            min_x = self.workspace_origin[0]
            min_y = self.workspace_origin[1]
            max_x = min_x + self.workspace_dims[0]
            max_y = min_y + self.workspace_dims[1]

            return (aabb[0, 0] >= min_x and aabb[1, 0] <= max_x and
                    aabb[0, 1] >= min_y and aabb[1, 1] <= max_y)
   
    def get_mesh_from_file(self, object_id: int) -> trimesh.Trimesh:
        decomp_mesh,mesh, parts, colors, mass, inertia = self.load_mesh_from_file(object_id)
        return mesh, mass

    # def place_object(self, object_id: int, scale: float= 0, rotation=[0, 0, 0], max_attempts: int = 200) -> bool:
    #     decomp_mesh, mesh, parts, colors, mass, inertia = self.load_mesh_from_file(object_id)
   
    #     if self.object_workspace_ratio is not None:
    #         max_object_dim = self.object_workspace_ratio * self.workspace_dims[0]
    #         decomp_mesh = self.scale_to_fit(decomp_mesh, max_object_dim)
    #         mesh = self.scale_to_fit(mesh, max_object_dim)
    #      

    #     if scale > 0:
    #         decomp_mesh.apply_scale(scale)
    #         mesh.apply_scale(scale)
    #         if self.scale_mass:
    #             mass = mass*scale

    #     if self.load_inertia and self.scale_inertia:
    #         NotImplementedError("Scaling inertia not implemented yet")

        
    #     mesh_rotated = rotate_mesh(mesh, *rotation)
    #     decomp_mesh_rotated = rotate_mesh(decomp_mesh, *rotation)
        

    #     for attempt in range(max_attempts):
    #         size = mesh.extents
    #         if self.trapezoidal_workspace:
    #             position_xy = self.sample_surface_position_from_corners(size).flatten()
                
    #         else:
    #             position_xy = self.sample_surface_position(size)

    #         # Calculate the current center of the mesh
    #         mesh_center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
            
    #         # Calculate the translation offset needed to move the center to the sampled position
    #         offset = position_xy - mesh_center
            
    #         # Create a copy and translate by the offset
    #         mesh_translated = mesh_rotated.copy()
    #         # Translate XY to the sampled position
    #         mesh_center_xy = (mesh_translated.bounds[0][:2] + mesh_translated.bounds[1][:2]) / 2.0
    #         xy_offset = position_xy[:2] - mesh_center_xy
    #         mesh_translated.apply_translation([*xy_offset, 0.0])

    #         # Compute how much to shift Z so the bottom touches the support surface
    #         min_z = mesh_translated.bounds[0][2]
    #         z_offset = self.workspace_z - min_z
    #         mesh_translated.apply_translation([0.0, 0.0, z_offset])
    #         position = mesh_translated.bounds.mean(axis=0) 
    #         # Check for collision
    #         aabb = np.vstack((mesh_translated.bounds[0], mesh_translated.bounds[1]))
            
    #         # Debug message on last few attempts
    #         if attempt > max_attempts - 5:
    #             print(f"Attempt {attempt}: Position {position}, AABB: {aabb}")
    #         if not self.check_collision(aabb) and self.is_inside_workspace(aabb):
    #             if hasattr(self, 'camera_center'):
                
    #                 if self.is_inside_workspace_body(mesh_translated):
    #                     # mesh.visual.colors = (colors * 255).astype(np.uint8)  # store in trimesh for consistency
    #                     self.placed_meshes.append(mesh)
    #                     self.placed_aabbs.append(aabb)
    #                     self.placed_positions.append(position)
    #                     self.object_idcs.append(object_id)
    #                     self.object_colors.append(colors)
    #                     self.convex_parts.append(parts)
    #                     # Create absolute path for temporary file storage
    #                     tmp_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shapenet", "tmp")
    #                     os.makedirs(tmp_dir, exist_ok=True)  # Ensure the directory exists

    #                     # Store the rotated mesh for visualization
    #                     self.rotations.append(rotation)
    #                     self.updated_h5s.append(self.update_h5_with_trimesh(decomp_mesh, mesh, self.get_path_to_object(object_id), tmp_dir))
    #                     if self.set_true_mass:
    #                         self.masses.append(mass)
    #                     else:
    #                         self.masses.append(self.default_mass)
    #                     if self.load_inertia:
    #                         self.inertias.append(inertia)    
    #                     else:
    #                         self.inertias.append(np.eye(3))
    #                     if rotation is not None: 
    #                         self.rotations.append(rotation)
    #                     return True
    #             else:
    #                 # mesh.visual.colors = (colors * 255).astype(np.uint8)  # store in trimesh for consistency
    #                 self.placed_meshes.append(mesh)
    #                 self.convex_parts.append(parts)
    #                 self.placed_aabbs.append(aabb)
    #                 self.placed_positions.append(position)
    #                 self.object_idcs.append(object_id)
    #                 self.object_colors.append(colors)
    #                 if self.set_true_mass:
    #                     self.masses.append(mass)
    #                 else:
    #                     self.masses.append(self.default_mass)
    #                 if self.load_inertia:
    #                     self.inertias.append(inertia)    
    #                 else:
    #                     self.inertias.append(np.eye(3))
    #                 if rotation is not None: 
    #                         self.rotations.append(rotation)
    #                 return True

    #     print(f"Failed to place object {object_id} after {max_attempts} attempts.")
    #     return False
    def place_object(self, object_id: int, scale: float = 0, rotation=[0, 0, 0], max_attempts: int = 200) -> bool:
        decomp_mesh, mesh, parts, colors, mass, inertia = self.load_mesh_from_file(object_id)

        # Always apply workspace-fit scaling first if ratio is defined
        if self.object_workspace_ratio is not None:
            max_object_dim = self.object_workspace_ratio * self.workspace_dims[0]
            decomp_mesh = self.scale_to_fit(decomp_mesh, max_object_dim)
            mesh = self.scale_to_fit(mesh, max_object_dim)

        # Apply user-specified scale after workspace-fit scaling
        if scale > 0:
            decomp_mesh.apply_scale(scale)
            mesh.apply_scale(scale)
            if self.scale_mass:
                mass *= scale  # approximate linear scaling of mass

        if self.load_inertia and self.scale_inertia:
            if scale > 0:
                inertia *= scale ** 5  # scale inertia tensor properly
            else:
                raise ValueError("Inertia scaling requested but 'scale' is not positive.")

        mesh_rotated = rotate_mesh(mesh, *rotation)
        decomp_mesh_rotated = rotate_mesh(decomp_mesh, *rotation)

        for attempt in range(max_attempts):
            size = mesh.extents

            # Sample XY surface position
            position_xy = (self.sample_surface_position_from_corners(size).flatten()
                           if self.trapezoidal_workspace else self.sample_surface_position(size))

            # Center mesh at sampled XY position
            mesh_translated = mesh_rotated.copy()
            mesh_center_xy = (mesh_translated.bounds[0][:2] + mesh_translated.bounds[1][:2]) / 2.0
            xy_offset = position_xy[:2] - mesh_center_xy
            mesh_translated.apply_translation([*xy_offset, 0.0])

            # Shift Z so mesh sits on support surface
            min_z = mesh_translated.bounds[0][2]
            z_offset = self.workspace_z - min_z
            mesh_translated.apply_translation([0.0, 0.0, z_offset])
            position = mesh_translated.bounds.mean(axis=0)

            aabb = np.vstack((mesh_translated.bounds[0], mesh_translated.bounds[1]))

            if attempt > max_attempts - 5:
                print(f"Attempt {attempt}: Position {position}, AABB: {aabb}")

            if not self.check_collision(aabb) and self.is_inside_workspace(aabb):
                if hasattr(self, 'camera_center'):
                    if not self.is_inside_workspace_body(mesh_translated):
                        continue  # fail this placement
                    # Save data
                    self._store_object_info(decomp_mesh_rotated, mesh_rotated, parts, colors, mass, inertia, aabb, position, object_id, rotation, scale)
                    return True
                else:
                    self._store_object_info(decomp_mesh_rotated, mesh_rotated, parts, colors, mass, inertia, aabb, position, object_id, rotation, scale)
                    return True

        print(f"Failed to place object {object_id} after {max_attempts} attempts.")
        return False

    def _store_object_info(self, decomp_mesh, mesh, parts, colors, mass, inertia, aabb, position, object_id, rotation, scale):
        """Helper to store placed object metadata."""
        self.placed_meshes.append(mesh)
        self.convex_parts.append(parts)
        self.placed_aabbs.append(aabb)
        self.placed_positions.append(position)
        self.object_idcs.append(object_id)
        self.object_colors.append(colors)
        self.masses.append(mass if self.set_true_mass else self.default_mass)
        self.inertias.append(inertia if self.load_inertia else np.eye(3))
        self.rotations.append(rotation)
        if hasattr(self, "applied_scales"):
            self.applied_scales.append(scale)
        # Save mesh to temp directory if h5 update is required
        if hasattr(self, 'camera_center'):
            tmp_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shapenet", "tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            self.updated_h5s.append(self.update_h5_with_trimesh(decomp_mesh, mesh, self.get_path_to_object(object_id), tmp_dir))

    def place_primitive_object(self, object_id: int, primitive_dimensions: float= 0, rotation=[0, 0, 0], mass=0.1) -> bool:
        position = self.sample_surface_position_from_corners(size=0.1)
        self.placed_positions.append(position)
        self.object_ids.append(object_id)
        self.rotations.append(rotation)
        self.dimensions.append(primitive_dimensions)
        self.object_idcs.append(object_id)
        self.masses.append(mass)
    def place_multiple_objects(self, object_ids: list[int]) -> None:
        
        for _, object in object_ids.items():
            object_idx = object["idx"]
            object_scale = object["scale"]
            object_rotation = object["rotation"]
        
            self.place_object(object_idx, object_scale, object_rotation)


    def face_to_vertex_colors(self,vertices, faces, face_colors):
        vertex_color_accum = defaultdict(list)
        # for face, color in zip(faces, face_colors[:, :3] / 255.0):  # ignore alpha
        for face, color in zip(faces, face_colors):
            for v in face:
                vertex_color_accum[v].append(color)

        vertex_colors = np.zeros((vertices.shape[0], 3), dtype=np.float32)
        for vid, colors in vertex_color_accum.items():
            vertex_colors[vid] = np.mean(colors, axis=0)

        return vertex_colors
    def log_scene_details(self, object_config: dict=None):
        """
        Log object placement details including name, position, rotation, translation, scale, and mass.
        
        Parameters
        ----------
        object_config : dict
            Dictionary with object names as keys and attributes like idx, scale, etc.
        """
        print("\n=== Scene Object Placement Log ===")
        scene_data = {}
        for i, object_id in enumerate(self.object_idcs):
            # Find the object name from the config dict
            object_name = None
            for name, data in object_config.items():
                if data['idx'] == object_id:
                    object_name = name
                    break

            if object_name is None:
                object_name = f"unknown_{object_id}"

            position = self.placed_positions[i]
            rotation = self.rotations[i] if i < len(self.rotations) else (0, 0, 0)
            translation = position - self.workspace_origin
            scale = object_config [object_name].get('scale', 1.0)
            mass = self.masses[i]
            if len(self.inertias) > 0:
                inertia = self.inertias[i].tolist() if isinstance(self.inertias[i], np.ndarray) else self.inertias[i]
            else:
                inertia = np.eye(3).tolist()

            print(f"Object:     {object_name}")
            print(f"  Index:      {object_id}")
            print(f"  Position:   {position}")
            print(f"  Rotation:   {rotation}")
            print(f"  Translation:{translation}")
            print(f"  Scaling:    {scale}")
            print(f"  Mass:       {mass:.4f}")
            print(f"  Inertia:    {inertia}")
            print("-----------------------------------")
            scene_data[object_name] = {
            "index": object_id,
            "position": position,
            "rotation": rotation,
            "translation": translation,
            "scale": scale,
            "mass": float(mass),
            "inertia": inertia
            }
        return scene_data
    def render_scene(self):
        
        for i, mesh in enumerate(self.placed_meshes):
            t_mesh = o3d.t.geometry.TriangleMesh()
            t_mesh.vertex.positions = o3d.core.Tensor(mesh.vertices, o3d.core.float32)
            t_mesh.triangle.indices = o3d.core.Tensor(mesh.faces, o3d.core.int32)

            if self.object_colors[0] is not None:
                face_colors = self.object_colors[i]
                vertex_colors = self.face_to_vertex_colors(mesh.vertices, mesh.faces, face_colors)
                self.vertex_colors.append(vertex_colors)
                t_mesh.vertex.colors = o3d.core.Tensor(vertex_colors, o3d.core.float32)
            else:
                t_mesh.paint_uniform_color([0.5, 0.5, 0.5])

            t_mesh.compute_vertex_normals()
            legacy_mesh = t_mesh.to_legacy()
            self.o3d_meshes.append(legacy_mesh)

        # Add legacy workspace mesh
        if self.trapezoidal_workspace:
            # Create a plane using the four corner points

            plane_vertices = np.array([
            self.corners[0].flatten(),  # top_left
            self.corners[1].flatten(),  # top_right
            self.corners[2].flatten(),  # bottom_left
            self.corners[3].flatten(),  # bottom_right
            ])
            plane_vertices[:,2] = 0
            # Define triangles (two triangles to form a quad)
            plane_triangles = np.array([
            [1, 0, 3],  # top_right, top_left, bottom_right
            [3, 0, 2]   # bottom_right, top_left, bottom_left
            ])
            
            plane = o3d.geometry.TriangleMesh()
            plane.vertices = o3d.utility.Vector3dVector(plane_vertices)
            plane.triangles = o3d.utility.Vector3iVector(plane_triangles)
        else:
            # Fallback to rectangular workspace
            plane = o3d.geometry.TriangleMesh.create_box(
            width=self.workspace_dims[0],
            height=self.workspace_dims[1],
            depth=0.001
            )
        plane.translate(self.workspace_origin)
        plane.paint_uniform_color([0.8, 0.8, 0.8])
        self.o3d_meshes.append(plane)

        
    def visualize_scene(self):
        o3d.visualization.draw_geometries(self.o3d_meshes)

    def get_object_id(self, obj_idx : int) -> str:
        self.files = self.get_filenames_in_directory()
        return self.files[obj_idx]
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
    def get_path_to_object(self, obj_idx : int) -> str:
        return self.path+"/"+self.get_object_id(obj_idx)
    
    def add_objects_to_scene(self, C: ry.Config) -> None:
        """
        Adds an object to the RAI scene.

        :param C: RAI configuration object.
        :param object_id: ID of the object to add.
        """
        
        debug_frames = []
        for object_idx in range(len(self.object_idcs)):

            # vert, tri, col = self.get_vertices_faces_by_index(object_idx)
            frames =[]
            
            # print(f'mesh_{self.object_idcs[object_idx]}')
            # print(f'/shapenet/models/{self.files[object_idx]}')
            with h5py.File(self.updated_h5s[object_idx], "r") as h5:
                print(h5["mesh"].keys())
                # print(h5["decomp"].keys())
                vertices = h5["mesh/vertices"][:]
                faces = h5["mesh/faces"][:]
                decomp_vertices = h5["decomp/vertices"][:]
                decomp_faces = h5["decomp/faces"][:]
                decomp_mesh = trimesh.Trimesh(vertices=decomp_vertices, faces=decomp_faces, process=False)
                mesh= trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                # print("COPY decomp mesh extends", decomp_mesh.extents)
                # print("COPY mesh extends", mesh.extents)
                if "colors" in h5["decomp"].keys():
                    color = h5["decomp/colors"][:]
                else:
                    color = None
            # print("COPY h5 PATH ", self.updated_h5s[object_idx])
            if self.set_true_mass:
                mass = self.masses[object_idx]
            else:
                mass = self.default_mass
            if self.rotations:
                alpha, beta, gamma = self.rotations[object_idx]
            else:
                alpha, beta, gamma = 0, 0, 0
            print('OBJECT INERTIA:', self.inertias[object_idx])
            if ry.__version__ == '0.2.9.dev2':
                debug_frame = {
                    "vertices": decomp_mesh.vertices,
                    "faces": decomp_mesh.faces,
                    "cvxParts": self.convex_parts[object_idx],
                    "mass": mass,
                    "inertia": self.inertias[object_idx],
                    "position": self.placed_positions[object_idx],
                    "rotation": getQuaternionFromRotation(alpha, beta, gamma),
                    "colors": self.object_colors[object_idx]
                }
                debug_frames.append(debug_frame)
                converted_colors = self.object_colors[object_idx]
                f = C.addFrame(f'mesh_{self.object_idcs[object_idx]}')
                f.setMesh(decomp_mesh.vertices, decomp_mesh.faces, cvxParts=self.convex_parts[object_idx], colors=converted_colors)
                f.setMass(mass,self.inertias[object_idx])
                f.setPosition(self.placed_positions[object_idx])
                f.setQuaternion(getQuaternionFromRotation(alpha,beta,gamma)) 
                f.convertDecomposedShapeToChildFrames()
                
                attr = f.getAttributes()#   
                
                print('attributes',attr)
            else:
                # C.addFrame(f'mesh_{self.object_idcs[object_idx]}','', f'mesh_decomp: <{self.updated_h5s[object_idx]}>').setMass(mass).setPosition(self.placed_positions[object_idx]).setQuaternion(getQuaternionFromRotation(alpha,beta,gamma))
                C.addFrame(f'mesh_{self.object_idcs[object_idx]}','', f'mesh_decomp: <{self.updated_h5s[object_idx]}>').setMass(mass).setPosition(self.placed_positions[object_idx]).setQuaternion(getQuaternionFromRotation(alpha,beta,gamma))  #.setContact(1).setMesh(vert,tri).setPosition(self.placed_positions[object_idx])
            frames.append(f'mesh_{self.object_idcs[object_idx]}')
        with open("debug_scene.pkl", "wb") as f:
            pickle.dump(debug_frames, f) 
        return frames
    
    def add_primitive_objects_to_scene(self, C: ry.Config) -> None:
        """
        Adds an object to the RAI scene.

        :param C: RAI configuration object.
        :param object_id: ID of the object to add.
        """
        
        
        for i, object_id in enumerate(self.object_ids):

            
            frames =[]
            frame_id = f'mesh_{object_id}'
            if self.rotations:
                alpha, beta, gamma = self.rotations[i]
            else:
                alpha, beta, gamma = 0, 0, 0

            rotation = getQuaternionFromRotation(alpha,beta,gamma)
            position = self.placed_positions[i]
            if self.masses:
                mass = self.masses[i]
            else:
                mass = self.default_mass
            f = C.addFrame(frame_id)
            f.setShape(self._shape_builder(object_id), self.dimensions[i])
            f.setMass(mass)
            f.setPosition(position)
            f.setQuaternion(rotation) 
       
            frames.append(frame_id)
        return frames
    def _shape_builder(self, id):
        if id == 'box':
            return  ry.ST.ssBox
        elif id == 'cylinder':    
            return ry.ST.ssCylinder
        # elif id == 'sphere':
        #     return ry.ST.ss
        # elif id == 'capsule':
        #     return ry.ST.capsule
    def get_vertices_faces_by_index(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the vertices and faces for a specific placed object.
s        Parameters
        ----------
        index : int
            The index of the placed object in the scene.

        Returns
        -------
        vertices : np.ndarray
            Array of shape (N, 3) containing the vertex coordinates.

        faces : np.ndarray
            Array of shape (M, 3) containing face indices (into vertices).
        """
        if index < 0:
            raise IndexError(f"Object index {index} is out of range.")

        mesh = self.placed_meshes[index]
        vertices = mesh.vertices.copy()
        faces = mesh.faces.copy()
        colors = self.vertex_colors[index]
        return vertices, faces, colors

if __name__ == "__main__":

    GRASP_SHAKE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXPERIMENT_DIR = os.path.dirname(GRASP_SHAKE_DIR)

    DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")
    SCENES = load_config(os.path.join(EXPERIMENT_DIR,"scenes.yaml"))
    builder = ShapenetSceneBuilder(DATA_PATH)#,SCENES['SETTINGS']['workspace_origin'], SCENES['SETTINGS']['workspace_dimensions'], seed=22)
    C = ry.Config()
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
    bot = ry.BotOp(C, useRealRobot=False)
    bot.sync(C, 2)
    _, _, points = bot.getImageDepthPcl("topCamera")
    camera_center = C.getFrame("topCamera").getPosition()
    top_right = points[0,-1,:]
    top_left = points[0,0,:]
    bottom_right = points[-1,-1,:]
    bottom_left = points[-1,0,:]
    top_right = np.append(top_right, 1).reshape((4,1))
    top_left = np.append(top_left, 1).reshape((4,1))
    bottom_right = np.append(bottom_right, 1).reshape((4,1))
    bottom_left = np.append(bottom_left, 1).reshape((4,1))
    ws_coors = np.array([top_left, top_right, bottom_left,  bottom_right])
    H_I_C = C.getFrame("topCamera").getTransform()
    ws_coors_I = np.matmul(H_I_C, ws_coors)
    ws_coors_I = ws_coors_I[:,:3]
    center = builder.set_workspace_body([ws_coors_I[0].flatten() , ws_coors_I[1].flatten() , ws_coors_I[2].flatten() , ws_coors_I[3].flatten()], camera_center=camera_center)
    C.addFrame('center').setPosition(center).setShape(ry.ST.marker, [.1])
    C.addFrame('top_left').setPosition(ws_coors_I[0]).setShape(ry.ST.marker, [.1])
    C.addFrame('top_right').setPosition(ws_coors_I[1]).setShape(ry.ST.marker, [.1])
    C.addFrame('bottom_left').setPosition(ws_coors_I[2]).setShape(ry.ST.marker, [.1])
    C.addFrame('bottom_right').setPosition(ws_coors_I[3]).setShape(ry.ST.marker, [.1])
    pcloud= convert_to_set(points)
    C.addFrame('pcl', 'topCamera').setPointCloud(pcloud, [255,0,0])
    C.view(True)
    scene = SCENES["SCENES"]['scene2']
    builder.place_multiple_objects(scene)
    builder.render_scene()
    builder.add_objects_to_scene(C)
    C.view(True)