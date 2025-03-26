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
class ShapenetSceneBuilder:
    def __init__(self, path_to_shapenet: str, object_workspace_ratio=0.1,  seed: int = 200):
        self.path = path_to_shapenet
        self.workspace_origin = []
        self.workspace_dims = []
        self.rng = np.random.default_rng(seed)
        self.placed_aabbs = []
        self.placed_meshes = []
        self.placed_positions = []
        self.object_idcs=[]
        self.object_colors = []
        self.vertex_colors = []
        self.o3d_meshes = []
        self.camera_center = []
        self.trapezoidal_workspace = False
        self.object_workspace_ratio =object_workspace_ratio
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
        self.placed_positions = []
        self.object_idcs=[]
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
        corners : np.ndarray
            Four corner points of the workspace, shape (4, 3)
            Expected order: [top_left, top_right, bottom_left, bottom_right]
            
        Returns
        -------
        np.ndarray
            Sampled position [x, y, z]
        """
        top_left = self.corners[0]
        top_right = self.corners[1]
        bottom_left = self.corners[2]
        bottom_right = self.corners[3]

        # Sample two random values between 0 and 1
        u = self.rng.uniform(0.0, 1.0)
        v = self.rng.uniform(0.0, 1.0)
        
        # Adjust for object size to ensure it stays within bounds
        # Create margins based on object size
        margin_u = size[0] / (np.linalg.norm(top_right - top_left) + 1e-6)
        margin_v = size[1] / (np.linalg.norm(bottom_left - top_left) + 1e-6)
        
        # Adjust sampling range to account for object size
        u = margin_u + u * (1 - 2 * margin_u)
        v = margin_v + v * (1 - 2 * margin_v)
        
        # Bilinear interpolation to get position within quadrilateral
        position = (1 - u) * (1 - v) * top_left + \
                   u * (1 - v) * top_right + \
                   (1 - u) * v * bottom_left + \
                   u * v * bottom_right
        
        # Set z value using workspace origin
        position[2] = self.workspace_z + (size[2] / 2) 
        
        return position

    def load_mesh_from_file(self, object_id: int) -> trimesh.Trimesh:
        
        file_path = self.get_path_to_object(object_id)
        import h5py
        with h5py.File(file_path, "r") as h5:
            # print(h5["mesh"].keys())
            # print(h5["decomp"].keys())
            vertices = h5["mesh/vertices"][:]
            faces = h5["mesh/faces"][:]
            if "colors" in h5["decomp"].keys():
                color = h5["decomp/colors"][:]
            else:
                color = None
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), color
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
        
    def place_object(self, object_id: int, max_attempts: int = 200) -> bool:
        mesh, colors = self.load_mesh_from_file(object_id)
        max_object_dim = self.object_workspace_ratio * self.workspace_dims[0]
        mesh = self.scale_to_fit(mesh, max_object_dim)
        # if colors.max() > 1.0:
        #     colors = colors / 255.0  # Normalize if in 0–255
        # avg_color = colors.mean(axis=0)

        for attempt in range(max_attempts):
            size = mesh.extents
            if self.trapezoidal_workspace:
                position = self.sample_surface_position_from_corners(size).flatten()
                
            else:
                position = self.sample_surface_position(size)

            # Calculate the current center of the mesh
            mesh_center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
            
            # Calculate the translation offset needed to move the center to the sampled position
            offset = position - mesh_center
            
            # Create a copy and translate by the offset
            mesh_translated = mesh.copy()
            mesh_translated.apply_translation(offset)
            
            # Check for collision
            aabb = np.vstack((mesh_translated.bounds[0], mesh_translated.bounds[1]))
            
            # Debug message on last few attempts
            if attempt > max_attempts - 5:
                print(f"Attempt {attempt}: Position {position}, AABB: {aabb}")
            if not self.check_collision(aabb) and self.is_inside_workspace(aabb):
                if hasattr(self, 'camera_center'):
                
                    if self.is_inside_workspace_body(mesh_translated):
                        # mesh.visual.colors = (colors * 255).astype(np.uint8)  # store in trimesh for consistency
                        self.placed_meshes.append(mesh_translated)
                        self.placed_aabbs.append(aabb)
                        self.placed_positions.append(position)
                        self.object_idcs.append(object_id)
                        self.object_colors.append(colors)
                        return True
                else:
                    # mesh.visual.colors = (colors * 255).astype(np.uint8)  # store in trimesh for consistency
                    self.placed_meshes.append(mesh_translated)
                    self.placed_aabbs.append(aabb)
                    self.placed_positions.append(position)
                    self.object_idcs.append(object_id)
                    self.object_colors.append(colors)
                    return True

        print(f"Failed to place object {object_id} after {max_attempts} attempts.")
        return False

    def place_multiple_objects(self, object_ids: list[int]) -> None:
        
        for obj_id in object_ids:
            self.place_object(obj_id)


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
        files = self.get_filenames_in_directory()
        return files[obj_idx]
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
        
        
        for object_idx in range(len(self.object_idcs)):

            vert, tri, col = self.get_vertices_faces_by_index(object_idx)
            print(f'mesh_{self.object_idcs[object_idx]}')
            C.addFrame(f'mesh_{self.object_idcs[object_idx]}').setMesh(vert,tri).setMass(-1).setContact(1)  #.setQuaternion(getQuaternionFromRotation(-67,0,0)).setPosition(self.placed_positions[object_idx])
        return C
    
    def get_vertices_faces_by_index(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the vertices and faces for a specific placed object.

        Parameters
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