import os
import numpy as np
import h5py

import robotic as ry
import trimesh
import open3d as o3d

class ShapenetSceneBuilder:
    def __init__(self, path_to_shapenet: str, workspace_origin: list[float], workspace_dims: list[float], seed: int = 42):
        self.path = path_to_shapenet
        self.workspace_origin = np.array(workspace_origin)
        self.workspace_dims = np.array(workspace_dims)
        self.rng = np.random.default_rng(seed)
        self.placed_aabbs = []
        self.placed_meshes = []
        self.placed_positions = []
        self.object_idcs=[]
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

    def load_mesh_from_file(self, object_id: int) -> trimesh.Trimesh:
        
        file_path = self.get_path_to_object(object_id)
        import h5py
        with h5py.File(file_path, "r") as h5:
            vertices = h5["mesh/vertices"][:]
            faces = h5["mesh/faces"][:]
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    def place_object(self, object_id: int, max_attempts: int = 100) -> bool:
        mesh = self.load_mesh_from_file(object_id)
        max_object_dim = 0.4 * self.workspace_dims[0]
        mesh = self.scale_to_fit(mesh, max_object_dim)

        for _ in range(max_attempts):
            size = mesh.extents
            position = self.sample_surface_position(size)
            mesh_translated = mesh.copy()
            mesh_translated.apply_translation(position - mesh.bounds[0])

            aabb = np.vstack((mesh_translated.bounds[0], mesh_translated.bounds[1]))
            if not self.check_collision(aabb):
                self.placed_meshes.append(mesh_translated)
                self.placed_aabbs.append(aabb)
                self.placed_positions.append(position)
                self.object_idcs.append(object_id)
                return True

        print(f"Failed to place object {object_id} after {max_attempts} attempts.")
        return False

    def place_multiple_objects(self, object_ids: list[int]) -> None:
        
        for obj_id in object_ids:
            self.place_object(obj_id)

    def visualize_scene(self):
        o3d_meshes = []
        for mesh in self.placed_meshes:
            o3d_mesh = o3d.geometry.TriangleMesh()
            o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
            o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
            o3d_mesh.compute_vertex_normals()
            o3d_mesh.paint_uniform_color(np.random.rand(3))  # Random color
            o3d_meshes.append(o3d_mesh)

        # Add workspace surface
        plane = o3d.geometry.TriangleMesh.create_box(
            width=self.workspace_dims[0],
            height=self.workspace_dims[1],
            depth=0.001
        )
        plane.translate(self.workspace_origin)
        plane.paint_uniform_color([0.8, 0.8, 0.8])
        o3d_meshes.append(plane)

        o3d.visualization.draw_geometries(o3d_meshes)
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

            vert, tri = self.get_vertices_faces_by_index(object_idx)
            C.addFrame(f'mesh_{self.object_idcs[object_idx]}').setPosition(self.placed_positions[object_idx]).setMesh(vert,tri).setMass(.1).setContact(True).setColor([1,0,0])  #.setQuaternion(getQuaternionFromRotation(-67,0,0)).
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

        return vertices, faces

if __name__ == "__main__":

    GRASP_SHAKE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXPERIMENT_DIR = os.path.dirname(GRASP_SHAKE_DIR)

    DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")

    # Set up workspace (1m x 1m x 0.3m, origin at 0)
    workspace_origin = [-0.25, 0.05, 0.325]
    workspace_dims = [0.5, 0.5, 0.0]

    # Path to directory with ShapeNet .h5 files



    C = ry.Config()

    C.addFrame('marker').setPosition([0.0,0.0,0.0]).setShape(ry.ST.marker, [.1])
    C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))

    builder = ShapenetSceneBuilder(DATA_PATH, workspace_origin, workspace_dims, seed=123)

    # Place several objects
    object_ids = [3, 11, 12, 77, 223]  # from your `ShapnetObjects` enum
    builder.place_multiple_objects(object_ids)
    builder.add_objects_to_scene(C)

    C.view(True)
    # Visualize in Open3D
    builder.visualize_scene()