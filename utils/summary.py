import numpy as np
import json
import os
import pickle

# class ExperimentLog:
#     def __init__(self,name, scene):
#         self.num_inferences = 0
#         self.num_boundary_grasps = []
#         self.num_total_grasps = []
#         self.komo_cost = []
#         self.optimal_grasps = []
#         self.successful_grasps = []
#         self.name = name
#         self.scene = scene
#     def log_inference_count(self):
#         self.num_inferences += 1
#     def log_grasps(self,total_grasps, boundary_grasps, optimal_grasp):  
#         self.optimal_grasps.append(optimal_grasp)
#         self.num_boundary_grasps.append(boundary_grasps)
#         self.num_total_grasps.append(total_grasps)

#     def log_komo_cost(self, cost):
#         self.komo_cost.append(cost)   
 

#     def log_successful_grasps(self, metric):
#         self.successful_grasps = metric

# class Summary:
    
#     def __init__(self,log_dir): 
#         self.experiments = []
#         self.log_dir = log_dir
#     def add_experiment(self,experiment:ExperimentLog):
#         self.experiments.append(experiment)
#     def summary(self):
#         pass
class ExperimentLog:
    def __init__(self):
        self.data = {
            "scene_data": {},
            "num_inferences": 0,
            "count_per_scene": 0,
            "object_grasps": [],
            "total_grasps": [],
            "komo_cost": [],
            "optimal_grasps": [],
            "successful_grasps": 0
        }
    def log_scene_data(self, scene_data: dict):
        """
        Store detailed information about objects in the scene.

        Parameters
        ----------
        scene_data : dict
            Dictionary containing information about objects in the scene,
            with object names as keys and properties (position, rotation, etc.) as values.
        """
        self.data["scene_data"] = scene_data
    def log_inference_count(self):
        self.data["num_inferences"] += 1
    def log_grasp_count_per_scene(self):
        self.data["count_per_scene"] += 1
    def log_grasps(self, total_grasps, object_grasps, optimal_grasp):  
        self.data["total_grasps"].append(total_grasps)
        self.data["object_grasps"].append(object_grasps)
        self.data["optimal_grasps"].append(optimal_grasp)
    def log_inhand_movement(self, inhand_movement):
        self.data["inhand_movement"] = inhand_movement
    def log_komo_cost(self, cost):
        self.data["komo_cost"].append(cost)

    def log_successful_grasps(self, metric):
        self.data["successful_grasps"] += metric

    def to_dict(self):
        return self.data
    
# class Summary:
#     def __init__(self, log_dir):
#         self.experiments = []
#         self.log_dir = log_dir

#     def add_experiment(self, experiment: ExperimentLog):
#         self.experiments.append(experiment.to_dict())

#     def summary(self):
#         print(f"--- Summary of {len(self.experiments)} experiments ---")
#         for exp in self.experiments:
#             print(f"Experiment: {exp['name']}")
#             print(f"Scene: {exp['scene']}")
#             print(f"Inferences: {exp['num_inferences']}")
#             print(f"Avg KOMO Cost: {exp['komo_cost'] if exp['komo_cost'] else 'N/A'}")
#             print(f"Total Grasps: {len(exp['total_grasps'])}")
#             print(f"Boundary Grasps: {len(exp['boundary_grasps'])}")
#             print(f"Successful Grasps: {exp['successful_grasps']}")
#             print(f"Inhand Movement: {exp['inhand_movement']}") if 'inhand_movement' in exp else 'N/A'
#             print("---")

#     def save(self, filename="summary.json"):
#         with open(os.path.join(self.log_dir, filename), "w") as f:
#             json.dump(self.experiments, f, indent=2)

class Summary:
    def __init__(self, log_dir):
        self.experiments = {}  # Dictionary of experiments
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

    def add_experiment(self, experiment: ExperimentLog, experiment_name=None):
        """
        Add an experiment to the summary.
        
        Parameters
        ----------
        experiment : ExperimentLog
            The experiment log to add
        experiment_name : str, optional
            Name for this experiment (used as the key)
        """
        if experiment_name is None:
            # Generate a unique key if none provided
            experiment_name = f"experiment_{len(self.experiments) + 1}"
            
        # Store experiment data with the given name as key
        self.experiments[experiment_name] = experiment.to_dict()

    def summary(self):
        """Print a summary of all experiments."""
        print(f"--- Summary of {len(self.experiments)} experiments ---")
        
        for exp_name, exp_data in self.experiments.items():
            print(f"\n{exp_name}")
            
            # Print inference stats
            print(f"Inferences: {exp_data.get('num_inferences', 0)}")
            
            # Print KOMO cost statistics
            komo_costs = exp_data.get('komo_cost', [])
            if komo_costs:
                avg_cost = sum(komo_costs) / len(komo_costs)
                print(f"Avg KOMO Cost: {avg_cost:.4f}")
            else:
                print(f"KOMO Cost: N/A")
            
            # Print grasp statistics
            total_grasps = exp_data.get('total_grasps', [])
            object_grasps = exp_data.get('object_grasps', [])
            successful_grasps = exp_data.get('successful_grasps', 0)
            
            print(f"Total Grasps: {len(total_grasps)}")
            print(f"Objcect Grasps: {len(object_grasps)}")
            print(f"Successful Grasps: {successful_grasps}")
            
            # Print inhand movement if available
            if 'inhand_movement' in exp_data:
                print(f"Inhand Movement: {exp_data['inhand_movement']}")
            
            # Print scene object summary
            scene_data = exp_data.get('scene_data', {})
            if scene_data:
                print(f"\nScene Objects: {len(scene_data)} objects")
                for obj_name, obj_data in scene_data.items():
                    print(f"  - {obj_name} (ID: {obj_data['index']})")
            
            print("-" * 40)

    def json_save(self, filename="summary.json"):
        """Save all experiment data to a JSON file."""
        def convert_numpy_recursive(obj):
            """Recursively convert numpy types to native Python types."""
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.number):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_numpy_recursive(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_recursive(i) for i in obj]
            else:
                return obj
        
        # Convert the entire experiments dictionary
        json_data = convert_numpy_recursive(self.experiments)
        
        # Save to file
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, "w") as f:
            json.dump(json_data, f, indent=2)
        print(f"Saved experiment data to {filepath}")

    def pickle_save(self, filename="summary.pkl"):
        """Save all experiment data to a Pickle file."""
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, "wb") as f:
            pickle.dump(self.experiments, f)
        print(f"Saved experiment data to {filepath}")

    def get_scene_objects_report(self, experiment_name=None):
        """
        Generate a detailed report of scene objects.
        
        Parameters
        ----------
        experiment_name : str, optional
            Name of the experiment to report, or None for all experiments
        
        Returns
        -------
        str
            Formatted report of scene objects
        """
        report = []
        
        if experiment_name is not None:
            if experiment_name not in self.experiments:
                return f"No experiment found with name: {experiment_name}"
                
            experiments_to_report = {experiment_name: self.experiments[experiment_name]}
        else:
            experiments_to_report = self.experiments
        
        for exp_name, exp_data in experiments_to_report.items():
            report.append(f"\n=== Objects in {exp_name} ===")
            
            scene_data = exp_data.get('scene_data', {})
            if not scene_data:
                report.append("No scene data available")
                continue
                
            for obj_name, obj_data in scene_data.items():
                report.append(f"\nObject: {obj_name}")
                report.append(f"  Index:      {obj_data.get('index', 'N/A')}")
                report.append(f"  Position:   {obj_data.get('position', 'N/A')}")
                report.append(f"  Rotation:   {obj_data.get('rotation', 'N/A')}")
                report.append(f"  Translation:{obj_data.get('translation', 'N/A')}")
                report.append(f"  Scale:      {obj_data.get('scale', 'N/A')}")
                
                # Format mass with proper handling
                mass = obj_data.get('mass')
                if mass is not None:
                    report.append(f"  Mass:       {mass:.4f}")
                else:
                    report.append("  Mass:       N/A")
                
                # Safely include inertia if available
                if 'inertia' in obj_data:
                    report.append(f"  Inertia:    {obj_data['inertia']}")
                    
        return "\n".join(report)
    def get_train_eval_metrics(self):
        num_experiments = len(self.experiments)
        grasp_success = sum(exp['successful_grasps']/num_experiments for exp in self.experiments.values())
        avg_object_grasp_ratio = sum((len(exp['object_grasps'][0])/len(exp['total_grasps'][0]))/num_experiments for exp in self.experiments.values())
        return grasp_success, avg_object_grasp_ratio