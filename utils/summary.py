import numpy as np
import json
import os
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
    def __init__(self, name, scene):
        self.data = {
            "name": name,
            "scene": scene,
            "num_inferences": 0,
            "count_per_scene": 0,
            "boundary_grasps": [],
            "total_grasps": [],
            "komo_cost": [],
            "optimal_grasps": [],
            "successful_grasps": 0
        }

    def log_inference_count(self):
        self.data["num_inferences"] += 1
    def log_grasp_count_per_scene(self):
        self.data["count_per_scene"] += 1
    def log_grasps(self, total_grasps, boundary_grasps, optimal_grasp):  
        self.data["total_grasps"].append(total_grasps)
        self.data["boundary_grasps"].append(boundary_grasps)
        self.data["optimal_grasps"].append(optimal_grasp)
    def log_inhand_movement(self, inhand_movement):
        self.data["inhand_movement"] = inhand_movement
    def log_komo_cost(self, cost):
        self.data["komo_cost"].append(cost)

    def log_successful_grasps(self, metric):
        self.data["successful_grasps"] += metric

    def to_dict(self):
        return self.data
    
class Summary:
    def __init__(self, log_dir):
        self.experiments = []
        self.log_dir = log_dir

    def add_experiment(self, experiment: ExperimentLog):
        self.experiments.append(experiment.to_dict())

    def summary(self):
        print(f"--- Summary of {len(self.experiments)} experiments ---")
        for exp in self.experiments:
            print(f"Experiment: {exp['name']}")
            print(f"Scene: {exp['scene']}")
            print(f"Inferences: {exp['num_inferences']}")
            print(f"Avg KOMO Cost: {exp['komo_cost'] if exp['komo_cost'] else 'N/A'}")
            print(f"Total Grasps: {len(exp['total_grasps'])}")
            print(f"Boundary Grasps: {len(exp['boundary_grasps'])}")
            print(f"Successful Grasps: {exp['successful_grasps']}")
            print(f"Inhand Movement: {exp['inhand_movement']}") if 'inhand_movement' in exp else 'N/A'
            print("---")

    def save(self, filename="summary.json"):
        with open(os.path.join(self.log_dir, filename), "w") as f:
            json.dump(self.experiments, f, indent=2)