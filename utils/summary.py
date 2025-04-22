import numpy as np
import json
import os
import pickle
from datetime import datetime
import re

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
            "successful_grasps": 0,
            "exception": None,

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
    def log_exception(self, exception):
        """
        Store exception details in the log.

        Parameters
        ----------
        exception : Exception
            The exception object to be logged.
        """
        self.data["exception"] = str(exception)
    def to_dict(self):
        return self.data


class Summary:
    def __init__(self, log_dir, model: str = None, checkpoint: str = None):
        self.model = model
        self.checkpoint = checkpoint
        self.experiments = {'experiments':{}}  # Only experiment logs
        # self.log_dir = log_dir
        # os.makedirs(log_dir, exist_ok=True)

    def add_experiment(self, experiment: ExperimentLog, experiment_name=None):
        if experiment_name is None:
            experiment_name = f"experiment_{len(self.experiments) + 1}"
        self.experiments['experiments'][experiment_name] = experiment.to_dict()

    def summary(self):
        print(f"--- Summary of {len(self.experiments)} experiments ---")
        print(f"Model: {self.model}")
        print(f"Checkpoint: {self.checkpoint}")

        for exp_name, exp_data in self.experiments['experiments'].items():
            print(f"\n{exp_name}")
            print(f"Inferences: {exp_data.get('num_inferences', 0)}")
            komo_costs = exp_data.get('komo_cost', [])
            if komo_costs:
                # Calculate average costs for sos, eq, and ineq
                avg_costs = {"sos": 0, "eq": 0, "ineq": 0}
                cost_counts = {"sos": 0, "eq": 0, "ineq": 0}

                for cost_dict in komo_costs:
                    for key in ["sos", "eq", "ineq"]:
                        if key in cost_dict:
                            avg_costs[key] += cost_dict[key]
                            cost_counts[key] += 1

                for key in avg_costs:
                    if cost_counts[key] > 0:
                        avg_costs[key] /= cost_counts[key]

                print(f"Avg SOS Cost: {avg_costs['sos']:.4f}")
                print(f"Avg EQ Cost: {avg_costs['eq']:.4f}")
                print(f"Avg INEQ Cost: {avg_costs['ineq']:.4f}")
                
                
                print(f"Avg KOMO Cost: {avg_costs['sos'] + avg_costs['eq'] + avg_costs['ineq']:.4f}")
            else:
                print("KOMO Cost: N/A")
            total_grasps = exp_data.get('total_grasps', [])
            object_grasps = exp_data.get('object_grasps', [])
            successful_grasps = exp_data.get('successful_grasps', 0)
            print(f"Total Grasps: {len(total_grasps)}")
            print(f"Object Grasps: {len(object_grasps)}")
            print(f"Successful Grasps: {successful_grasps}")
            if 'inhand_movement' in exp_data:
                print(f"Inhand Movement: {exp_data['inhand_movement']}")
            scene_data = exp_data.get('scene_data', {})
            if scene_data:
                print(f"\nScene Objects: {len(scene_data)} objects")
                for obj_name, obj_data in scene_data.items():
                    print(f"  - {obj_name} (ID: {obj_data['index']})")
            print("-" * 40)


    def pickle_save(self, file=None):
       

        data = {
            'model': self.model,
            'checkpoint': self.checkpoint,
            'experiments': self.experiments
        }
        filepath = os.path.join( file)
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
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
            if experiment_name not in self.experiments['experiments']:
                return f"No experiment found with name: {experiment_name}"
                
            experiments_to_report = {experiment_name: self.experiments['experiments'][experiment_name]}
        else:
            experiments_to_report = self.experiments['experiments']
        # Skip 'model' and 'checkpoint' keys as they're not experiments
        
        for  exp_name, exp_data in experiments_to_report.items():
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
        num_experiments = len(self.experiments['experiments'])
        grasp_success = sum(exp['successful_grasps']/num_experiments for exp in self.experiments['experiments'].values())
        avg_object_grasp_ratio = 0

        for exp in self.experiments['experiments'].values():
            
            if len(exp['total_grasps'][0]) == 0:
                ratio = 0
            else:
                ratio = len(exp['object_grasps'][0])/len(exp['total_grasps'][0])
            avg_object_grasp_ratio += ratio/num_experiments

        # avg_object_grasp_ratio = sum((len(exp['object_grasps'][0])/len(exp['total_grasps'][0]))/num_experiments for exp in self.experiments['experiments'].values())
        
        self.experiments['grasp_success'] = grasp_success
        self.experiments['avg_object_grasp_ratio'] = avg_object_grasp_ratio
        return grasp_success, avg_object_grasp_ratio
    
    @classmethod
    def from_pickle(cls, filepath):
        """
        Load a Summary object from a pickle file.

        Parameters
        ----------
        filepath : str
            Path to the pickle file.

        Returns
        -------
        Summary
            An instance of Summary with loaded data.
        """
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        
        model = data.get('model')
        checkpoint = data.get('checkpoint')
        experiments = data.get('experiments', {})

        summary = cls(log_dir=None, model=model, checkpoint=checkpoint)
        summary.experiments = experiments
        return summary