import os
import argparse
import sys


TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)


sys.path.append(EXPERIMENT_DIR)
sys.path.append(os.path.dirname(EXPERIMENT_DIR))

from utils.summary import Summary

def summarize_experiment(experiment_name: str, verbose: bool = False):
    """
    Summarize grasping metrics for all three tasks in an experiment directory.

    Args:
        experiment_name (str): Name of the experiment directory under /thesis_experiments/experiments/
        verbose (bool): If True, prints full summaries for each task
    """
    base_dir = os.path.join("/home/raphael/thesis/thesis_experiments/experiments", experiment_name, "results")
    task_names = ["table_clear", "grasp_shake", "pick_drop"]


    for task in task_names:
        matches = [f for f in os.listdir(base_dir) if f"{task}" in f and f.endswith(".pkl")]
        if not matches:
            print(f"Warning: No summary file found for task '{task}' in {base_dir}")
            continue

        file_path = os.path.join(base_dir, matches[0])
        print(f"\n\n Loading summary file: {task} ")
        summary = Summary.from_pickle(file_path)

        

        summary.summary(verbose=verbose)

  


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize 6DoF grasp experiments")
    parser.add_argument("experiment_name", type=str, help="Experiment directory name under 'experiments/'")
    parser.add_argument("--verbose", action="store_true", help="Print full per-task summaries")
    args = parser.parse_args()

    summarize_experiment(args.experiment_name, verbose=args.verbose)