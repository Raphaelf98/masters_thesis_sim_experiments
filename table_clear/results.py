import os, sys

TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")


sys.path.append(EXPERIMENT_DIR)
sys.path.append(os.path.dirname(EXPERIMENT_DIR))

from utils.summary import Summary
from utils.summary import ExperimentLog

file = "/home/raphael/thesis/thesis_experiments/table_clear/GSNet/results/experiment_GSNet_GSNet_20250422_1704.pkl"

summary = Summary().from_pickle(file)
print(summary.experiments['experiments']['experiment_1']['scene_data'])
summary.summary()
# print(summary.experiments)
# for experiment in summary.experiments.values():
#     print(experiment)
    