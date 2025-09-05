
import os
import glob
import re
import matplotlib.pyplot as plt
import matplotlib as mpl
import sys
import seaborn as sns
import numpy as np
from matplotlib.ticker import ScalarFormatter
# Import custom utils
TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)
sys.path.append(EXPERIMENT_DIR)
sys.path.append(os.path.dirname(EXPERIMENT_DIR))
from utils.summary import Summary

# Setup fonts without LaTeX to avoid errors
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{times}"
})

# Directories containing the data
RESULTS_DIR_LOSS= "/home/raphael/thesis/contact_former/checkpoints/ptv2-final/train_eval_results"

LABEL_CF = "CF"
LABEL_LOSS = "CF+SSLoss"

RESULTS_DIR_CF  = "/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval/train_eval_results"
RESULTS_DIR_CGN = "/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-backup/train_eval_results"

LABEL_CGN = "CGN"
LABEL_CGN_LOSS = "CGN+SSLoss"
RESULTS_DIR_CGN_LOSS = "/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-loss-final/train_eval_results"
RESULTS_DIR_GSNET = "/home/raphael/thesis/graspness_implementation/checkpoints/retrain-robo-eval/train_eval_results"

directories = [RESULTS_DIR_CF, RESULTS_DIR_LOSS, RESULTS_DIR_CGN, RESULTS_DIR_CGN_LOSS]

plot_labels = [LABEL_CF, LABEL_LOSS, LABEL_CGN, LABEL_CGN_LOSS]

OUT_FILE="/home/raphael/mount/plots/train_eval_plot.pdf"
LINEWIDTH = 1.5
FONTSIZE_LABEL = 14
FONTSIZE_TITLE = 16

# 2 shades of blue for ContactFormer
blues = sns.color_palette("Blues", 4)[1:3]  # skip the very lightest blue

# 2 shades of red for ContactGraspNet
reds = sns.color_palette("Reds", 4)[1:3]  # skip the very lightest red

# Combine them: [CF original, CF + loss, CGN original, CGN + loss]
colors = blues + reds
colors = [
    "#1f77b4",  # CF
    "#ff7f0e",  # CF + SSLoss
    "#2ca02c",  # CGN
    "#d62728",  # CGN + SSLoss
]

def load_experiment_metrics(directory):
    grasp_success_all = []
    obj_ratio_all = []
    _labels = []
    for pkl_file in sorted(glob.glob(os.path.join(directory, "*.pkl"))):
        try:
            summary = Summary.from_pickle(pkl_file)
            grasp_success, obj_ratio, _ = summary.get_train_eval_metrics()
            if grasp_success is not None and obj_ratio is not None:
                grasp_success_all.append(grasp_success)
                obj_ratio_all.append(obj_ratio)
                match = re.search(r"experiment_(\d+)\.pkl", os.path.basename(pkl_file))
                _labels.append(int(match.group(1)))
        except Exception as e:
            print(f"Error loading {pkl_file}: {e}")
    return _labels, grasp_success_all, obj_ratio_all

# def plot_all_metrics(directories, output_pdf):
#     plt.figure(figsize=(14, 10))
#     # colors = ['b', 'g', 'r', 'c', 'm']
#     markers = ['', '', '', '', '']

#     # Subplot 1: Grasp Success
#     plt.subplot(2, 1, 1)
#     for i, directory in enumerate(directories):
#         labels, grasp_success, _ = load_experiment_metrics(directory)
#         if labels:
#             sorted_data = sorted(zip(labels, grasp_success), key=lambda x: x[0])
#             labels_sorted, grasp_success_sorted = map(list, zip(*sorted_data))
#             plt.plot(labels_sorted, grasp_success_sorted, marker=markers[i], color=colors[i], linestyle='-', label=plot_labels[i])
#     plt.xlabel(r'Epochs')
#     plt.ylabel(r'Average Grasp Success')
#     plt.title(r'Simulator Grasp Success during Training')
#     plt.legend()
#     plt.grid(True)

#     # Subplot 2: Object Grasp Ratio
#     plt.subplot(2, 1, 2)
#     for i, directory in enumerate(directories):
#         labels, _, obj_ratio = load_experiment_metrics(directory)
#         if labels:
#             sorted_data = sorted(zip(labels, obj_ratio), key=lambda x: x[0])
#             labels_sorted, obj_ratio_sorted = map(list, zip(*sorted_data))
#             plt.plot(labels_sorted, obj_ratio_sorted, marker=markers[i], color=colors[i], linestyle='--',  label=plot_labels[i])
#     plt.xlabel(r'Epochs')
#     plt.ylabel(r'Average Object Grasp Ratio')
#     plt.title(r'Simulator Object Grasp Ratio during Training')
#     plt.legend()
#     plt.grid(True)

#     plt.tight_layout()
#     plt.savefig(output_pdf)
#     print(f"Saved combined plot to: {output_pdf}")
#     plt.show()

def plot_all_metrics(directories, output_pdf_base):
    # === Plot 1: Grasp Success ===
    plt.figure(figsize=(10, 6))
    plt.figure(figsize=(8, 5))
    markers = ['', '', '', '', '']  # optional: different markers
    for i, directory in enumerate(directories):
        labels, grasp_success, _ = load_experiment_metrics(directory)
        if labels:
            sorted_data = sorted(zip(labels, grasp_success), key=lambda x: x[0])
            labels_sorted, grasp_success_sorted = map(list, zip(*sorted_data))
            plt.plot(labels_sorted, grasp_success_sorted, marker=markers[i], color=colors[i], linestyle='-', label=plot_labels[i], linewidth=LINEWIDTH)
    plt.xlabel(r'Epochs', fontsize=FONTSIZE_LABEL)
    plt.ylabel(r'\(S_r\)', fontsize=FONTSIZE_LABEL+1)
    plt.title(r'Simulator Grasp Success during Training', fontsize=FONTSIZE_TITLE, pad=40)
    plt.legend(title="Model", bbox_to_anchor=(0.5, -0.18), loc='upper center', ncol=4, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)
    plt.xticks(fontsize=FONTSIZE_LABEL)
    plt.yticks(fontsize=FONTSIZE_LABEL)
    plt.ylim(0, 1)  # Ensure y-axis goes from 0 to 1
    plt.yticks(np.linspace(0, 1, 6)) 
    plt.grid(False)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plot1_path = output_pdf_base.replace(".pdf", "_grasp_success.pdf")
    plt.savefig(plot1_path)
    print(f"Saved Grasp Success plot to: {plot1_path}")
    plt.close()

    # === Plot 2: Object Grasp Ratio ===
    plt.figure(figsize=(10, 6))
    plt.figure(figsize=(8, 5))
    for i, directory in enumerate(directories):
        labels, _, obj_ratio = load_experiment_metrics(directory)
        if labels:
            sorted_data = sorted(zip(labels, obj_ratio), key=lambda x: x[0])
            labels_sorted, obj_ratio_sorted = map(list, zip(*sorted_data))
            plt.plot(labels_sorted, obj_ratio_sorted, marker=markers[i], color=colors[i], linestyle='-', label=plot_labels[i],linewidth=LINEWIDTH)
    plt.xlabel(r'Epochs', fontsize=FONTSIZE_LABEL)
    plt.ylabel(r'\(O_r\)', fontsize=FONTSIZE_LABEL+1)
    plt.title(r'Simulator Object Grasp Ratio during Training', fontsize=FONTSIZE_TITLE, pad=40)
    plt.legend(title="Model", bbox_to_anchor=(0.5, -0.18), loc='upper center', ncol=4, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)
    plt.xticks(fontsize=FONTSIZE_LABEL)
    plt.yticks(fontsize=FONTSIZE_LABEL)
    plt.ylim(0, 1)  # Ensure y-axis goes from 0 to 1
    plt.yticks(np.linspace(0, 1, 6)) 
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.grid(False)
    plt.tight_layout()
    plot2_path = output_pdf_base.replace(".pdf", "_obj_ratio.pdf")
    plt.savefig(plot2_path)
    print(f"Saved Object Grasp Ratio plot to: {plot2_path}")
    plt.close()
plot_all_metrics(directories, OUT_FILE)