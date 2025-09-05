
# RESULTS_DIR_CF="/home/raphael/thesis/contact_former/checkpoints/ptv2-final/train_eval_results"
# RESULTS_DIR_LOSS="/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval/train_eval_results"

# RESULTS_DIR_CGN="/home/raphael/thesis/contact_former/checkpoints/ptv2-final/train_eval_results"
# RESULTS_DIR_CGN_LOSS="/home/raphael/thesis/contact_former/checkpoints/robo-eval-backup/train_eval_results"

# RESULTS_DIR_GSNET= "/home/raphael/thesis/graspness_implementationt/checkpoints/rain_eval_results"



# import os
# import sys
# import glob
# import argparse
# import pandas as pd
# import re
# import matplotlib.pyplot as plt
# import matplotlib as mpl

# # Setup LaTeX-style fonts
# mpl.rcParams.update({
#     "text.usetex": True,
#     "font.family": "serif",
#     "text.latex.preamble": r"\usepackage{times}"
# })

# # Import custom utils
# TABLE_CLEAR_DIR = os.path.dirname(os.path.abspath(__file__))
# EXPERIMENT_DIR = os.path.dirname(TABLE_CLEAR_DIR)
# sys.path.append(EXPERIMENT_DIR)
# sys.path.append(os.path.dirname(EXPERIMENT_DIR))
# from utils.summary import Summary

# # Load metrics from .pkl summaries
# def load_experiment_metrics(directory):
#     grasp_success_all = []
#     obj_ratio_all = []
#     labels = []

#     for pkl_file in sorted(glob.glob(os.path.join(directory, "*.pkl"))):
#         try:
#             summary = Summary().from_pickle(pkl_file)
#             grasp_success, obj_ratio, _ = summary.get_train_eval_metrics()

#             if grasp_success is not None and obj_ratio is not None:
#                 grasp_success_all.append(grasp_success)
#                 obj_ratio_all.append(obj_ratio)
#                 match = re.search(r"experiment_(\d+)\.pkl", os.path.basename(pkl_file))
#                 labels.append(int(match.group(1)))
#                 print(f"Loaded: {pkl_file} | Success: {grasp_success:.2f}, Ratio: {obj_ratio:.2f}")
#             else:
#                 print(f"Skipping: {pkl_file} (missing metrics)")
#         except Exception as e:
#             print(f"Error loading {pkl_file}: {e}")

#     return labels, grasp_success_all, obj_ratio_all

# # Plot using matplotlib only
# def plot_metrics(labels, grasp_success, obj_ratio, output_pdf):
#     plt.figure(figsize=(12, 6))

#     plt.plot(labels, grasp_success, marker='o', linestyle='-', label='Grasp Success')
#     plt.plot(labels, obj_ratio, marker='s', linestyle='--', label='Object Grasp Ratio')

#     plt.xlabel(r'Epochs')
#     plt.ylabel(r'Metric Value')
#     plt.title(r'Grasp Success \& Object Grasp Ratio per Experiment')
#     plt.xticks(ticks=labels, rotation=45, ha='right')
#     plt.grid(True)
#     plt.legend()
#     plt.tight_layout()

#     plt.savefig(output_pdf)
#     print(f"Saved plot to: {output_pdf}")
#     plt.show()

# # Main script entry
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Plot success and object ratio from all .pkl summaries in a directory.")
#     parser.add_argument('--dir', type=str, required=True, help='Directory containing .pkl summary files')
#     parser.add_argument('--out', type=str, default='experiment_metrics.pdf', help='Path to save PDF plot')
#     args = parser.parse_args()

#     labels, success, ratio = load_experiment_metrics(args.dir)

#     if labels:
#         sorted_data = sorted(zip(labels, success, ratio), key=lambda x: x[0])
#         labels, success, ratio = map(list, zip(*sorted_data))
#         plot_metrics(labels, success, ratio, args.out)
#     else:
#         print("No valid experiment files found.")
import os
import glob
import re
import matplotlib.pyplot as plt
import matplotlib as mpl
import sys
import seaborn as sns
import numpy as np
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

LABEL_CF = "ContactFormer"
LABEL_LOSS = "ContactFormer + S.S. Loss"

RESULTS_DIR_CF  = "/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval/train_eval_results"
RESULTS_DIR_CGN = "/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-backup/train_eval_results"

LABEL_CGN = "ContactGraspNet"
LABEL_CGN_LOSS = "ContactGraspNet + S.S. Loss"
RESULTS_DIR_CGN_LOSS = "/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-loss-final/train_eval_results"
RESULTS_DIR_GSNET = "/home/raphael/thesis/graspness_implementation/checkpoints/retrain-robo-eval/train_eval_results"
LABEL_GSNET = "GSNet"
directories = [RESULTS_DIR_GSNET]

plot_labels = [LABEL_GSNET]

OUT_FILE="/home/raphael/mount/plots/train_eval_plot_gsnet.pdf"

LINEWIDTH = 1.5
FONTSIZE_LABEL = 14
FONTSIZE_TITLE = 16
# 2 shades of blue for ContactFormer
blues = sns.color_palette("Blues", 4)[1:3]  # skip the very lightest blue

# 2 shades of red for ContactGraspNet
reds = sns.color_palette("Reds", 4)[1:3]  # skip the very lightest red
green = sns.color_palette("Greens", 4)[1]
# Combine them: [CF original, CF + loss, CGN original, CGN + loss]
colors = [green] +blues + reds
colors = [
         "#9467bd",  # GSNet (Purple)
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

def plot_all_metrics_(directories, output_pdf_base):
    # === Plot 1: Grasp Success ===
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
    plt.legend(title="Model", bbox_to_anchor=(0.5, -0.18), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)
    plt.xticks(fontsize=FONTSIZE_LABEL)
    plt.yticks(fontsize=FONTSIZE_LABEL)
    plt.ylim(0, 1.1)  # Ensure y-axis goes from 0 to 1
    plt.yticks(np.linspace(0, 1, 6)) 
    plt.grid(False)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plot1_path = output_pdf_base.replace(".pdf", "_grasp_success_gsnet.pdf")
    plt.savefig(plot1_path)
    print(f"Saved Grasp Success plot to: {plot1_path}")
    plt.close()

    # === Plot 2: Object Grasp Ratio ===
    plt.figure(figsize=(8,5 ))
    for i, directory in enumerate(directories):
        labels, _, obj_ratio = load_experiment_metrics(directory)
        if labels:
            sorted_data = sorted(zip(labels, obj_ratio), key=lambda x: x[0])
            labels_sorted, obj_ratio_sorted = map(list, zip(*sorted_data))
            plt.plot(labels_sorted, obj_ratio_sorted, marker=markers[i], color=colors[i], linestyle='-', label=plot_labels[i], linewidth=LINEWIDTH)
    plt.xlabel(r'Epochs', fontsize=FONTSIZE_LABEL)
    plt.ylabel(r'\(O_r\)', fontsize=FONTSIZE_LABEL+1)
    plt.title(r'Simulator Object Grasp Ratio during Training', fontsize=FONTSIZE_TITLE, pad=40)
    plt.legend(title="Model", bbox_to_anchor=(0.5, -0.18), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)
    plt.xticks(fontsize=FONTSIZE_LABEL)
    plt.yticks(fontsize=FONTSIZE_LABEL)
    plt.ylim(0, 1.1)  # Ensure y-axis goes from 0 to 1
    plt.yticks(np.linspace(0, 1, 6)) 
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.grid(False)
    plt.tight_layout()
    plot2_path = output_pdf_base.replace(".pdf", "_obj_ratio_gsnet.pdf")
    plt.savefig(plot2_path)
    print(f"Saved Object Grasp Ratio plot to: {plot2_path}")
    plt.close()

from matplotlib.ticker import ScalarFormatter

def plot_all_metrics(directories):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    markers = [''] * len(directories)  # Optional: add markers if desired

    # === Subplot 1: Grasp Success ===
    for i, directory in enumerate(directories):
        labels, grasp_success, _ = load_experiment_metrics(directory)
        if labels:
            sorted_data = sorted(zip(labels, grasp_success), key=lambda x: x[0])
            labels_sorted, grasp_success_sorted = map(list, zip(*sorted_data))
            axes[0].plot(labels_sorted, grasp_success_sorted, marker=markers[i], color=colors[i],
                         linestyle='-', label=plot_labels[i], linewidth=LINEWIDTH)
    axes[0].set_ylabel(r'\(S_r\)', fontsize=FONTSIZE_LABEL)
    axes[0].set_title(r'Simulator Grasp Evaluation', fontsize=FONTSIZE_TITLE)
    # axes[0].legend(loc='lower right', fontsize=FONTSIZE_LABEL - 1)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_yticks(np.linspace(0, 1, 6))
    axes[0].tick_params(axis='both', labelsize=FONTSIZE_LABEL)
    axes[0].grid(False)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # === Subplot 2: Object Grasp Ratio ===
    for i, directory in enumerate(directories):
        labels, _, obj_ratio = load_experiment_metrics(directory)
        if labels:
            sorted_data = sorted(zip(labels, obj_ratio), key=lambda x: x[0])
            labels_sorted, obj_ratio_sorted = map(list, zip(*sorted_data))
            axes[1].plot(labels_sorted, obj_ratio_sorted, marker=markers[i], color=colors[i],
                         linestyle='-', label=plot_labels[i], linewidth=LINEWIDTH)
    axes[1].set_xlabel(r'Epochs', fontsize=FONTSIZE_LABEL)
    axes[1].set_ylabel(r'\(O_r\)', fontsize=FONTSIZE_LABEL)
    # axes[1].set_title(r'Simulator Object Grasp Ratio', fontsize=FONTSIZE_TITLE)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_yticks(np.linspace(0, 1, 6))
    axes[1].tick_params(axis='both', labelsize=FONTSIZE_LABEL)
    axes[1].grid(False)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    # Format x-axis with scientific notation
    # for ax in axes:
    #     ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    #     ax.ticklabel_format(axis='x', style='sci', scilimits=(4, 4))
    plt.legend(title="Model", bbox_to_anchor=(0.5, -0.28), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)
    plt.tight_layout(pad=1.5)
    plt.savefig(OUT_FILE)
    print(f"Saved combined plot to: {OUT_FILE}")
    plt.close()
plot_all_metrics(directories)