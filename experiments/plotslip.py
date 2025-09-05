# # # import pandas as pd
# # # import matplotlib.pyplot as plt

# # # # Load your CSV file
# # # file_path = "grasp_experiment_results.csv"
# # # df_results = pd.read_csv(file_path)

# # # # Extract unique tasks
# # # tasks = df_results["Task"].unique()
# # # colors = plt.cm.tab10.colors

# # # # --- Grasp Success Rate Plot ---
# # # fig1, axes1 = plt.subplots(1, len(tasks), figsize=(18, 6), sharey=True)

# # # for i, task in enumerate(tasks):
# # #     task_df = df_results[df_results["Task"] == task]
# # #     axes1[i].bar(task_df["Method"], task_df["SR"], yerr=task_df["SR_std"], capsize=5, color=colors)
# # #     axes1[i].set_title(task)
# # #     axes1[i].set_ylabel("Grasp Success Rate")
# # #     axes1[i].tick_params(axis='x', rotation=45)

# # # fig1.suptitle("Grasp Success Rate by Task and Model (with Standard Deviation)")
# # # plt.tight_layout()
# # # plt.show()

# # # # --- Object Grasp Ratio Plot ---
# # # if 'OR' in df_results.columns and 'OR_std' in df_results.columns:
# # #     fig2, axes2 = plt.subplots(1, len(tasks), figsize=(18, 6), sharey=True)

# # #     for i, task in enumerate(tasks):
# # #         task_df = df_results[df_results["Task"] == task]
# # #         axes2[i].bar(task_df["Method"], task_df["OR"], yerr=task_df["OR_std"], capsize=5, color=colors)
# # #         axes2[i].set_title(task)
# # #         axes2[i].set_ylabel("Object Grasp Ratio")
# # #         axes2[i].tick_params(axis='x', rotation=45)

# # #     fig2.suptitle("Object Grasp Ratio by Task and Model (with Standard Deviation)")
# # #     plt.tight_layout()
# # #     plt.show()
# # # else:
# # #     print("The required columns 'OR' and 'OR_std' were not found in the dataset.")
# # # import pandas as pd
# # # import matplotlib.pyplot as plt
# # # import matplotlib as mpl

# # # # Load your CSV file
# # # file_path = "grasp_experiment_results.csv"
# # # df_results = pd.read_csv(file_path)

# # # # Use LaTeX-style fonts without requiring LaTeX installation

# # # mpl.rcParams.update({
# # #     "font.family": "serif",
# # #     "font.serif": ["DejaVu Serif"],  # More widely available alternative
# # #     "axes.unicode_minus": False
# # # })
# # # # Output file paths
# # # output_path_grasp = "/home/raphael/mount/plots/grasp_success_rate.pdf"
# # # output_path_obj = "/home/raphael/mount/plots/object_grasp_ratio.pdf"

# # # # Extract unique tasks and set color scheme
# # # tasks = df_results["Task"].unique()
# # # colors = plt.cm.tab10.colors

# # # # --- Grasp Success Rate Plot ---
# # # fig1, axes1 = plt.subplots(1, len(tasks), figsize=(18, 6), sharey=True)

# # # for i, task in enumerate(tasks):
# # #     task_df = df_results[df_results["Task"] == task]
# # #     axes1[i].bar(task_df["Method"], task_df["SR"], yerr=task_df["SR_std"], capsize=5, color=colors)
# # #     axes1[i].set_title(task, fontsize=14)
# # #     axes1[i].set_ylabel("Grasp Success Rate", fontsize=12)
# # #     axes1[i].tick_params(axis='x', rotation=45)

# # # fig1.suptitle("Grasp Success Rate for Simulation Experiments", fontsize=16)
# # # plt.tight_layout()
# # # plt.savefig(output_path_grasp)
# # # plt.close(fig1)

# # # # --- Object Grasp Ratio Plot ---
# # # if 'OR' in df_results.columns and 'OR_std' in df_results.columns:
# # #     fig2, axes2 = plt.subplots(1, len(tasks), figsize=(18, 6), sharey=True)

# # #     for i, task in enumerate(tasks):
# # #         task_df = df_results[df_results["Task"] == task]
# # #         axes2[i].bar(task_df["Method"], task_df["OR"], yerr=task_df["OR_std"], capsize=5, color=colors)
# # #         axes2[i].set_title(task, fontsize=14)
# # #         axes2[i].set_ylabel("Object Grasp Ratio", fontsize=12)
# # #         axes2[i].tick_params(axis='x', rotation=45)

# # #     fig2.suptitle("Object Grasp Ratio for Simulation Experiments", fontsize=16)
# # #     plt.tight_layout()
# # #     plt.savefig(output_path_obj)
# # #     plt.close(fig2)
# # # else:
# # #     print("The required columns 'OR' and 'OR_std' were not found in the dataset.")
# # # mpl.rcParams.update({
# # #     "font.family": "serif",
# # #     "font.serif": ["Computer Modern"],
# # #     "axes.unicode_minus": False
# # # })
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # import matplotlib as mpl
# # import seaborn as sns

# # # Load your CSV file
# # file_path = "grasp_experiment_results.csv"
# # df_results = pd.read_csv(file_path)

# # # Set serif font styling without requiring LaTeX installation
# # mpl.rcParams.update({
# #     "font.family": "serif",
# #     "font.serif": ["DejaVu Serif"],
# #     "axes.unicode_minus": False
# # })

# # # Output file paths
# # output_path_grasp = "/home/raphael/mount/plots/grasp_success_rate.pdf"
# # output_path_obj = "/home/raphael/mount/plots/object_grasp_ratio.pdf"

# # # Color mapping as used in wandb plots
# # blues = sns.color_palette("Blues", 4)[1:3]     # ContactFormer and +Loss
# # reds = sns.color_palette("Reds", 4)[1:3]       # ContactGraspNet and +Loss
# # yellow = sns.color_palette("cividis")[5]  # Original CGN (O-CGN)
# # green = sns.color_palette("Greens", 4)[1]       # GSNet
# # custom_color_map = {
# #     "CF": blues[0],
# #     "CF+SSLoss": blues[1],
# #     "CGN": reds[0],
# #     "CGN+SSLoss": reds[1],
# #     "O-CGN*": yellow,
# #     "GSNet": green
# # }
# # default_color = (0.6, 0.6, 0.6)  # grey fallback

# # # Tasks to iterate over
# # tasks = df_results["Task"].unique()

# # # === Grasp Success Rate Plot ===
# # fig1, axes1 = plt.subplots(1, len(tasks), figsize=(18, 6), sharey=True)
# # for i, task in enumerate(tasks):
# #     task_df = df_results[df_results["Task"] == task]
# #     colors = [custom_color_map.get(m, default_color) for m in task_df["Method"]]
# #     axes1[i].bar(task_df["Method"], task_df["SR"], yerr=task_df["SR_std"], capsize=5, color=colors)
# #     axes1[i].set_title(task, fontsize=14)
# #     axes1[i].set_ylabel("Grasp Success Rate", fontsize=12)
# #     axes1[i].tick_params(axis='x', rotation=45)
# # fig1.suptitle("Grasp Success Rate for Simulation Experiments", fontsize=16)
# # plt.tight_layout()
# # plt.savefig(output_path_grasp)
# # plt.close(fig1)

# # # === Object Grasp Ratio Plot ===
# # if 'OR' in df_results.columns and 'OR_std' in df_results.columns:
# #     fig2, axes2 = plt.subplots(1, len(tasks), figsize=(18, 6), sharey=True)
# #     for i, task in enumerate(tasks):
# #         task_df = df_results[df_results["Task"] == task]
# #         colors = [custom_color_map.get(m, default_color) for m in task_df["Method"]]
# #         axes2[i].bar(task_df["Method"], task_df["OR"], yerr=task_df["OR_std"], capsize=5, color=colors)
# #         axes2[i].set_title(task, fontsize=14)
# #         axes2[i].set_ylabel("Object Grasp Ratio", fontsize=12)
# #         axes2[i].tick_params(axis='x', rotation=45)
# #     fig2.suptitle("Object Grasp Ratio for Simulation Experiments", fontsize=16)
# #     plt.tight_layout()
# #     plt.savefig(output_path_obj)
# #     plt.close(fig2)
# # else:
# #     print("The required columns 'OR' and 'OR_std' were not found in the dataset.")
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # import matplotlib as mpl
# # import seaborn as sns

# # # Load CSV
# # df_results = pd.read_csv("grasp_experiment_results.csv")

# # # Font config
# # mpl.rcParams.update({
# #     "font.family": "serif",
# #     "font.serif": ["DejaVu Serif"],
# #     "axes.unicode_minus": False
# # })

# # # Output paths
# # output_path_grasp = "/home/raphael/mount/plots/grasp_success_rate_all.pdf"
# # output_path_obj = "/home/raphael/mount/plots/object_grasp_ratio_all.pdf"

# # # Color mapping
# # blues = sns.color_palette("Blues", 4)[1:3]
# # reds = sns.color_palette("Reds", 4)[1:3]
# # yellow = (1.0, 0.85, 0.1)
# # green = sns.color_palette("Greens", 4)[1]
# # FONTSIZE_LABEL = 12
# # FONTSIZE_TITLE = 14
# # custom_color_map = {
# #     "CF": blues[0],
# #     "CF+SSLoss": blues[1],
# #     "CGN": reds[0],
# #     "CGN+SSLoss": reds[1],
# #     "O-CGN*": yellow,
# #     "GSNet": green
# # }
# # default_color = (0.6, 0.6, 0.6)
# # method_palette = {m: custom_color_map.get(m, default_color) for m in df_results["Method"].unique()}

# # # --- Grasp Success Rate Plot ---
# # plt.figure(figsize=(10, 6))
# # ax1 = sns.barplot(data=df_results, x="Task", y="SR", hue="Method", palette=method_palette, errorbar=None)

# # # Overlay error bars at correct positions
# # for bar, (_, row) in zip(ax1.patches, df_results.iterrows()):
# #     height = bar.get_height()
# #     x = bar.get_x() + bar.get_width() / 2
# #     err = row["SR_std"]
# #     ax1.errorbar(x, height, yerr=err, fmt='none', ecolor='black', capsize=4, linewidth=1)

# # ax1.set_ylabel("Grasp Success Rate", fontsize=FONTSIZE_LABEL)
# # ax1.set_title("Grasp Success Rate for Simulation Experiments", fontsize=FONTSIZE_TITLE)
# # ax1.set_xlabel("")
# # ax1.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONTSIZE_LABEL)
# # for label in ax1.get_xticklabels():
# #     label.set_fontsize(14)

# # for label in ax1.get_yticklabels():
# #     label.set_fontsize(14)
# # plt.tight_layout()
# # plt.savefig(output_path_grasp)
# # plt.close()

# # # --- Object Grasp Ratio Plot ---
# # if 'OR' in df_results.columns and 'OR_std' in df_results.columns:
# #     plt.figure(figsize=(10, 6))
# #     ax2 = sns.barplot(data=df_results, x="Task", y="OR", hue="Method", palette=method_palette, errorbar=None)

# #     for bar, (_, row) in zip(ax2.patches, df_results.iterrows()):
# #         height = bar.get_height()
# #         x = bar.get_x() + bar.get_width() / 2
# #         err = row["OR_std"]
# #         ax2.errorbar(x, height, yerr=err, fmt='none', ecolor='black', capsize=4, linewidth=1)

# #     ax2.set_ylabel("Object Grasp Ratio", fontsize=FONTSIZE_LABEL)
# #     ax2.set_title("Object Grasp Ratio for Simulation Experiments", fontsize=FONTSIZE_TITLE)
# #     ax2.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=FONTSIZE_LABEL)
# #     ax2.set_xlabel("")
# #     plt.tight_layout()
# #     plt.savefig(output_path_obj)
# #     plt.close()
# # else:
# #     print("Missing 'OR' and 'OR_std' in dataset.")
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # import matplotlib as mpl
# # import seaborn as sns

# # # Load CSV
# # df_results = pd.read_csv("grasp_experiment_results.csv")

# # # Font config
# # mpl.rcParams.update({
# #     "font.family": "serif",
# #     "font.serif": ["DejaVu Serif"],
# #     "axes.unicode_minus": False
# # })

# # # Output paths
# # output_path_grasp = "/home/raphael/mount/plots/grasp_success_rate_all.pdf"
# # output_path_obj = "/home/raphael/mount/plots/object_grasp_ratio_all.pdf"

# # # Color mapping
# # blues = sns.color_palette("Blues", 4)[1:3]
# # reds = sns.color_palette("Reds", 4)[1:3]
# # yellow = (1.0, 0.85, 0.1)
# # green = sns.color_palette("Greens", 4)[1]
# # FONTSIZE_LABEL = 12
# # FONTSIZE_TITLE = 14

# # custom_color_map = {
# #     "CF": blues[0],
# #     "CF+SSLoss": blues[1],
# #     "CGN": reds[0],
# #     "CGN+SSLoss": reds[1],
# #     "O-CGN*": yellow,
# #     "GSNet": green
# # }
# # default_color = (0.6, 0.6, 0.6)
# # # Get methods in the correct plotting order
# # method_order = sorted(df_results["Method"].unique())
# # palette_list = [custom_color_map.get(m, default_color) for m in method_order]

# # # === Grasp Success Rate Plot ===
# # plt.figure(figsize=(12, 6))
# # ax1 = sns.barplot(data=df_results, x="Task", y="SR", hue="Method", palette=palette_list, errorbar=None)

# # # Error bars
# # for bar, (_, row) in zip(ax1.patches, df_results.iterrows()):
# #     height = bar.get_height()
# #     x = bar.get_x() + bar.get_width() / 2
# #     err = row["SR_std"]
# #     ax1.errorbar(x, height, yerr=err, fmt='none', ecolor='black', capsize=4, linewidth=1)

# # # Labels and legend
# # ax1.set_ylabel("Grasp Success Rate", fontsize=FONTSIZE_LABEL)
# # ax1.set_title("Grasp Success Rate for Simulation Experiments", fontsize=FONTSIZE_TITLE)
# # ax1.set_xlabel("")
# # ax1.set_xticklabels(ax1.get_xticklabels(), fontsize=12)
# # ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=12)
# # ax1.legend(title="Model", bbox_to_anchor=(0.5, -0.25), loc='upper center', ncol=3, fontsize=11, title_fontsize=12)
# # # Remove box around the plot (top and right spines)
# # ax1.spines['top'].set_visible(False)
# # ax1.spines['right'].set_visible(False)

# # plt.tight_layout()
# # plt.savefig(output_path_grasp, bbox_inches='tight')
# # plt.close()

# # # === Object Grasp Ratio Plot ===
# # if 'OR' in df_results.columns and 'OR_std' in df_results.columns:
# #     plt.figure(figsize=(12, 6))
# #     ax2 = sns.barplot(data=df_results, x="Task", y="OR", hue="Method", palette=palette_list, errorbar=None)

# #     for bar, (_, row) in zip(ax2.patches, df_results.iterrows()):
# #         height = bar.get_height()
# #         x = bar.get_x() + bar.get_width() / 2
# #         err = row["OR_std"]
# #         ax2.errorbar(x, height, yerr=err, fmt='none', ecolor='black', capsize=4, linewidth=1)

# #     ax2.set_ylabel("Object Grasp Ratio", fontsize=FONTSIZE_LABEL)
# #     ax2.set_title("Object Grasp Ratio for Simulation Experiments", fontsize=FONTSIZE_TITLE)
# #     ax2.set_xlabel("")
# #     ax2.set_xticklabels(ax2.get_xticklabels(), fontsize=12)
# #     ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=12)
# #     ax2.legend(title="Model", bbox_to_anchor=(0.5, -0.25), loc='upper center', ncol=3, fontsize=11, title_fontsize=12)

# #     # Similarly for the second plot
# #     ax2.spines['top'].set_visible(False)
# #     ax2.spines['right'].set_visible(False)
# #     plt.tight_layout()
# #     plt.savefig(output_path_obj, bbox_inches='tight')
# #     plt.close()
# # else:
# #     print("Missing 'OR' and 'OR_std' in dataset.")
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns
# import numpy as np

# # Load CSV
# df_results = pd.read_csv("grasp_experiment_results.csv")

# # Font config
# mpl.rcParams.update({
#     "text.usetex": True,
#     "font.family": "serif",
#     "text.latex.preamble": r"\usepackage{times}"
# })

# output_path_slip = "/home/raphael/mount/plots/slip_rate_all.pdf"

# # Color mapping
# blues = sns.color_palette("Blues", 4)[1:3]
# reds = sns.color_palette("Reds", 4)[1:3]
# yellow = (1.0, 0.85, 0.1)
# green = sns.color_palette("Greens", 4)[1]
# default_color = (0.6, 0.6, 0.6)

# custom_color_map = {
#     "CF": blues[0],
#     "CF+SSLoss": blues[1],
#     "CGN": reds[0],
#     "CGN+SSLoss": reds[1],
#     "O-CGN": yellow,
#     "GSNet": green
# }

# FONTSIZE_LABEL = 16
# FONTSIZE_TITLE = 18

# # Tasks and methods
# tasks = df_results["Task"].unique()
# methods = df_results["Method"].unique()
# n_methods = len(methods)
# bar_width = 0.12
# x = np.arange(len(tasks))

# # === Grasp Success Rate Plot ===
# plt.figure(figsize=(14, 6))

# for i, method in enumerate(methods):
#     offsets = x + (i - n_methods / 2) * bar_width + bar_width / 2
#     data = []

#     for task in tasks:
#         row = df_results[(df_results["Task"] == task) & (df_results["Method"] == method)]
#         if not row.empty:
#             data.append((float(row["s"]), float(row["s_std"])))
#         else:
#             data.append((np.nan, np.nan))

#     heights, errors = zip(*data)
#     color = custom_color_map.get(method, default_color)
#     plt.bar(offsets, heights, yerr=errors, capsize=4, width=bar_width, label=method, color=color)
    
# plt.ylim(0, 1)  # Ensure y-axis goes from 0 to 1
# plt.yticks(np.linspace(0, 1, 6),fontsize=FONTSIZE_LABEL) 
# plt.xticks(x, tasks, fontsize=FONTSIZE_LABEL)
# plt.ylabel(r'\(S_r\)', fontsize=FONTSIZE_LABEL)
# plt.title(r'Grasp Success Rate for Simulation Experiments', fontsize=FONTSIZE_TITLE, pad=40)
# plt.legend(title=r'Model', bbox_to_anchor=(0.5, -0.2), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)

# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# # plt.tight_layout()
# plt.savefig(output_path_slip, bbox_inches='tight')
# plt.close()


# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns
# import numpy as np

# # Load CSV
# df_results = pd.read_csv("grasp_experiment_results.csv")

# # Font config
# mpl.rcParams.update({
#     "text.usetex": True,
#     "font.family": "serif",
#     "text.latex.preamble": r"\usepackage{times}"
# })

# output_path_slip = "/home/raphael/mount/plots/slip_rate_grasp_shake.pdf"

# # Color mapping
# blues = sns.color_palette("Blues", 4)[1:3]
# reds = sns.color_palette("Reds", 4)[1:3]
# yellow = (1.0, 0.85, 0.1)
# green = sns.color_palette("Greens", 4)[1]
# default_color = (0.6, 0.6, 0.6)
# x = [0]
# custom_color_map = {
#     "CF": blues[0],
#     "CF+SSLoss": blues[1],
#     "CGN": reds[0],
#     "CGN+SSLoss": reds[1],
#     "O-CGN": yellow,
#     "GSNet": green
# }

# FONTSIZE_LABEL = 16
# FONTSIZE_TITLE = 18

# # Filter to just 'grasp_shake'
# task = "Grasp and Shake"
# task_df = df_results[df_results["Task"] == task]
# methods = task_df["Method"].unique()
# bar_width = 0.6

# # === Grasp Success Rate Plot for grasp_shake ===
# plt.figure(figsize=(8, 6))

# heights = task_df["s"].values
# errors = task_df["s_std"].values
# colors = [custom_color_map.get(m, default_color) for m in methods]

# plt.bar(x, heights, yerr=errors, capsize=4, width=bar_width, color=colors, tick_label=methods)


# plt.yticks(fontsize=FONTSIZE_LABEL)
# plt.xticks( fontsize=FONTSIZE_LABEL)
# plt.ylabel(r'\(\varepsilon\)', fontsize=FONTSIZE_LABEL)
# plt.title(r'Slip Rate for Grasp and Shake', fontsize=FONTSIZE_TITLE, pad=20)
# plt.legend(title=r'Model', bbox_to_anchor=(0.5, -0.2), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)

# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# plt.tight_layout()
# plt.savefig(output_path_slip, bbox_inches='tight')
# plt.close()

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np

# Load CSV
df_results = pd.read_csv("slip.csv")

# Font config
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{times}"
})


# Output paths
output_path_slip = "/home/raphael/mount/plots/slip_rate_grasp_shake.pdf"

# Color mapping
blues = sns.color_palette("Blues", 4)[1:3]
reds = sns.color_palette("Reds", 4)[1:3]
yellow = (1.0, 0.85, 0.1)
green = sns.color_palette("Greens", 4)[1]
default_color = (0.6, 0.6, 0.6)

custom_color_map = {
    "CF": blues[0],
    "CF+SSLoss": blues[1],
    "CGN": reds[0],
    "CGN+SSLoss": reds[1],
    "O-CGN": yellow,
    "GSNet": green
}
custom_color_map = {
    "CF": "#1f77b4",          # Blue
    "CF+SSLoss": "#ff7f0e",   # Orange
    "CGN": "#2ca02c",         # Green
    "CGN+SSLoss": "#d62728",  # Red
    "O-CGN": "#bcbd22",       # Yellow-green (distinct from CGN)
    "GSNet": "#9467bd",       # Purple
}
FONTSIZE_LABEL = 16
FONTSIZE_TITLE = 18

# Tasks and methods
tasks = df_results["Task"].unique()
methods = df_results["Method"].unique()
n_methods = len(methods)
bar_width = 0.12
x = np.arange(len(tasks))

# === Grasp Success Rate Plot ===
plt.figure(figsize=(6, 4))

for i, method in enumerate(methods):
    offsets = x + (i - n_methods / 2) * bar_width + bar_width / 2
    data = []

    for task in tasks:
        row = df_results[(df_results["Task"] == task) & (df_results["Method"] == method)]
        if not row.empty:
            data.append((float(row["s"]), float(row["s_std"])))
        else:
            data.append((np.nan, np.nan))

    heights, errors = zip(*data)
    color = custom_color_map.get(method, default_color)
    plt.bar(offsets, heights, yerr=errors, capsize=4, width=bar_width, label=method, color=color)
plt.yticks(fontsize=FONTSIZE_LABEL) 
plt.xticks(x, tasks, fontsize=FONTSIZE_LABEL)
plt.ylabel(r'\(\varepsilon\)', fontsize=FONTSIZE_LABEL)
plt.title(r'Slip Rate for Simulation Experiments', fontsize=FONTSIZE_TITLE, pad=40)
plt.legend(title=r'Model', bbox_to_anchor=(0.5, -0.2), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# plt.tight_layout()
plt.savefig(output_path_slip, bbox_inches='tight')
plt.close()
