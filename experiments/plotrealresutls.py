# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import matplotlib as mpl

# # Load data
# df = pd.read_csv("scene_wise_grasp_results.csv")

# # Filter for Table Clear experiment


# # Font settings
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["DejaVu Serif"],
#     "axes.unicode_minus": False
# })

# # Plot settings
# plt.figure(figsize=(10, 6))
# bar_width = 0.4
# x = range(len(df))

# # Colors
# colors = {
#     "Grasp Success Rate": sns.color_palette("muted")[0],
#     "Declutter Rate": sns.color_palette("muted")[2]
# }

# # Bar plot
# plt.bar([i - bar_width/2 for i in x], df["SuccessRate"], width=bar_width, label="Grasp Success Rate", color=colors["Grasp Success Rate"])
# plt.bar([i + bar_width/2 for i in x], df["DeclutterRate"], width=bar_width, label="Declutter Rate", color=colors["Declutter Rate"])

# # Labels
# plt.xticks(x, df["Method"], rotation=45, fontsize=12)
# plt.ylabel("Rate", fontsize=13)
# plt.title("Grasp Success Rate and Declutter Rate (Table Clear Task)", fontsize=14)
# plt.legend(loc="upper right", fontsize=11)

# # Layout
# plt.grid(axis='y', linestyle='--', alpha=0.5)
# plt.tight_layout()

# # Save or show
# plt.savefig("table_clear_grasp_declutter_rates.pdf", bbox_inches='tight')
# plt.show()
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns

# # Load scene-level results
# df_scene = pd.read_csv("scene_wise_grasp_results.csv")

# # Font config
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["DejaVu Serif"],
#     "axes.unicode_minus": False
# })

# # Output path
# output_path_scene = "/home/raphael/mount/plots/table_clear_results.pdf"

# # Color mapping
# blues = sns.color_palette("Blues", 4)[1:3]
# reds = sns.color_palette("Reds", 4)[1:3]
# yellow = (1.0, 0.85, 0.1)
# green = sns.color_palette("Greens", 4)[1]

# FONTSIZE_LABEL = 12
# FONTSIZE_TITLE = 14

# custom_color_map = {
#     "CF": blues[0],
#     "CF+SSLoss": blues[1],
#     "CGN": reds[0],
#     "CGN+SSLoss": reds[1],
#     "O-CGN*": yellow,
#     "GSNet": green
# }
# default_color = (0.6, 0.6, 0.6)
# method_palette = {m: custom_color_map.get(m, default_color) for m in df_scene["Method"].unique()}

# # Plot settings
# bar_width = 0.4
# x = range(len(df_scene))

# plt.figure(figsize=(12, 6))

# # Bar plots
# plt.bar([i - bar_width/2 for i in x], df_scene["SuccessRate"], width=bar_width,
#         label="Grasp Success Rate", color=[method_palette[m] for m in df_scene["Method"]])
# plt.bar([i + bar_width/2 for i in x], df_scene["DeclutterRate"], width=bar_width,
#         label="Declutter Rate", color=[method_palette[m] for m in df_scene["Method"]])

# # Labels and legend
# plt.xticks(x, df_scene["Method"], rotation=45, fontsize=12)
# plt.ylabel("Rate", fontsize=FONTSIZE_LABEL)
# plt.title("Grasp Success and Declutter Rate (Table Clear Task)", fontsize=FONTSIZE_TITLE)
# plt.legend(loc="upper right", fontsize=11)

# # Clean layout
# plt.grid(axis='y', linestyle='--', alpha=0.5)
# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# plt.tight_layout()
# plt.savefig(output_path_scene, bbox_inches='tight')
# plt.show()
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns

# # Load scene-level results
# df_scene = pd.read_csv("scene_wise_grasp_results.csv")

# # Font config
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["DejaVu Serif"],
#     "axes.unicode_minus": False
# })

# # Output path
# output_path_scene = "/home/raphael/mount/plots/table_clear_results_split.pdf"

# # Color mapping
# blues = sns.color_palette("Blues", 4)[1:3]
# reds = sns.color_palette("Reds", 4)[1:3]
# yellow = (1.0, 0.85, 0.1)
# green = sns.color_palette("Greens", 4)[1]

# FONTSIZE_LABEL = 12
# FONTSIZE_TITLE = 14

# custom_color_map = {
#     "CF": blues[0],
#     "CF+SSLoss": blues[1],
#     "CGN": reds[0],
#     "CGN+SSLoss": reds[1],
#     "O-CGN*": yellow,
#     "GSNet": green
# }
# default_color = (0.6, 0.6, 0.6)
# method_palette = {m: custom_color_map.get(m, default_color) for m in df_scene["Method"].unique()}

# methods = df_scene["Method"]

# # Create figure with two vertically stacked subplots
# fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# # === Grasp Success Rate ===
# ax1.bar(methods, df_scene["SuccessRate"], color=[method_palette[m] for m in methods])
# ax1.set_ylabel("Grasp Success Rate", fontsize=FONTSIZE_LABEL)
# ax1.set_title("Grasp Success Rate by Model", fontsize=FONTSIZE_TITLE)
# ax1.grid(axis='y', linestyle='--', alpha=0.5)
# ax1.spines['top'].set_visible(False)
# ax1.spines['right'].set_visible(False)
# ax1.tick_params(labelsize=12)

# # === Declutter Rate ===
# ax2.bar(methods, df_scene["DeclutterRate"], color=[method_palette[m] for m in methods])
# ax2.set_ylabel("Declutter Rate", fontsize=FONTSIZE_LABEL)
# ax2.set_title("Declutter Rate by Model", fontsize=FONTSIZE_TITLE)
# ax2.set_xticklabels(methods, rotation=45, fontsize=12)
# ax2.grid(axis='y', linestyle='--', alpha=0.5)
# ax2.spines['top'].set_visible(False)
# ax2.spines['right'].set_visible(False)
# ax2.tick_params(labelsize=12)

# # Final layout
# plt.tight_layout()
# plt.savefig(output_path_scene, bbox_inches='tight')
# plt.show()

# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns
# import numpy as np

# # Load scene-level results
# df_scene = pd.read_csv("scene_wise_grasp_results.csv")
# # Identify all *_succs and *_atts columns

# # Identify all *_succs and *_atts columns
# succ_cols = [col for col in df_scene.columns if col.endswith("_succs")]
# att_cols = [col for col in df_scene.columns if col.endswith("_atts")]

# # Compute total success and attempt for global rate
# df_scene["TotalSuccesses"] = df_scene[succ_cols].sum(axis=1)
# df_scene["TotalAttempts"] = df_scene[att_cols].sum(axis=1)
# df_scene["ComputedSuccessRate"] = df_scene["TotalSuccesses"] / df_scene["TotalAttempts"]
# df_scene["ComputedDeclutterRate"] = df_scene["TotalSuccesses"] / (len(succ_cols) * 6)

# # --- Compute per-scene success rates then average ---
# scene_success_rates = []
# scene_declutter_rates = []

# for succ_col, att_col in zip(succ_cols, att_cols):
#     # Avoid division by zero
#     scene_rate = df_scene[succ_col] / df_scene[att_col].replace(0, float('nan'))
#     scene_declutter = df_scene[succ_col] / 6.0  # 6 objects per scene
#     scene_success_rates.append(scene_rate)
#     scene_declutter_rates.append(scene_declutter)

# # Create DataFrames from list of Series
# scene_success_df = pd.concat(scene_success_rates, axis=1)
# scene_declutter_df = pd.concat(scene_declutter_rates, axis=1)

# # Average across scenes
# df_scene["ScenewiseAvgSuccessRate"] = scene_success_df.mean(axis=1, skipna=True)
# df_scene["ScenewiseAvgDeclutterRate"] = scene_declutter_df.mean(axis=1, skipna=True)

# # Show the comparison
# print(df_scene[[
#     "Method", "TotalSuccesses", "TotalAttempts", 
#     "ComputedSuccessRate", "ComputedDeclutterRate", 
#     "ScenewiseAvgSuccessRate", "ScenewiseAvgDeclutterRate"
# ]])

# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["DejaVu Serif"],
#     "axes.unicode_minus": False
# })

# # Output path
# output_path_scene = "/home/raphael/mount/plots/table_clear_results_grouped_by_metric.pdf"

# # Custom color mapping
# blues = sns.color_palette("Blues", 4)[1:3]
# reds = sns.color_palette("Reds", 4)[1:3]
# yellow = (1.0, 0.85, 0.1)
# green = sns.color_palette("Greens", 4)[1]

# FONTSIZE_LABEL = 12
# FONTSIZE_TITLE = 14

# custom_color_map = {
#     "CF": blues[0],
#     "CF+SSLoss": blues[1],
#     "CGN": reds[0],
#     "CGN+SSLoss": reds[1],
#     "O-CGN*": yellow,
#     "GSNet": green
# }
# default_color = (0.6, 0.6, 0.6)

# methods = df_scene["Method"].tolist()
# n_methods = len(methods)
# metrics = ["Grasp Success", "Declutter Rate"]
# x = np.arange(len(metrics))  # [0, 1]
# bar_width = 0.12

# # Set up the figure
# plt.figure(figsize=(12, 6))

# # Plot each model’s results at offset positions
# for i, method in enumerate(methods):
#     success = df_scene.loc[df_scene["Method"] == method, "SuccessRate"].values[0]
#     declutter = df_scene.loc[df_scene["Method"] == method, "DeclutterRate"].values[0]
#     color = custom_color_map.get(method, default_color)
    
#     plt.bar(x[0] + (i - n_methods/2)*bar_width + bar_width/2, success, width=bar_width, label=method if x[0]==0 else "", color=color)
#     plt.bar(x[1] + (i - n_methods/2)*bar_width + bar_width/2, declutter, width=bar_width, color=color)

# # Formatting
# plt.xticks(x, metrics, fontsize=12)
# plt.ylabel("Rate", fontsize=FONTSIZE_LABEL)
# plt.title("Grasp Success and Declutter Rate by Model", fontsize=FONTSIZE_TITLE)
# plt.grid(axis='y', linestyle='--', alpha=0.5)

# # Remove top/right spines
# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.tick_params(labelsize=12)

# # Legend below
# plt.legend(title="Model", bbox_to_anchor=(0.5, -0.15), loc='upper center', ncol=3, fontsize=11, title_fontsize=12)

# # Save and show
# plt.tight_layout()
# plt.savefig(output_path_scene, bbox_inches='tight')
# plt.show()

# plt.savefig(output_path_scene, bbox_inches='tight')
# plt.show()
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns
# import numpy as np

# # Load scene-level results
# df_scene = pd.read_csv("scene_wise_grasp_results.csv")

# # Identify all *_succs and *_atts columns
# succ_cols = [col for col in df_scene.columns if col.endswith("_succs")]
# att_cols = [col for col in df_scene.columns if col.endswith("_atts")]

# # Compute per-scene success and declutter rates
# scene_success_rates = []
# scene_declutter_rates = []

# for succ_col, att_col in zip(succ_cols, att_cols):
#     scene_success = df_scene[succ_col] / df_scene[att_col].replace(0, np.nan)
#     scene_declutter = df_scene[succ_col] / 6.0  # 6 objects per scene
#     scene_success_rates.append(scene_success)
#     scene_declutter_rates.append(scene_declutter)

# # Combine and average
# df_scene["ScenewiseAvgSuccessRate"] = pd.concat(scene_success_rates, axis=1).mean(axis=1, skipna=True)
# df_scene["ScenewiseAvgDeclutterRate"] = pd.concat(scene_declutter_rates, axis=1).mean(axis=1, skipna=True)

# # Plotting configuration
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["DejaVu Serif"],
#     "axes.unicode_minus": False
# })

# output_path_scene = "/home/raphael/mount/plots/table_clear_results_grouped_by_metric_scenewise.pdf"

# # Custom color mapping
# blues = sns.color_palette("Blues", 4)[1:3]
# reds = sns.color_palette("Reds", 4)[1:3]
# yellow = (1.0, 0.85, 0.1)
# green = sns.color_palette("Greens", 4)[1]

# FONTSIZE_LABEL = 12
# FONTSIZE_TITLE = 14

# custom_color_map = {
#     "CF": blues[0],
#     "CF+SSLoss": blues[1],
#     "CGN": reds[0],
#     "CGN+SSLoss": reds[1],
#     "O-CGN*": yellow,
#     "GSNet": green
# }
# default_color = (0.6, 0.6, 0.6)

# methods = df_scene["Method"].tolist()
# n_methods = len(methods)
# metrics = ["Grasp Success", "Declutter Rate"]
# x = np.arange(len(metrics))
# bar_width = 0.12

# # Plot
# plt.figure(figsize=(12, 6))
# for i, method in enumerate(methods):
#     success = df_scene.loc[df_scene["Method"] == method, "ScenewiseAvgSuccessRate"].values[0]
#     declutter = df_scene.loc[df_scene["Method"] == method, "ScenewiseAvgDeclutterRate"].values[0]
#     color = custom_color_map.get(method, default_color)

#     plt.bar(x[0] + (i - n_methods/2)*bar_width + bar_width/2, success,
#             width=bar_width, label=method if x[0] == 0 else "", color=color)
#     plt.bar(x[1] + (i - n_methods/2)*bar_width + bar_width/2, declutter,
#             width=bar_width, color=color)

# # Labels and formatting
# plt.xticks(x, metrics, fontsize=12)
# plt.ylabel("Rate", fontsize=FONTSIZE_LABEL)
# plt.title("Real Robot Experiments", fontsize=FONTSIZE_TITLE)
# plt.grid(axis='y', linestyle='--', alpha=0.5)

# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.tick_params(labelsize=12)

# plt.legend(title="Model", bbox_to_anchor=(0.5, -0.15), loc='upper center', ncol=3, fontsize=11, title_fontsize=12)
# plt.tight_layout()
# plt.savefig(output_path_scene, bbox_inches='tight')
# plt.show()
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns
# import numpy as np

# # Load scene-level results
# df_scene = pd.read_csv("scene_wise_grasp_results.csv")

# # Identify success and attempt columns
# succ_cols = [col for col in df_scene.columns if col.endswith("_succs")]
# att_cols = [col for col in df_scene.columns if col.endswith("_atts")]

# # Compute per-scene success and declutter rates
# scene_success_rates = []
# scene_declutter_rates = []

# for succ_col, att_col in zip(succ_cols, att_cols):
#     success_rate = df_scene[succ_col] / df_scene[att_col].replace(0, np.nan)
#     declutter_rate = df_scene[succ_col] / 6.0
#     scene_success_rates.append(success_rate)
#     scene_declutter_rates.append(declutter_rate)

# scene_success_df = pd.concat(scene_success_rates, axis=1)
# scene_declutter_df = pd.concat(scene_declutter_rates, axis=1)

# # Add mean and std columns
# df_scene["ScenewiseAvgSuccessRate"] = scene_success_df.mean(axis=1, skipna=True)
# df_scene["ScenewiseStdSuccessRate"] = scene_success_df.std(axis=1, skipna=True)
# df_scene["ScenewiseAvgDeclutterRate"] = scene_declutter_df.mean(axis=1, skipna=True)
# df_scene["ScenewiseStdDeclutterRate"] = scene_declutter_df.std(axis=1, skipna=True)

# # Font settings
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["DejaVu Serif"],
#     "axes.unicode_minus": False
# })

# # Output path
# output_path_scene = "/home/raphael/mount/plots/table_clear_results_grouped_by_metric_scenewise_with_errorbars.pdf"

# # Color map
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
#     "O-CGN*": yellow,
#     "GSNet": green
# }

# FONTSIZE_LABEL = 12
# FONTSIZE_TITLE = 14

# # Bar plotting
# methods = df_scene["Method"].tolist()
# n_methods = len(methods)
# metrics = ["Grasp Success", "Declutter Rate"]
# x = np.arange(len(metrics))
# bar_width = 0.12

# plt.figure(figsize=(12, 6))

# for i, method in enumerate(methods):
#     method_row = df_scene[df_scene["Method"] == method].iloc[0]
#     color = custom_color_map.get(method, default_color)

#     # Values and errors
#     success = method_row["ScenewiseAvgSuccessRate"]
#     success_err = method_row["ScenewiseStdSuccessRate"]
#     declutter = method_row["ScenewiseAvgDeclutterRate"]
#     declutter_err = method_row["ScenewiseStdDeclutterRate"]

#     offset = (i - n_methods / 2) * bar_width + bar_width / 2

#     # Bars with error bars
#     plt.bar(x[0] + offset, success, yerr=success_err, capsize=4, width=bar_width,
#             label=method if x[0] == 0 else "", color=color)
#     plt.bar(x[1] + offset, declutter, yerr=declutter_err, capsize=4, width=bar_width,
#             color=color)

# # Formatting
# plt.xticks(x, metrics, fontsize=12)
# plt.ylabel("Rate", fontsize=FONTSIZE_LABEL)
# plt.title("Real Robot Experiments", fontsize=FONTSIZE_TITLE)
# plt.grid(axis='y', linestyle='--', alpha=0.5)

# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.tick_params(labelsize=12)

# # Legend
# plt.legend(title="Model", bbox_to_anchor=(0.5, -0.15), loc='upper center', ncol=3, fontsize=11, title_fontsize=12)

# # Save and show
# plt.tight_layout()
# plt.savefig(output_path_scene, bbox_inches='tight')
# plt.show()
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np

# Load scene-level results
df_scene = pd.read_csv("scene_wise_grasp_results.csv")

# Identify success, attempt, and inference columns
succ_cols = [col for col in df_scene.columns if col.endswith("_succs")]
att_cols = [col for col in df_scene.columns if col.endswith("_atts")]
inf_cols = [col for col in df_scene.columns if col.endswith("_infs")]

# Compute per-scene success and declutter rates
scene_success_rates = []
scene_declutter_rates = []
scene_effectiveness_rates = []

for succ_col, att_col, inf_col in zip(succ_cols, att_cols, inf_cols):
    success_rate = df_scene[succ_col] / df_scene[att_col].replace(0, np.nan)
    declutter_rate = df_scene[succ_col] / 6.0
    effectiveness = df_scene[succ_col] / df_scene[inf_col].replace(0, np.nan)

    scene_success_rates.append(success_rate)
    scene_declutter_rates.append(declutter_rate)
    scene_effectiveness_rates.append(effectiveness)

# Convert to DataFrames
scene_success_df = pd.concat(scene_success_rates, axis=1)
scene_declutter_df = pd.concat(scene_declutter_rates, axis=1)
scene_effectiveness_df = pd.concat(scene_effectiveness_rates, axis=1)

# Add mean and std columns
df_scene["ScenewiseAvgSuccessRate"] = scene_success_df.mean(axis=1, skipna=True)
df_scene["ScenewiseStdSuccessRate"] = scene_success_df.std(axis=1, skipna=True)

df_scene["ScenewiseAvgDeclutterRate"] = scene_declutter_df.mean(axis=1, skipna=True)
df_scene["ScenewiseStdDeclutterRate"] = scene_declutter_df.std(axis=1, skipna=True)

df_scene["ScenewiseAvgEffectiveness"] = scene_effectiveness_df.mean(axis=1, skipna=True)
df_scene["ScenewiseStdEffectiveness"] = scene_effectiveness_df.std(axis=1, skipna=True)

# Font settings
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{times}"
})


# Output path
output_path_scene = "/home/raphael/mount/plots/table_clear_results_grouped_by_metric_with_effectiveness.pdf"

# Color map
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

# Bar plotting
methods = df_scene["Method"].tolist()
n_methods = len(methods)
metrics = [r'\(S_r\)', r'\(D_r\)', r'\(E_r\)']
x = np.arange(len(metrics))
bar_width = 0.12

plt.figure(figsize=(14, 6))

for i, method in enumerate(methods):
    row = df_scene[df_scene["Method"] == method].iloc[0]
    color = custom_color_map.get(method, default_color)

    offset = (i - n_methods / 2) * bar_width + bar_width / 2

    # Values and error bars
    vals = [
        row["ScenewiseAvgSuccessRate"],
        row["ScenewiseAvgDeclutterRate"],
        row["ScenewiseAvgEffectiveness"]
    ]
    errs = [
        row["ScenewiseStdSuccessRate"],
        row["ScenewiseStdDeclutterRate"],
        row["ScenewiseStdEffectiveness"]
    ]

    for j in range(len(x)):
        plt.bar(x[j] + offset, vals[j], yerr=errs[j], capsize=4, width=bar_width,
                label=method if j == 0 else "", color=color)

# Formatting\
plt.ylim(0, 1)  # Ensure y-axis goes from 0 to 1
plt.yticks(np.linspace(0, 1, 6),fontsize=FONTSIZE_LABEL) 
plt.xticks(x, metrics, fontsize=FONTSIZE_LABEL)
plt.ylabel(r'Rate', fontsize=FONTSIZE_LABEL)
plt.title(r'Real Robot Experiments', fontsize=FONTSIZE_TITLE, pad=40)
# plt.grid(axis='y', linestyle='--', alpha=0.5)

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=FONTSIZE_LABEL)

# Legend
plt.legend(title=r'Model', bbox_to_anchor=(0.5, -0.18), loc='upper center', ncol=3, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)

# Save and show
# plt.tight_layout()
plt.savefig(output_path_scene,dpi=1200,  bbox_inches='tight')
plt.show()
