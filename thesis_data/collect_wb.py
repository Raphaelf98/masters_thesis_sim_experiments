import wandb
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl

# First, define the LaTeX setup before plotting.
def setup_latex_plots():
    mpl.use("pgf")
    mpl.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
        "figure.figsize": (5, 3),
        "pgf.preamble": "\n".join([
            r"\usepackage[utf8x]{inputenc}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{times}"
        ]),
    })

# Load Wandb data
def load_wandb_data(username, project, run_id):
    api = wandb.Api()
    run = api.run(f"{username}/{project}/{run_id}")
    df = run.history()
    return df

# Separate data
def prepare_data(df):
    df_train = df[['_step', 'loss']].dropna(subset=['loss'])
    df_eval = df[['_step', 'grasp_success', 'object_grasp_ratio']].dropna(how='all', subset=['grasp_success', 'object_grasp_ratio'])
    df_val = df[['_step', 'validation/loss']].dropna(subset=['validation/loss'])
    return df_train, df_eval, df_val

# Plot individual metrics
def plot_metric(x, y, xlabel, ylabel, title, color='blue'):
    plt.figure(figsize=(10, 4))
    plt.plot(x, y, color=color, linewidth=1.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()

# Main execution
if __name__ == "__main__":
    username = 'raphael98-technical-university-of-berlin'
    project = 'ContactGraspNet'
    run_id = 'u8v57k0b'

    df = load_wandb_data(username, project, run_id)
    df_train, df_eval, df_val = prepare_data(df)

    # Call this before any plotting commands!
    setup_latex_plots()

    # Plot and directly save to PGF (Do NOT call plt.show())
    plot_metric(df_train['_step'], df_train['loss'], 'Training Steps', 'Loss', 'Loss over Training Steps', 'blue')
    plt.savefig('/home/raphael/mount/plots/test_train.pgf')

    # Repeat the process separately for each metric you want to save in PGF format

# import matplotlib.pyplot as plt
# import matplotlib as mpl

# mpl.use("pgf")
# mpl.rcParams.update({
#     "pgf.texsystem": "pdflatex",
#     "font.family": "serif",
#     "text.usetex": True,
#     "pgf.rcfonts": False,
#     "font.size": 10,
#     "figure.figsize": (5, 3),
#     "pgf.preamble": "\n".join([
#         r"\usepackage[utf8x]{inputenc}",
#         r"\usepackage[T1]{fontenc}",
#         r"\usepackage{times}"
#     ])
# })

# # Example plot to ensure content is plotted
# plt.plot([1, 2, 3], [4, 5, 6], label="Sample Line")

# plt.xlabel("X Axis")
# plt.ylabel("Y Axis")
# plt.title("Sample Plot")
# plt.legend()

# # Save after plotting commands
# plt.savefig("/home/raphael/mount/plots/abctrain.pgf")
