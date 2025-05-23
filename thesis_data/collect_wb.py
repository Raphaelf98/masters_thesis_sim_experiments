import wandb
import matplotlib.pyplot as plt
import matplotlib as mpl
import argparse

# Setup LaTeX-style plots (but saves to PDF)
def setup_pdf_plots():
    mpl.rcParams.update({
        "font.family": "serif",
        "text.usetex": True,
        "figure.figsize": (5, 3),
        "text.latex.preamble": r"\usepackage{times}",
    })

# Load WandB run data
def load_wandb_data(username, project, run_id):
    api = wandb.Api()
    run = api.run(f"{username}/{project}/{run_id}")
    df = run.history(keys=None, pandas=True)
    return df

# Extract valid grasp_success data and assign synthetic step indices
def prepare_eval_data(df, log_interval):
    def is_float(val):
        try:
            float(val)
            return True
        except (ValueError, TypeError):
            return False

    valid_rows = df[df['grasp_success'].apply(is_float)].copy()

    if valid_rows.empty:
        print("No valid 'grasp_success' entries found.")
        return [], []

    valid_rows['grasp_success'] = valid_rows['grasp_success'].astype(float)
    print(f"Total valid grasp_success entries: {len(valid_rows)}")

    # Assign synthetic steps assuming periodic logging
    steps = [log_interval * (i + 1) for i in range(len(valid_rows))]
    grasp_success = valid_rows['grasp_success'].tolist()

    for step, gs in zip(steps, grasp_success):
        print(f"Step: {step}, Grasp Success: {gs}")

    return steps, grasp_success

# Plot helper
def plot_metric(x, y, xlabel, ylabel, title, color='blue'):
    plt.figure(figsize=(10, 4))
    plt.plot(x, y, color=color, linewidth=1.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()

# Main entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot WandB training metrics.")
    parser.add_argument('--project', type=str, required=True, help='WandB project name')
    parser.add_argument('--run_id', type=str, required=True, help='WandB run ID')
    parser.add_argument('--username', type=str, default='raphael98-technical-university-of-berlin', help='WandB username')
    parser.add_argument('--log_interval', type=int, default=1501, help='Step interval for grasp_success logging')
    parser.add_argument('-p', '--preview', action='store_true', help='Show plot before saving')
    parser.add_argument('--out', type=str, default='/home/raphael/mount/plots/test_train.pdf', help='Output PDF path')
    args = parser.parse_args()

    df = load_wandb_data(args.username, args.project, args.run_id)
    steps, grasp_success = prepare_eval_data(df, args.log_interval)

    if not steps:
        print("Aborting: No valid data for plotting.")
        exit(1)

    setup_pdf_plots()
    plot_metric(steps, grasp_success, 'Training Steps', 'Grasp Success', 'Grasp Success over Training Steps', 'blue')

    if args.preview:
        plt.show()

    plt.savefig(args.out)
