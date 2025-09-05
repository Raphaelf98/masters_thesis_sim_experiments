# import wandb
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import argparse

# def setup_pdf_plots():
#     """Configure matplotlib for LaTeX-quality PDF output"""
#     mpl.rcParams.update({
#         "font.family": "serif",
#         "text.usetex": True,
#         "figure.figsize": (8, 5),
#         "font.size": 12,
#         "text.latex.preamble": r"\usepackage{times}",
#     })

# def main():
#     parser = argparse.ArgumentParser(description="Extract and plot validation loss from wandb")
#     parser.add_argument('--project', type=str, required=True, help='WandB project name')
#     parser.add_argument('--run_id', type=str, required=True, help='WandB run ID')
#     parser.add_argument('--username', type=str, default='raphael98-technical-university-of-berlin', help='WandB username')
#     parser.add_argument('--out', type=str, default='validation_loss.pdf', help='Output file path')
#     parser.add_argument('--preview', action='store_true', help='Show plot before saving')
    
#     args = parser.parse_args()
    
#     api = wandb.Api()
#     run = api.run(f"{args.username}/{args.project}/{args.run_id}")
    
#     steps = []
#     losses = []
    
#     for i, row in run.history(keys=["validation/loss"]).iterrows():
#         if row["validation/loss"] is not None:
#             steps.append(row["_step"])
#             losses.append(row["validation/loss"])
#             print(f"Step {row['_step']}: {row['validation/loss']}")
    
#     print(f"Found {len(steps)} validation loss points")
    
#     if not steps:
#         print("No validation loss data found")
#         return
    
#     setup_pdf_plots()
    
#     plt.figure(figsize=(10, 6))
#     plt.plot(steps, losses, 'b-', linewidth=2, marker='o', markersize=6)
#     plt.xlabel('Training Steps')
#     plt.ylabel('Validation Loss')
#     plt.title('Validation Loss over Training Steps')
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
    
#     plt.savefig(args.out, dpi=300, bbox_inches='tight')
#     print(f"Plot saved to: {args.out}")
    
#     if args.preview:
#         plt.show()

# if __name__ == "__main__":
#     main()
import wandb
import matplotlib.pyplot as plt
import matplotlib as mpl
import argparse
import pandas as pd
import seaborn as sns
import numpy as np
from matplotlib.ticker import ScalarFormatter
# Setup fonts with LaTeX
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{times}"
})

# Define the experiments and their labels
EXPERIMENTS = {
    "ContactFormer": {
        "project": "ContactFormer",
        "run_id": "ptv2-revised-robo-eval_20250422111445",
        "label": "ContactFormer"
    },
    "ContactFormer_Loss": {
        "project": "ContactFormer", 
        "run_id": "ptv2-final_20250517215938",
        "label": "ContactFormer + S.S. Loss"
    },
    "ContactGraspNet": {
        "project": "ContactGraspNet",
        "run_id": "robo-eval-backup_20250430172228",  # Your existing run
        "label": "ContactGraspNet"
    },
    "ContactGraspNet_Loss": {
        "project": "ContactGraspNet",
        "run_id": "robo-eval-loss-final_20250517220131",
        "label": "ContactGraspNet + S.S. Loss"
    }
}
FONTSIZE_LABEL = 14
FONTSIZE_TITLE = 16
def setup_colors():
    """Setup the same color scheme as your original script"""
    # 2 shades of blue for ContactFormer
    blues = sns.color_palette("Blues", 4)[1:3]  # skip the very lightest blue
    # 2 shades of red for ContactGraspNet
    reds = sns.color_palette("Reds", 4)[1:3]  # skip the very lightest red
    # Combine them: [CF original, CF + loss, CGN original, CGN + loss]
    return blues + reds

def load_wandb_metrics(username, project, run_id):
    """Load validation loss and training loss metrics from wandb, filtered to max step 140k"""
    try:
        api = wandb.Api()
        run = api.run(f"{username}/{project}/{run_id}")
        
        steps = []
        val_losses = []
        train_steps = []
        train_losses = []
        MAX_STEP = 144_000
        
        # Extract validation loss (up to MAX_STEP)
        for i, row in run.history(keys=["validation/loss"]).iterrows():
            if row["_step"] <= MAX_STEP and row["validation/loss"] is not None:
                steps.append(row["_step"])
                val_losses.append(row["validation/loss"])
        
        # Extract training loss (up to MAX_STEP)
        for i, row in run.history(keys=["loss"]).iterrows():
            if row["_step"] <= MAX_STEP and row["loss"] is not None:
                train_steps.append(row["_step"])
                train_losses.append(row["loss"])
        
        print(f"Loaded {len(val_losses)} validation and {len(train_losses)} training loss points from {run_id}")
        return steps, val_losses, train_steps, train_losses
    
    except Exception as e:
        print(f"Error loading run {run_id}: {e}")
        return [], [], [], []
    except Exception as e:
        print(f"Error loading run {run_id}: {e}")
        return [], [], [], []

def plot_all_metrics(experiments, username, output_pdf_base):
    """Create separate plots for validation loss and training loss"""
    colors = setup_colors()
    colors = [
    "#1f77b4",  # CF
    "#ff7f0e",  # CF + SSLoss
    "#2ca02c",  # CGN
    "#d62728",  # CGN + SSLoss
    ]

    # === Plot 1: Validation Loss ===
    plt.figure(figsize=(8, 5))
    
    for i, (exp_name, exp_config) in enumerate(experiments.items()):
        val_steps, val_losses, _, _ = load_wandb_metrics(
            username, exp_config["project"], exp_config["run_id"]
        )
        
        if val_steps and val_losses:
            # Sort by steps for proper line plotting
            sorted_data = sorted(zip(val_steps, val_losses), key=lambda x: x[0])
            steps_sorted, val_losses_sorted = map(list, zip(*sorted_data))
            
            plt.plot(steps_sorted, val_losses_sorted, 
                    color=colors[i], linestyle='-', linewidth=2,
                    label=exp_config["label"])
    
    plt.xlabel(r'Training Steps', fontsize=FONTSIZE_LABEL)
    plt.ylabel(r'Validation Loss', fontsize=FONTSIZE_LABEL)
    plt.title(r'Validation Loss during Training', fontsize=FONTSIZE_TITLE, pad=40)
    plt.legend()
    plt.grid(False)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(axis='x', style='sci', scilimits=(4,4))
    plt.xticks(fontsize=FONTSIZE_LABEL)
    plt.yticks(fontsize=FONTSIZE_LABEL)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.legend(title="Model", bbox_to_anchor=(0.5, -0.18), loc='upper center', ncol=4, fontsize=FONTSIZE_LABEL, title_fontsize=FONTSIZE_LABEL)
    plot1_path = output_pdf_base.replace(".pdf", "_validation_loss.pdf")
    plt.savefig(plot1_path, dpi=1200, bbox_inches='tight')
    print(f"Saved Validation Loss plot to: {plot1_path}")
    plt.close()

    # === Plot 2: Training Loss ===
    plt.figure(figsize=(10, 6))
    
    for i, (exp_name, exp_config) in enumerate(experiments.items()):
        _, _, train_steps, train_losses = load_wandb_metrics(
            username, exp_config["project"], exp_config["run_id"]
        )
        
        if train_steps and train_losses:
            # Sort by steps for proper line plotting
            sorted_data = sorted(zip(train_steps, train_losses), key=lambda x: x[0])
            steps_sorted, train_losses_sorted = map(list, zip(*sorted_data))
            
            # Optionally subsample training loss for cleaner visualization
            if len(steps_sorted) > 1000:
                # Take every nth point to reduce noise
                n = len(steps_sorted) // 500
                steps_sorted = steps_sorted[::n]
                train_losses_sorted = train_losses_sorted[::n]
            
            plt.plot(steps_sorted, train_losses_sorted, 
                    color=colors[i], linestyle='-', linewidth=1.5,
                    label=exp_config["label"], alpha=0.8)
    
    plt.xlabel(r'Training Steps', fontsize=FONTSIZE_LABEL)
    plt.ylabel(r'Training Loss', fontsize=FONTSIZE_LABEL)
    plt.title(r'Training Loss during Training', fontsize=FONTSIZE_TITLE, pad=40)
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.xticks(fontsize=FONTSIZE_LABEL)
    plt.yticks(fontsize=FONTSIZE_LABEL)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plot2_path = output_pdf_base.replace(".pdf", "_training_loss.pdf")
    plt.savefig(plot2_path, dpi=1200, bbox_inches='tight')
    print(f"Saved Training Loss plot to: {plot2_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Plot loss metrics from wandb")
    parser.add_argument('--username', type=str, default='raphael98-technical-university-of-berlin', help='WandB username')
    parser.add_argument('--out', type=str, default='/home/raphael/mount/plots/loss_metrics.pdf', help='Output PDF base path')
    
    args = parser.parse_args()
    
    # Use experiments as defined
    experiments = EXPERIMENTS.copy()
    
    # Filter out experiments without run IDs
    valid_experiments = {k: v for k, v in experiments.items() if v["run_id"] and "your_" not in v["run_id"]}
    
    if not valid_experiments:
        print("No valid experiments specified.")
        return
    
    print(f"Plotting {len(valid_experiments)} experiments:")
    for name, config in valid_experiments.items():
        print(f"  {name}: {config['project']}/{config['run_id']}")
    
    plot_all_metrics(valid_experiments, args.username, args.out)

if __name__ == "__main__":
    main()