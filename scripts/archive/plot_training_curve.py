import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path

def plot_training_history(df, save_path=None):
    df = df.copy()
    df["epoch"] = np.arange(len(df))

    # Germination + total loss
    plt.figure(figsize=(3, 2))

    if "germination_loss" in df.columns:
        sns.lineplot(data=df, x="epoch", y="germination_loss",
                     label="Train Germination Loss",
                     color="tab:green", alpha=0.5, linewidth=3)

    if "val_germination_loss" in df.columns:
        sns.lineplot(data=df, x="epoch", y="val_germination_loss",
                     label="Val Germination Loss",
                     color="tab:green", linewidth=3)


    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Germination Training History", fontsize = 10)
    plt.legend(fontsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(f"{save_path}_loss.pdf")
    else:
        plt.show()

    # Feature RMSE
    plt.figure(figsize=(3, 2))

    if "feature_rmse" in df.columns:
        sns.lineplot(data=df, x="epoch", y="feature_rmse",
                     label="Train Feature RMSE",
                     color="tab:purple", alpha=0.5, linewidth=3)
    if "val_feature_rmse" in df.columns:
        sns.lineplot(data=df, x="epoch", y="val_feature_rmse",
                     label="Val Feature RMSE",
                     color="tab:purple", linewidth=3)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Feature Reconstruction", fontsize=10)
    plt.legend(fontsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(f"{save_path}_rmse.pdf")
    else:
        plt.show()

if __name__ == '__main__':
    yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
    results_dir = Path(config["paths"]["results_dir"])
    figure_output_dir = Path(config["paths"]["figures_dir"])

    history_path = results_dir / f"history_V255.csv"

    df = pd.read_csv(history_path)
    plot_training_history(df, save_path= figure_output_dir / f"history_V255")