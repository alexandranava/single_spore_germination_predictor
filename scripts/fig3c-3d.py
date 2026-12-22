from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml


def plot_germination(
    df,
    y_col="norm_tht",
    ylabel="ylabel",
    output_path=None,
    xmax=8.3333,
    pred_col="pred_germination"
    ):
    groups = list(df.groupby(["exp", "label"], sort=False))

    exposures = np.sort(
        df.loc[df["germinant"] != 0, "hour"].dropna().unique()
    )

    ymin, ymax = df[y_col].min(), 0.5#df[y_col].max()
    margin = 0.08 * max(ymax - ymin, 0.1)

    for i in range(0, len(groups), 3):
        selected = groups[i:i + 3]
        n = len(selected)

        fig, axes = plt.subplots(
            1, n,
            figsize=(4.2 * n, 3.4),
            sharex=True,
            sharey=True,
            squeeze=False
        )

        for j, ((exp, label), spore) in enumerate(selected):
            ax = axes[0, j]
            spore = spore.sort_values("hour")

            x = spore["hour"].to_numpy()
            true = spore["germination"].to_numpy()
            pred = spore[pred_col].to_numpy(dtype=float)

            # Experimental trace
            if y_col == 'sim_norm_tht':
                y_true = spore['norm_tht'].to_numpy()
                y_sim = spore['sim_norm_tht'].to_numpy()
                ax.plot(x, y_true, color="#5E168C", linewidth=1.8, zorder=3, label = 'true')
                ax.plot(x, y_sim, color="tab:blue", linewidth=1.8, zorder=3, label = 'sim')
            if y_col == 'norm_tht':
                y_true = spore['norm_tht'].to_numpy()
                ax.plot(x, y_true, color="#5E168C", linewidth=1.8, zorder=3, label = 'true')

            # True germination time
            germ_idx = np.flatnonzero(true == 1)

            if germ_idx.size:
                ax.axvline(
                    x[germ_idx[0]],
                    color="black",
                    linewidth=1.5,
                    zorder=4
                )

            # Germinant exposures
            for t in exposures:
                if 0 <= t <= xmax:
                    ax.axvline(
                        t,
                        color="#D0D0D0",
                        linestyle="--",
                        linewidth=0.8,
                        zorder=0
                    )

            # Prediction errors
            if len(x) > 1:
                dt = np.median(np.diff(x))

                for k in np.flatnonzero(true != pred):
                    end = x[k + 1] if k < len(x) - 1 else min(x[k] + dt, xmax)

                    ax.axvspan(
                        x[k], end,
                        color="#E57373",
                        alpha=0.25,
                        linewidth=0,
                        zorder=1
                    )

            # Formatting
            ax.set_xlim(0, xmax)
            ax.set_ylim(ymin - margin, ymax + margin)
            ax.set_xlabel("Time (hours)", fontsize=10)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{exp}, Spore {label}", fontsize=10, pad=48)

            if j == 0:
                ax.set_ylabel(y_col, fontsize=10)

            ax.tick_params(labelsize=8, direction="out")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.subplots_adjust(
            left=0.08,
            right=0.98,
            top=0.70,
            bottom=0.28,
            wspace=0.25
        )

        if output_path is not None:
            path = Path(output_path)
            fig.savefig(output_path, bbox_inches="tight", dpi=300)
            plt.close(fig)
        else:
            plt.show()

        
if __name__ == "__main__":

    # Load configuration
    yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"

    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    results_dir = Path(config["paths"]["results_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])

    # Load one-step-ahead and in silico predictions
    df_test = pd.read_csv(results_dir / "test_preds_V255.csv")
    df_sim = pd.read_csv(results_dir / "test_preds_sim_V255.csv")

    # Merge predictions
    df_sim = df_sim[
        ["exp", "label", "t", "pred_norm_tht", "pred_germination_prob"]
    ].rename(columns={
        "pred_norm_tht": "sim_norm_tht",
        "pred_germination_prob": "sim_germination_prob"
    })

    df = df_test.merge(
        df_sim,
        on=["exp", "label", "t"],
        how="left",
        validate="one_to_one"
    )

    # Convert germination probabilities to binary predictions
    for prefix in ["pred", "sim"]:
        prob = df[f"{prefix}_germination_prob"]

        df[f"{prefix}_germination"] = (
            prob.ge(0.5)
            .where(prob.notna())
            .fillna(0)
            .astype(int)
        )

    # Convert time to hours
    df["hour"] = df["t"] / 12

    # Select representative spores
    example_labels = [229, 233, 714]
    df_plot = df[df["label"].isin(example_labels)].copy()

    # Figure 4c: One-step-ahead predictions
    plot_germination(
        df_plot,
        y_col="norm_tht",
        ylabel="Norm. ThT Intensity",
        pred_col="pred_germination",
        output_path=figures_dir / "fig3c.pdf"
    )

    # Figure 4d: Autoregressive predictions
    plot_germination(
        df_plot,
        y_col="sim_norm_tht",
        ylabel="Norm. ThT Intensity",
        pred_col="sim_germination",
        output_path=figures_dir / "fig3d.pdf"
    )
