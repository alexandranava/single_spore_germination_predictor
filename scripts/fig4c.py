
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path



def plot_phc_spores(
    df,
    y_col="phc",
    time_col="hour",
    output_path=None
):

    groups = list(df.groupby(["exp", "label"], sort=False))

    fig, axes = plt.subplots(
        1, len(groups),
        figsize=(9, 2.5),
        sharey=True,
        squeeze=False
    )

    for i, ((exp, label), spore) in enumerate(groups):

        ax = axes[0, i]
        spore = spore.sort_values(time_col)

        x = spore[time_col].to_numpy()
        y = spore[y_col].to_numpy()
        germ = spore["germination"].to_numpy()

        ax.plot(
            x, y,
            color="grey",
            linewidth=1.5
        )

        germ_idx = np.flatnonzero(germ == 1)

        if germ_idx.size:
            k = germ_idx[0]
            germ_time = x[k]

            ax.axvline(
                germ_time,
                color="grey",
                linestyle="--",
                linewidth=1
            )

            if k > 0:
                ax.scatter(
                    x[k - 1], y[k - 1],
                    color="#E69F00",
                    edgecolor="black",
                    s=25,
                    zorder=5
                )

            ax.scatter(
                x[k], y[k],
                color="#56B4E9",
                edgecolor="black",
                s=25,
                zorder=5
            )

        ax.set_xlabel("Time (hours)", fontsize=9)
        ax.tick_params(labelsize=8)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if i == 0:
            ax.set_ylabel("PhC intensity (norm)", fontsize=9)

    plt.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
    else:
        plt.show()

    return fig, axes



def normalize_phc_per_spore(df, phc_col="phc"):

    df = df.copy()

    groups = df.groupby(["exp", "label"])[phc_col]

    phc_min = groups.transform("min")
    phc_max = groups.transform("max")

    denominator = phc_max - phc_min

    df["norm_phc"] = np.where(
        denominator > 0,
        (df[phc_col] - phc_min) / denominator,
        0.0
    )

    return df
if __name__ == "__main__":

    #* read dirs
    yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
    results_dir = Path(config["paths"]["results_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])

    #* load data 
    test_germ_pred_path = (results_dir / f"test_preds_sc_V255.csv")
    df = pd.read_csv(test_germ_pred_path)
    df["hour"] = df["t"] / 12


    spores = [710, 545, 830]
    df = df[df['label'].isin(spores)]


    # Normalize PhC per spore
    df_plot = normalize_phc_per_spore(df)

    # Plot
    plot_phc_spores(
        df_plot,
        y_col="norm_phc",
        time_col="hour",
        output_path=figures_dir / "fig4c.pdf"
    )
    plt.show()