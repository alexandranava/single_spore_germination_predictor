import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from matplotlib.lines import Line2D


plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"


def plot_spore_transition(
    df,
    label,
    exp=None,
    tht_col="tht",
    phc_col="phc",
    time_col="minute",
    xmin=None,
    xmax=None,
    output_path=None
):

    # Select spore
    spore = df[df["label"] == label].copy()

    if exp is not None:
        spore = spore[spore["exp"] == exp]

    spore = spore.sort_values(time_col)

    x = spore[time_col].to_numpy()
    tht = spore[tht_col].to_numpy()
    phc = spore[phc_col].to_numpy()
    pred = spore["pred_germination"].to_numpy()

    fig, ax = plt.subplots(figsize=(7, 3))
    ax2 = ax.twinx()

    # intensity traces
    ax.plot(
        x, tht,
        color="#5E168C",
        linewidth=1.8,
        label="ThT"
    )

    ax2.plot(
        x, phc,
        color="grey",
        linewidth=1.5,
        label="Phase contrast"
    )

    germ_idx = np.flatnonzero(pred == 1)

    if germ_idx.size:
        k = germ_idx[0]

        ax.axvline(
            x[k],
            color="black",
            linestyle="--",
            linewidth=1,
            label="Predicted germination"
        )

        ax.scatter(
            x[k], tht[k],
            color="#56B4E9",
            edgecolor="black",
            s=35,
            zorder=5
        )

        ax2.scatter(
            x[k], phc[k],
            color="#56B4E9",
            edgecolor="black",
            s=35,
            zorder=5
        )

        if k > 0:
            ax.scatter(
                x[k - 1], tht[k - 1],
                color="#E69F00",
                edgecolor="black",
                s=35,
                zorder=5,
                label="Last dormant point"
            )

            ax2.scatter(
                x[k - 1], phc[k - 1],
                color="#E69F00",
                edgecolor="black",
                s=35,
                zorder=5
            )

    # Formatting
    ax.set_xlabel(
        "Time (minutes)" if time_col == "minute" else "Time (hours)"
    )

    ax.set_ylabel("ThT intensity (a.u.)", color="#5E168C")
    ax2.set_ylabel("PhC intensity (a.u.)", color="grey")

    ax.set_title(f"{spore['exp'].iloc[0]}, Spore {label}")

    if xmin is not None or xmax is not None:
        ax.set_xlim(left=xmin, right=xmax)

    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    handles = [
        Line2D([0], [0], color="#5E168C", lw=1.8, label="ThT"),
        Line2D([0], [0], color="grey", lw=1.5, label="Phase contrast"),
        Line2D([0], [0], color="black", ls="--", lw=1,
               label="Predicted germination"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="#56B4E9", markeredgecolor="black",
               label="Predicted point"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="#E69F00", markeredgecolor="black",
               label="Last dormant point")
    ]

    ax.legend(handles=handles, frameon=False, fontsize=8)

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
    else:
        plt.show()

    return fig, (ax, ax2)



if __name__ == "__main__":

    #* read directories
    yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
    results_dir = Path(config["paths"]["results_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])

    #* input path
    test_germ_pred_path = (results_dir /f"test_preds_sc_V255.csv")

    #* output paths
    fig_output = figures_dir / f"fig4b.pdf"

    #* load data 
    df_test = pd.read_csv(test_germ_pred_path)
    df_test["minute"] = df_test["t"] * 5
    df_test["hour"] = df_test["t"] / 12

    #* chosen spores
    example_exp = "M4867_s3"
    example_label = 608

    #* Plot Fig 4b
    plot_spore_transition(
        df_test,
        exp=example_exp,
        label=example_label,
        tht_col="tht",
        phc_col="phc",
        time_col="hour",
        xmin=0,
        xmax=8,
        output_path=fig_output
    )
