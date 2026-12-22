

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
from matplotlib.colors import TwoSlopeNorm
import matplotlib.cm as cm

def plot_exposure_timing_errors_allspores(df):
    plot_df = df[["exposure_timing_error"]].copy()

    counts = (
        plot_df["exposure_timing_error"]
        .value_counts()
        .sort_index()
    )

    error_vals = counts.index.astype(float)

    norm = TwoSlopeNorm(
        vmin=error_vals.min(),
        vcenter=0,
        vmax=error_vals.max()
    )

    cmap = cm.get_cmap("coolwarm")
    colors = [cmap(norm(x)) for x in error_vals]

    fig, ax = plt.subplots(figsize=(4, 3))

    ax.bar(
        error_vals,
        counts.values,
        color=colors,
        width=0.8
    )

   # ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel(
        "Prediction error (predicted − actual exposures)",
        fontsize=8
    )
    ax.set_ylabel("Number of spores", fontsize=8)

    ax.tick_params(axis="both", labelsize=7)

    plt.tight_layout()

def calculate_exposure_errors_per_spore(df, label_col="label"):

    return (
        df[
            [
                "exp",
                label_col,
                "exposures_until_germination",
                "pred_exposures_until_germination",
                "exposure_timing_error"
            ]
        ]
        .drop_duplicates(["exp", label_col])
        .reset_index(drop=True)
    )
def add_germ_exposures_until_germination(df):
    frame_exposures = (
        df.groupby(["exp", "t"], as_index=False)["germinant"]
          .max()
    )

    frame_exposures["n_exposures"] = (
        frame_exposures.groupby("exp")["germinant"]
                      .transform(lambda x: x.gt(0).cumsum())
    )

    df = df.merge(
        frame_exposures[["exp", "t", "n_exposures"]],
        on=["exp", "t"],
        how="left"
    )

    df["exposures_until_germination"] = (
        df.groupby(["exp", "label"])["n_exposures"]
          .transform(lambda x: x[df.loc[x.index, "germination"] == 1].iloc[0]
                    if (df.loc[x.index, "germination"] == 1).any()
                    else np.nan)
    )
    return df
def add_pred_germ_exposures_until_germination(df):

    df = df.copy()

    df["pred_exposures_until_germination"] = (
        df.groupby(["exp", "label"])["n_exposures"]
        .transform(
            lambda x: x[df.loc[x.index, "pred_germination"] == 1].iloc[0]
            if (df.loc[x.index, "pred_germination"] == 1).any()
            else np.nan
        )
    )

    return df



##==================================================
if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)


  #* read in directories 
  results_dir = Path(config["paths"]["results_dir"])
  figures_dir = Path(config["paths"]["figures_dir"])

  #* input paths: 
  test_pred_path = results_dir/f'test_preds_sc_V255.csv'

  #* output fn 
  allspores_fn = f'fig3b.pdf'

  #* read in data 
  df_test = pd.read_csv(test_pred_path)


  #* calculate error in number of exposures
  df_test = add_germ_exposures_until_germination(df_test)
  df_test = add_pred_germ_exposures_until_germination(df_test)
  df_test["exposure_timing_error"] = (df_test["pred_exposures_until_germination"] - df_test["exposures_until_germination"])
  exposure_errors = calculate_exposure_errors_per_spore(df_test)


  plot_exposure_timing_errors_allspores(exposure_errors)
  plt.savefig(figures_dir/allspores_fn)
