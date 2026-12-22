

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

def calculate_errors_per_spore(df, fg_col="fg", fd_col="fd", error_col = 'pred_germ_error_binary',
                           label_col="label"):
    results = []

    for (exp, label), spore in df.groupby(["exp", label_col]):
        results.append({
            "exp": exp,
            label_col: label,
            "fg_counts": spore[fg_col].sum(),
            "fd_counts": spore[fd_col].sum(),
            'error_counts': abs(spore[error_col]).sum()
        })

    return pd.DataFrame(results)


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


  #* load dfs
  df_test = pd.read_csv(test_pred_path)


  #* calculate fg, fd, tg, td per spore from temporal threshold
  cm_per_spore_temporal_threshold = calculate_errors_per_spore(df_test)


  print(f'absolute errors:===========')
  print(f"Median frame error: {cm_per_spore_temporal_threshold['error_counts'].median():.1f}")

  for n_errors in [0, 1, 2]:
    percent_exact = (cm_per_spore_temporal_threshold["error_counts"] == n_errors).mean() * 100
    percent_cumulative = (cm_per_spore_temporal_threshold["error_counts"] <= n_errors).mean() * 100

    print(
        f"{n_errors} errors: "
        f"{percent_exact:.1f}% exact, "
        f"{percent_cumulative:.1f}% cumulative"
    )

  print(f'fd errors:===========')
  print(f"Median frame error: {cm_per_spore_temporal_threshold['fd_counts'].median():.1f}")
  for n_errors in [0, 1, 2]:
    percent_exact = (cm_per_spore_temporal_threshold["fd_counts"] == n_errors).mean() * 100
    percent_cumulative = (cm_per_spore_temporal_threshold["fd_counts"] <= n_errors).mean() * 100

    print(
        f"{n_errors} errors: "
        f"{percent_exact:.1f}% exact, "
        f"{percent_cumulative:.1f}% cumulative"
    )

  print(f'fg errors:===========')
  print(f"Median frame error: {cm_per_spore_temporal_threshold['fg_counts'].median():.1f}")
  for n_errors in [0, 1, 2]:
    percent_exact = (cm_per_spore_temporal_threshold["fg_counts"] == n_errors).mean() * 100
    percent_cumulative = (cm_per_spore_temporal_threshold["fg_counts"] <= n_errors).mean() * 100

    print(
        f"{n_errors} errors: "
        f"{percent_exact:.1f}% exact, "
        f"{percent_cumulative:.1f}% cumulative"
    )

