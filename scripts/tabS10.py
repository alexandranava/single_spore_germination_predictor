import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
def add_germination_frame(df, track_col="label"):
    df = df.copy()

    df["germination_timepoint"] = (
        df["t"]
        .where(df["germination"] == 1)
        .groupby([df["exp"], df[track_col]])
        .transform("min")
    )

    return df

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

def violin_cm_by_exposure(df):
    num_exposure_germination = sorted(
    df["exposures_until_germination"].dropna().unique()
    )

    fig, ax = plt.subplots(
        1,
        len(num_exposure_germination),
        figsize=(len(num_exposure_germination) * 2, 3),
        sharey=True
    )

    for i, (exposure_number, exposure_df) in enumerate(
        df.groupby("exposures_until_germination")
    ):
        violinplot_cm_per_spore(
            exposure_df,
            ax=ax[i]
        )

        ax[i].set_title(f"{exposure_number:.0f} exposures")
        ax[i].set_xlabel("")
        #ax[i].set_ylabel("Absolute errors")
    return fig
      

def calculate_errors_per_spore(df, fg_col="fg", fd_col="fd", error_col = 'pred_germ_error',
                           label_col="label"):
    results = []

    for (exp, label), spore in df.groupby(["exp", label_col]):
        results.append({
            "exp": exp,
            label_col: label,
            "fg_counts": spore[fg_col].sum(),
            "fd_counts": spore[fd_col].sum(),
            'error_counts': abs(spore[error_col]).sum(),
            "exposures_until_germination": spore["exposures_until_germination"].iloc[0]

        })

    return pd.DataFrame(results)

##==================================================
if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)



  #* read in directories 
  results_dir = Path(config["paths"]["results_dir"])

  #* input paths: 
  test_pred_path = results_dir/f'test_preds_sc_V255.csv'


  #* load dfs
  df_test = pd.read_csv(test_pred_path)
  df_test = add_germination_frame(df_test)
  df_test = add_germ_exposures_until_germination(df_test)


  #* calculate fg, fd, tg, td per spore from temporal threshold
  df = calculate_errors_per_spore(df_test)


  for exposure, group in df.groupby("exposures_until_germination"):

    print(f"\n{exposure:.0f} exposures")
    print(f"N = {len(group)}")
    print(f"Median frame error: {group['error_counts'].median():.1f}")

    for n_errors in [0, 1, 2]:
        percent_exact = (group["error_counts"] == n_errors).mean() * 100
        percent_cumulative = (group["error_counts"] <= n_errors).mean() * 100

        print(
            f"{n_errors} errors: "
            f"{percent_exact:.1f}% exact, "
            f"{percent_cumulative:.1f}% cumulative"
        )

