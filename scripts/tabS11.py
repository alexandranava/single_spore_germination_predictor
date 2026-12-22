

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

  #* read in data 
  df_test = pd.read_csv(test_pred_path)


  #* calculate error in number of exposures
  df_test = add_germ_exposures_until_germination(df_test)
  df_test = add_pred_germ_exposures_until_germination(df_test)
  df_test["exposure_timing_error"] = (df_test["pred_exposures_until_germination"] - df_test["exposures_until_germination"])
  exposure_errors = calculate_exposure_errors_per_spore(df_test)

  #* print exposure timing error distribution for entire test set
  print(exposure_errors["exposure_timing_error"].value_counts(dropna=False).sort_index()/len(exposure_errors) * 100)

  #* median absolute, early, and late errors for entire test set
  early_errors = exposure_errors.loc[exposure_errors["exposure_timing_error"] < 0,"exposure_timing_error"]
  late_errors = exposure_errors.loc[exposure_errors["exposure_timing_error"] > 0,"exposure_timing_error"]

  print("Median early error:", early_errors.median())
  print("Median late error:", late_errors.median())
  print("Median absolute exposure error:", exposure_errors["exposure_timing_error"].abs().median())


  #* print exposure timing error distribution for groups that germinated following different exposures. 
  for exposure_number, exposure_group in exposure_errors.groupby("exposures_until_germination"):

    errors = exposure_group["exposure_timing_error"]#.dropna()

    print(f"\nExposure number: {exposure_number:.0f}")
    print(f"N = {len(errors)}")
    print(f"Median signed exposure error: {errors.median():.1f}")
    print(f"Median absolute exposure error: {errors.abs().median():.1f}")

    for n in [0, -1, 1]:
        percent_exact = (errors == n).mean() * 100

        print(
            f"{n:+d} exposure error: "
            f"{percent_exact:.1f}%"
        )