import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
def add_selfcorrected_germination(
    df,
    pred_col="pred_germination",
    track_col="label"
):
    df = df.sort_values(["exp", track_col, "t"]).copy()

    df["pred_germination"] = (
        df.groupby(["exp", track_col])[pred_col]
          .transform(lambda x: x.iloc[::-1].cummin().iloc[::-1])
          .astype(int)
    )

    df["pred_germination_idx"] = (
        df["t"]
        .where(df["pred_germination"] == 1)
        .groupby([df["exp"], df["label"]])
        .transform("min")
    )

    return df

def add_pred_germination_errors(
    df,
    true_col="germination",
    pred_col="pred_germination"
):
    df = df.copy()

    df["pred_germ_error"] = df[pred_col] - df[true_col]

    df["pred_germ_error_binary"] = df["pred_germ_error"].ne(0).astype(int)

    df["fg"] = df["pred_germ_error"].eq(1)
    df["fd"] = df["pred_germ_error"].eq(-1)
    df["correct"] = df["pred_germ_error"].eq(0)

    return df

if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)


  #* read in directories 
  results_dir = Path(config["paths"]["results_dir"])

  #* input fns:
  test_pred_fn = f'test_preds_V255.csv'

  #* output fns:
  test_pred_out_fn = f'test_preds_sc_V255.csv'

  #* load dfs
  df = pd.read_csv(results_dir / test_pred_fn)
  df = add_selfcorrected_germination(df)
  df = add_pred_germination_errors(df)

  #* save dfs
  df.to_csv(results_dir / test_pred_out_fn, index=False)
