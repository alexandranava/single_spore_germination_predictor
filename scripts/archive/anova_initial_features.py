import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import f_oneway
import yaml
from pathlib import Path


def anova_shape_analysis(df, x, n_germinant_col="exposures_until_germination"):
    analysis_df = df[[x, n_germinant_col]].dropna()

    groups = [
        group[x].values
        for _, group in analysis_df.groupby(n_germinant_col)
    ]

    F, pval = f_oneway(*groups)

    tukey = pairwise_tukeyhsd(
        endog=analysis_df[x],
        groups=analysis_df[n_germinant_col],
        alpha=0.05,
    )

    print(f"F = {F:.3f}, p-value = {pval:.3e}")
    print(tukey)

    return {
        "feature": x,
        "anova_F": F,
        "anova_pvalue": pval,
        "n_groups": len(groups),
        "n_spores": len(analysis_df),
    }, tukey


if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  data_dir = Path(config["paths"]["data_dir"])

  df0 = pd.read_csv(data_dir/'initial_features.csv')

  n_spores = df0[["exp", "label"]].drop_duplicates().shape[0]
  print(f"Total number of spores: {n_spores}")
  spores_per_exp = df0.groupby("exp")["label"].nunique()
  print("\nNumber of spores per experiment:")
  print(spores_per_exp)

  print("\n anova results:")
  area_result, area_tukey = anova_shape_analysis(df0, "area_um2")

