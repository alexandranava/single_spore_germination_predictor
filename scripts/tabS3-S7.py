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
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf

def remove_close_neighbors(df, distance=30):
    keep_indices = []

    for exp, group in df.groupby("exp"):
        coords = group[["centroid-0", "centroid-1"]].values

        tree = cKDTree(coords)

        # Find all pairs of spores within `distance` pixels
        close_pairs = tree.query_pairs(r=distance)

        # Remove both spores in every close pair
        remove_positions = set()

        for i, j in close_pairs:
            remove_positions.add(i)
            remove_positions.add(j)

        keep_positions = [
            i for i in range(len(group))
            if i not in remove_positions
        ]

        keep_indices.extend(group.iloc[keep_positions].index)

    return df.loc[keep_indices].copy()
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


  df= pd.read_csv(f'{data_dir}/initial_features.csv')
  df_by_exp4 = df[df['exposures_until_germination']<=4]
  n_spores = df_by_exp4[["exp", "label"]].drop_duplicates().shape[0]
  print(f"Total number of spores: {n_spores}")
  spores_per_exp = df_by_exp4.groupby("exp")["label"].nunique()
  print("\nNumber of spores per experiment:")
  print(spores_per_exp)

  
  anova_results = []

  print("\n Anova on Area")
  area_result, area_tukey = anova_shape_analysis(df, "area_um2")
  anova_results.append(area_result)

  print("\n Anova on Tht(t=0)")
  tht0_result, tht0_tukey = anova_shape_analysis(df, "norm_tht_t0")
  anova_results.append(tht0_result)


