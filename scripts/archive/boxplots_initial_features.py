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



def boxplot_feature_germinant_exposures(
    df, feature,
    nexposure_col='exposures_until_germination'
):
    df = df.copy()

    fig, ax = plt.subplots(figsize=(4, 3))

    sns.boxplot(
        x=nexposure_col,
        y=feature,
        data=df,
        ax=ax
    )

    groups = sorted(df[nexposure_col].dropna().unique())

    for i, group in enumerate(groups):
        n = len(df[df[nexposure_col] == group])

        ax.text(
            i, 0.02,
            f"n={n}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6
        )

    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()

def plot_spore_feature_distribution(df, feature):
  plt.figure(figsize = (3, 2))
  ax = sns.histplot(x = feature, data = df, binwidth = 0.1)
  ax.set_xticks(np.arange(0, df[feature].max(), .5))
  plt.xticks(fontsize = 8)
  plt.yticks(fontsize = 8)
  plt.tight_layout()


if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  data_dir = Path(config["paths"]["data_dir"])
  fig_dir = Path(config["paths"]["figures_dir"])

  df = pd.read_csv(f'{data_dir}/initial_features.csv')
  
  #* boxplot for all spores x = number exposure, y = feature init
  boxplot_feature_germinant_exposures(df, 'area_um2')
  plt.savefig(f'{fig_dir}/boxplot_area_ngerminant.pdf')
  
  #* plot distributions of initial features
  plot_spore_feature_distribution(df, 'area_um2')
  plt.savefig(f'{fig_dir}/distribution_area.pdf')


