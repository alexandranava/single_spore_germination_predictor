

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

def plot_exposure_timing_errors(df):
    plot_df = df[["exposures_until_germination", "exposure_timing_error"]].copy()

    # Number of spores in each actual exposure group
    ns = (plot_df.groupby("exposures_until_germination").size())

    # Percentage at each timing error
    counts = (plot_df.groupby(["exposures_until_germination", "exposure_timing_error"])
        .size().unstack(fill_value=0))


    error_cols = counts.columns.astype(float)

    norm = TwoSlopeNorm(
        vmin=error_cols.min(),
        vcenter=0,
        vmax=error_cols.max()
    )

    cmap = cm.get_cmap("coolwarm")

    colors = [cmap(norm(x)) for x in error_cols]

    ax = counts.plot(
        kind="bar",
        stacked=True,
        figsize=(5, 3),
        width=0.8,
        color=colors
    )

    # Add n to x-axis labels
    labels = [
        f"{int(exp)}\n(n={ns.loc[exp]})"
        for exp in counts.index
    ]

    ax.set_xticklabels(labels, rotation=0, fontsize=7)

    ax.set_xlabel("Exposures until germination", fontsize=8)
    ax.set_ylabel("Number of spores", fontsize=8)

    ax.legend(
        title="Prediction error\n(predicted − actual)",
        fontsize=6,
        title_fontsize=6,
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.yticks(fontsize=7)
    plt.tight_layout()
    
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



    ax.set_xlabel("Error (predicted - actual exposures)", fontsize=8)
    ax.set_ylabel("Number of spores", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    plt.tight_layout()

def calculate_exposure_errors_per_spore(df, label_col="label"):

    return (
        df[["exp",label_col,"exposures_until_germination","pred_exposures_until_germination","exposure_timing_error"]]
        .drop_duplicates(["exp", label_col])
        .reset_index(drop=True))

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

def violinplot_absolute_errors(df, cols = 'error_counts'):
   plt.figure(figsize = (3, 3))
   sns.violinplot(data=df[cols], 
                  inner = None, cut = 0)
   sns.boxplot(data = df[cols], 
               width = 0.3, 
               showfliers = False,
               boxprops = {'facecolor': 'None'},
               medianprops = {'color': 'black', 'linewidth': 1})
   
   plt.tight_layout()

def violinplot_cm_per_spore(df, cols = ['fd_counts', 'fg_counts']):
   plt.figure(figsize = (3, 3))
   sns.violinplot(data=df[cols], 
                  inner = None, 
                  cut = 0)
   
   sns.boxplot(data = df[cols], 
               width = 0.3, 
               showfliers = False,
               boxprops = {'facecolor': 'None'},
               medianprops = {'color': 'black', 'linewidth': 1})
   
   plt.tight_layout()

def countplot_cm_per_spore(df):
    cols = ["fg_counts", "fd_counts"]

    df_long = df[cols].melt(var_name="error_type", value_name="count")

    counts = (
        df_long.groupby(["error_type", "count"]).size()
        .div(len(df))
        .mul(100)
        .reset_index(name="percent")
    )

    plt.figure(figsize=(5, 3))
    ax = sns.barplot(data=counts, x="count", y="percent", hue="error_type")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=3)

    plt.xticks(fontsize=6)
    plt.yticks(np.arange(0, counts["percent"].max() + 5, 5), fontsize=6)
    plt.xlabel("Errors per spore", fontsize=8)
    plt.ylabel("Percent of test spores", fontsize=8)
    plt.tight_layout()

def countplot_error_per_spore(df):
    cols = ["error_counts"]

    df_long = df[cols].melt(var_name="error_type", value_name="count")

    counts = (
        df_long.groupby(["error_type", "count"]).size()
        .div(len(df))
        .mul(100)
        .reset_index(name="percent")
    )

    plt.figure(figsize=(5, 3))
    ax = sns.barplot(data=counts, x="count", y="percent", hue="error_type")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=3)

    plt.xticks(fontsize=6)
    plt.yticks(np.arange(0, counts["percent"].max() + 5, 5), fontsize=6)
    plt.xlabel("Errors per spore", fontsize=8)
    plt.ylabel("Percent of test spores", fontsize=8)
    plt.tight_layout()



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
  byexposure_fn = f'exposure_timing_errors_by_exposure_V255.pdf'
  allspores_fn = f'exposure_timing_errors_V255.pdf'

  #* read in data 
  df_test = pd.read_csv(test_pred_path)


  #* calculate error in number of exposures
  df_test = add_germ_exposures_until_germination(df_test)
  df_test = add_pred_germ_exposures_until_germination(df_test)
  df_test["exposure_timing_error"] = (df_test["pred_exposures_until_germination"] - df_test["exposures_until_germination"])
  exposure_errors = calculate_exposure_errors_per_spore(df_test)
  plot_exposure_timing_errors(exposure_errors)
  plt.savefig(figures_dir/byexposure_fn)


  plot_exposure_timing_errors_allspores(exposure_errors)
  plt.savefig(figures_dir/allspores_fn)

  #* print exposure timing error distribution for entire test set
  print(exposure_errors["exposure_timing_error"].value_counts(dropna=False).sort_index()/len(exposure_errors) * 100)

  #* median absolute, early, and late errors for entire test set
  early_errors = exposure_errors.loc[exposure_errors["exposure_timing_error"] < 0,"exposure_timing_error"]
  late_errors = exposure_errors.loc[exposure_errors["exposure_timing_error"] > 0,"exposure_timing_error"]

  print("Median early error:", early_errors.median())
  print("Median late error:", late_errors.median())
  print("Median absolute exposure error:", exposure_errors["exposure_timing_error"].abs().median())


  #* print exposure timing error distribution for groups that germinated following different exposures. 
  for exposure_number, exposure_group in exposure_errors.groupby(
    "exposures_until_germination"
  ):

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