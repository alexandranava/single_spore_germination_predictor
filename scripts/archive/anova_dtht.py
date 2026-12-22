import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import f_oneway
from pathlib import Path
import yaml
from scipy.signal import savgol_filter


def anova_analysis(df, x, group_col):
  groups = [g[x].values for _, g in df.groupby(group_col)]
  F, pval = f_oneway(*groups)
  print("F =", F, "p-value =", pval)
  tukey = pairwise_tukeyhsd(
      endog=df[x],
      groups=df[group_col],
      alpha=0.05
   )
  print(tukey)
  print("p-values:")
  for p in tukey.pvalues:
    print(f"{p:.5e}")


if __name__ == '__main__':
  
  #* read directories
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)
  data_dir = Path(config["paths"]["data_dir"])

  #* define output filenames
  dthtg_path = data_dir/'summary_dthtg.csv'
  dthtd_pulse1_path = data_dir/'summary_dthtd_pulse1.csv'
  dthtd_g4_path = data_dir/'summary_dthtd_group4.csv'


  ### DTHT_G ======
  print(f'=======================================================================')
  print(f'results on tht change following germination')
  print(f'=======================================================================')

  dtht_g = pd.read_csv(dthtg_path)
  n_spores = dtht_g[["exp", "label"]].drop_duplicates().shape[0]
  print(f"Total number of spores: {n_spores}")
  spores_per_exp = dtht_g.groupby("exp")["label"].nunique()
  print("\nNumber of spores per experiment:")
  print(spores_per_exp)
  print(f'\n anova results:')
  anova_analysis(dtht_g, 'dtht_g', 'exposures_until_germination')

  ### DTHT_D ===== FOR PULSE 1 
  print(f'\n=======================================================================')
  print(f'results on tht change following first germinant pulse')
  print(f'=======================================================================')

  dtht_d_pulse1 = pd.read_csv(dthtd_pulse1_path)
  n_spores = dtht_d_pulse1[["exp", "label"]].drop_duplicates().shape[0]
  print(f"Total number of spores: {n_spores}")
  spores_per_exp = dtht_d_pulse1.groupby("exp")["label"].nunique()
  print("\nNumber of spores per experiment:")
  print(spores_per_exp)
  print(f'\n anova results:')
  anova_analysis(dtht_d_pulse1, 'dtht_d', 'exposures_until_germination')

  ###DTHT_D ====== for all pulses from group 4
  print(f'\n=======================================================================')
  print(f'results on tht change following pulses for group 4')
  print(f'=======================================================================')
  dtht_d_group4 = pd.read_csv(dthtd_g4_path)
  n_spores = dtht_d_group4[["exp", "label"]].drop_duplicates().shape[0]
  print(f"Total number of spores: {n_spores}")
  spores_per_exp = dtht_d_group4.groupby("exp")["label"].nunique()
  print("\nNumber of spores per experiment:")
  print(spores_per_exp)
  print(f'\n anova results:')
  anova_analysis(dtht_d_group4, 'dtht_d', 'germinant_pulse_index')
