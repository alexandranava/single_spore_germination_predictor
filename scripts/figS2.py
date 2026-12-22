import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"


def boxplot_dtht(df, feature, 
                 nexposure_col = 'exposures_until_germination'):
  df = df.copy()
  plt.figure(figsize = (4, 3))
  sns.boxplot(x = nexposure_col, y = feature, 
              data = df)
  plt.xticks(fontsize = 8)
  plt.yticks(fontsize = 8)
  plt.tight_layout()


if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  #* load dirs 
  data_dir = Path(config["paths"]["data_dir"])
  fig_dir = Path(config["paths"]["figures_dir"])

  #* input define filenames
  dthtg_csv_name = 'summary_dthtg.csv'
  dthtd_csv_name = 'summary_dthtd_pulse1.csv'
  dthtd4_csv_name = 'summary_dthtd_group4.csv'


  # #* create dataset
  df_dthtg = pd.read_csv(f'{data_dir}/{dthtg_csv_name}')
  df_dthtd_pulse1 = pd.read_csv(f'{data_dir}/{dthtd_csv_name}')
  df_dthtd_group4 = pd.read_csv(f'{data_dir}/{dthtd4_csv_name}')

  df_dthtg, df_dthtd_group4, df_dthtd_pulse1 = [
    df[df["exposures_until_germination"] <= 4].copy()
    for df in [df_dthtg, df_dthtd_group4, df_dthtd_pulse1]]
  
  #* create boxplot for delta tht following germination
  boxplot_dtht(df_dthtg, 'dtht_g')
  plt.savefig(f'{fig_dir}/figS2d.pdf')
  plt.close()


  #* create boxplot for delta tht at pulse 1
  boxplot_dtht(df_dthtd_pulse1, 'dtht_d')
  plt.savefig(f'{fig_dir}/figS2b.pdf')
  plt.close()

  #* create boxplot for delta tht between exposures for group 4
  boxplot_dtht(df_dthtd_group4, 'dtht_d',nexposure_col = 'germinant_pulse_index')
  plt.savefig(f'{fig_dir}/figS2c.pdf')

