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


if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  #* read in directories 
  figures_dir = Path(config["paths"]["figures_dir"])
  data_dir = Path(config["paths"]["data_dir"])

  #* input paths: 
  df = data_dir/f'summary_dthtg.csv'

  #* output_paths:
  output_path = figures_dir/f'fig1d.pdf'

  #* read in df 
  df = pd.read_csv(df)
  print(df['exp'].unique())
  print(df[['exp', 'label']].drop_duplicates().shape[0])  
  sns.countplot(data = df, x = 'exposures_until_germination')
  plt.savefig(output_path)