import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from write_predictions import *
import random
import yaml
from pathlib import Path

def keep_until_germination(df, frames_after_germination=5):

    df = df.sort_values(['exp', 'label', 't']).copy()

    # Frame of first germination for each spore
    first_germ_t = (
        df[df['germination'].eq(1)]
        .groupby(['exp', 'label'])['t']
        .min()
        .rename('first_germ_t')
    )

    df = df.join(first_germ_t, on=['exp', 'label'])

    # Keep dormant frames + germination frame + N frames after
    keep = (df['first_germ_t'].isna() |(df['t'] <= df['first_germ_t'] + frames_after_germination))

    return df[keep].drop(columns='first_germ_t').copy()

def compute_rmse(df, lookback, true_col = 'norm_tht', pred_col = 'pred_norm_tht'):

    df = keep_until_germination(df)

    regression_df = df[df['t'] >= lookback]
    rmse = np.sqrt(np.mean((regression_df[true_col] - regression_df[pred_col])**2))
    return rmse

def compute_correlation(df, lookback, true_col = 'norm_tht', pred_col = 'pred_norm_tht'):
    
    df = keep_until_germination(df)
    regression_df = df[df['t'] >= lookback]
    correlation = regression_df[true_col].corr(regression_df[pred_col])
    return correlation

def compute_metrics_per_spore(df, lookback, true_col='norm_tht', pred_col='pred_norm_tht'):
    
    df = keep_until_germination(df)
    df = df[df['t'] >= lookback]

    results = []

    for (exp, label), spore in df.groupby(['exp', 'label']):

        rmse = np.sqrt(
            np.mean((spore[true_col] - spore[pred_col])**2)
        )

        correlation = spore[true_col].corr(spore[pred_col])

        results.append({
            'exp': exp,
            'label': label,
            'rmse': rmse,
            'correlation': correlation
        })

    return pd.DataFrame(results)
def plot_example_trajectories(df, num_examples = 10, true_col = 'norm_tht', pred_col = 'pred_norm_tht'):
    example_spores = df['label'].unique()[:num_examples]
    example_df = df[df['label'].isin(example_spores)]
    
    germinant_hours = df[df['germinant'] != 0]['hour'].values

    for example_spore in example_spores:
        spore_df = example_df[example_df['label'] == example_spore]
        plt.figure(figsize=(3, 2))
        sns.lineplot(data=spore_df, x='hour', y=true_col, color = 'tab:blue', label = 'True',
                     linewidth = 2)
        sns.lineplot(data=spore_df, x='hour', y=pred_col, color = 'tab:orange', label = 'Simulated',
                     linewidth = 2)

        for germ_hour in germinant_hours:
            plt.axvline(x=germ_hour, color='lightgrey', linestyle='--', alpha=0.5)
        plt.xlabel('Hour')
        plt.ylabel('ThT (Norm)')
        plt.title(f'Spore {example_spore}')
        plt.legend(fontsize = 8)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

  random.seed(42)
  np.random.seed(42)
  tf.random.set_seed(42)
  
  #* load directories
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  results_dir = Path(config["paths"]["results_dir"])

  #* full paths 
  test_sim_preds_path = results_dir/'test_preds_sim.csv'

  #* load model and test data
  df_test_sims = pd.read_csv(test_sim_preds_path)
  df_test_sims = df_test_sims[df_test_sims['t'] < 120]
  df_test_sims['hour'] = df_test_sims['minute'] / 60
  plot_example_trajectories(df_test_sims)

  print('RMSE on test set:', compute_rmse(df_test_sims, lookback = 5))
  print('r on test set:', compute_correlation(df_test_sims, lookback = 5))

  metrics = compute_metrics_per_spore(df_test_sims, lookback=5)

  print("\nRMSE quartiles:")
  print(metrics['rmse'].quantile([0.25, 0.5, 0.75]))
  print('rmse min:', metrics['rmse'].min())
  print('rmse max:',metrics['rmse'].max())

  print("\nCorrelation quartiles:")
  print(metrics['correlation'].quantile([0.25, 0.5, 0.75]))
  print('corr min:' , metrics['correlation'].min())
  print('corr max:' ,metrics['correlation'].max())