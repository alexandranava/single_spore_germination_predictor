import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
def add_error_metrics(df, true_germ_col = 'germination', pred_germ_col = 'pred_germination',
                      label_col = 'label', time_col = 't'):
   df = df.sort_values(['exp', label_col, time_col]).copy()
   df['pred_germ_error'] = df[pred_germ_col] - df[true_germ_col] # 1: FG, -1: FD
   df["pred_germ_error_binary"] = df["pred_germ_error"].ne(0).astype(int)
   df["fg"] = df["pred_germ_error"].eq(1)
   df["fd"] = df["pred_germ_error"].eq(-1)
   return df
   

def classic_metrics(df, true_germ_col = 'germination', pred_germ_col = 'pred_germination'):
  df = df[[true_germ_col, pred_germ_col]].copy().dropna()
  y_true = df[true_germ_col].to_numpy()
  y_pred = df[pred_germ_col].to_numpy()
  # Compute metrics
  accuracy = accuracy_score(y_true, y_pred)
  precision = precision_score(y_true, y_pred)
  recall = recall_score(y_true, y_pred)
  f1 = f1_score(y_true, y_pred)
  cm = confusion_matrix(y_true, y_pred)
  tn, fp, fn, tp = cm.ravel()
  print(f"Accuracy: {accuracy:.3f}")
  print(f"Precision: {precision:.3f}")
  print(f"Recall: {recall:.3f}")
  print(f"F1: {f1:.3f}")
  print("Confusion Matrix:")
  print(f"[[TN: {tn}, FP: {fp}]\n [FN: {fn}, TP: {tp}]]")


def plot_precision_recall(df, true_col = 'germination', pred_prob_col = 'pred_germination_prob'):
   df = df[[true_col, pred_prob_col]].copy().dropna()
   y_true = df[true_col].to_numpy()
   y_prob = df[pred_prob_col].to_numpy()

   precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

   fig = plt.figure(figsize = (3, 2))
   sns.lineplot(x = recall, y = precision, color = 'tab:blue', linewidth = 1)
   baseline = y_true.mean()

   plt.step(recall, precision, where="post",
          color="tab:blue", linewidth=2)

   plt.axhline(
   baseline,
   linestyle="--",
   linewidth=0.8,
   color="grey",
   label=f"Baseline = {baseline:.2f}"
  )
   plt.xticks(fontsize = 8)
   plt.yticks(fontsize = 8)
   plt.xlim(-.01, 1.1)
   plt.ylim(-.01, 1.1)
   plt.xlabel('recall', fontsize = 8)
   plt.ylabel('precision', fontsize = 8)
   plt.legend(fontsize = 8)
   plt.tight_layout()


if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  #* read in directories 
  results_dir = Path(config["paths"]["results_dir"])
  figures_dir = Path(config["paths"]["figures_dir"])

  #* input paths: 
  test_pred_path = results_dir/f'test_preds_V255.csv'

  #* output paths: 
  recall_precision_curve_path = figures_dir/f'recall_precision_curve_V255.pdf'


  #* load data 
  df_test = pd.read_csv(test_pred_path)

  #* precision recall 
  plot_precision_recall(df_test)
  plt.savefig(recall_precision_curve_path)

  #* classic 
  df_test = add_error_metrics(df_test)
  classic_metrics(df_test)


  spore_errors = (
      df_test.groupby(["exp", "label"])
      .agg(fg_count=("fg", "sum"), fd_count=("fd", "sum")).reset_index())

  print(f"Mean FG per spore: {spore_errors['fg_count'].mean():.3f}")
  print(f"Mean FD per spore: {spore_errors['fd_count'].mean():.3f}")