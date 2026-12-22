import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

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

def print_error_summary(df, col, title):
    values = df[col]

    print(f"\n{'=' * 50}")
    print(f"{title.upper()}")
    print(f"{'=' * 50}")

    print(f"N spores:           {len(values)}")
    print(f"Median error:       {values.median():.1f}")
    print(f"Mean error:         {values.mean():.2f}")
    print(f"IQR:                {values.quantile(0.25):.1f}–{values.quantile(0.75):.1f}")

    print("\nError distribution")
    print("-" * 50)

    for n_errors in [0, 1, 2]:
        pct_exact = (values == n_errors).mean() * 100
        pct_cumulative = (values <= n_errors).mean() * 100

        print(
            f"{n_errors} errors | "
            f"exact: {pct_exact:5.1f}% | "
            f"within {n_errors}: {pct_cumulative:5.1f}%"
        )

##==================================================
if __name__ == '__main__':
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  model_number = 255 #config["model"]["model_number"]


  #* read in directories 
  results_dir = Path(config["paths"]["results_dir"])

  #* input paths: 
  test_pred_path = results_dir/f'test_preds_sc_V255.csv'

  #* load dfs
  df_test = pd.read_csv(test_pred_path)

  cm_per_spore_temporal_threshold = calculate_errors_per_spore(df_test)
  print_error_summary(
    cm_per_spore_temporal_threshold,
    "error_counts",
    "Absolute Errors"
)

  print_error_summary(
    cm_per_spore_temporal_threshold,
    "fd_counts",
    "False Dormant Errors"
)

  print_error_summary(
    cm_per_spore_temporal_threshold,
    "fg_counts",
    "False Germinated Errors"
)