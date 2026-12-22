import pandas as pd
import numpy as np
from LSTM import *
import random
import yaml
from pathlib import Path

def add_selfcorrected_germination(
    df,
    pred_col="pred_germination",
    track_col="label"
):
    df = df.sort_values(["exp", track_col, "t"]).copy()

    df["pred_germination"] = (
        df.groupby(["exp", track_col])[pred_col]
          .transform(lambda x: x.iloc[::-1].cummin().iloc[::-1])
          .astype(int)
    )

    df["pred_germination_idx"] = (
        df["t"]
        .where(df["pred_germination"] == 1)
        .groupby([df["exp"], df["label"]])
        .transform("min")
    )

    return df

def add_pred_germination_errors(
    df,
    true_col="germination",
    pred_col="pred_germination"
):
    df = df.copy()

    df["pred_germ_error"] = df[pred_col] - df[true_col]

    df["pred_germ_error_binary"] = df["pred_germ_error"].ne(0).astype(int)

    df["fg"] = df["pred_germ_error"].eq(1)
    df["fd"] = df["pred_germ_error"].eq(-1)
    df["correct"] = df["pred_germ_error"].eq(0)

    return df


def add_pred_germ_binary(df, threshold,
                         prob_col='pred_germination_prob',
                         pred_col='pred_germination'):

  df = df.copy()
  df[pred_col] = (df[prob_col] >= threshold).astype(int)

  return df

if __name__ == "__main__":
  random.seed(42)
  np.random.seed(42)
  tf.random.set_seed(42)
  
  #* load directories
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)
  fig_dir = Path(config["paths"]["figures_dir"])
  data_dir = Path(config["paths"]["data_dir"])
  results_dir= Path(config["paths"]["results_dir"])

  #* define input/output paths
  model_input_path = f"{results_dir}/model_V255.keras"
  predictions_output_path = f"{results_dir}/test_preds_V255.csv"
  prediction_selfcorrected_output_path = f"{results_dir}/test_preds_sc_V255.csv"

  #* model parameters
  window, n_dim, lr = 5, 32, 1e-5
  pos_weight, neg_weight = 1, 1
  dropout = 0.2
  predictive_features = ['norm_tht']
  more_predictive_features = ['norm_germinant', 'norm_rolling_tht', 'norm_dtht_dt']
  static_features = ['norm_tht_t0', 'norm_area_um2_t0', 'norm_minor_um_t0']
  context_features = ['norm_next_germinant']
  track_column = 'label'

  #* load data and model 
  df_test = pd.read_csv(data_dir / f"test.csv")
  df_test = df_test[df_test['t'] < 120]
  model = load_trained_model(model_input_path, pos_weight = pos_weight, neg_weight = neg_weight)

  # #* predictions on test set
  print(f'predicting on test data...')
  df_test = df_predictions(
      df_test, model,
      predictive_features, more_predictive_features, static_features, context_features,
      window, 0, track_column)
  df_test = add_pred_germ_binary(df_test, 0.5)
  df_test = add_pred_germination_errors(df_test)
  df_test.to_csv(predictions_output_path, index=False)
  print(f'saved predictions to {predictions_output_path}...')


  #* write predictions with self corrections 
  df_test_sc = add_selfcorrected_germination(df_test)
  df_test_sc = add_pred_germination_errors(df_test_sc)
  df_test_sc.to_csv(prediction_selfcorrected_output_path)
  print(f'saved predictions (sc) to {prediction_selfcorrected_output_path}...')