import pandas as pd
import numpy as np
from LSTM import *
import random
import yaml
from pathlib import Path
import tensorflow as tf 


if __name__ == "__main__":

  random.seed(42)
  np.random.seed(42)
  tf.random.set_seed(42)
  
  #* load directories
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)
  results_dir = Path(config["paths"]["results_dir"])
  data_dir = Path(config["paths"]["data_dir"])

  #* define output paths
  MODEL_SAVE_PATH = f"{results_dir}/model_V255.keras"
  TEST_PREDICTIONS_SAVE_PATH = f"{results_dir}/test_preds_V255.csv"
  TEST_DATA_PATH = data_dir / f"test.csv"


  predictive_features = ['norm_tht']
  more_predictive_features = ['norm_germinant', 'norm_rolling_tht', 'norm_dtht_dt']
  static_features = ['norm_tht_t0', 'norm_area_um2_t0', 'norm_minor_um_t0']
  context_features = ['norm_next_germinant']
  track_column = 'label'


  #* load data 
  df_test = pd.read_csv(TEST_DATA_PATH)
  df_test = df_test[df_test['t'] < 120]

  #* load model
  model = load_trained_model(MODEL_SAVE_PATH, pos_weight = 1, neg_weight = 1)

 #* predictions on test set
  df_test = df_predictions(
      df_test, model,
      predictive_features, more_predictive_features, static_features, context_features,
      5, 0, track_column)
  df_test = add_pred_germ_binary(df_test.copy(), 0.5)
  df_test.to_csv(TEST_PREDICTIONS_SAVE_PATH, index=False)
