
from write_predictions import *
import random
import yaml
from pathlib import Path
def load_minmax_scaler(path):
    scaler_df = (
        pd.read_csv(path)
        .set_index("feature"))
    mins = scaler_df["min"]
    maxs = scaler_df["max"]
    return mins, maxs

def parse_features(x):
    if pd.isna(x):
        return []
    return str(x).split('; ')

def update_derived_tht_features(
    spore_ar,
    target_idx,
    mins,
    maxs,
    window=5
):

    tht_min = mins["tht"]
    tht_max = maxs["tht"]
    tht_range = tht_max - tht_min

    pred_norm_tht = spore_ar.loc[target_idx, "norm_tht"]

    pred_tht = (
        pred_norm_tht * tht_range
        + tht_min
    )

    # Replace true future raw ThT too
    spore_ar.loc[target_idx, "tht"] = pred_tht

    # ---------------------------------------
    # 2. Recalculate raw rolling ThT
    # ---------------------------------------

    start_idx = max(0, target_idx - window + 1)

    rolling_tht = (
        spore_ar.loc[
            start_idx:target_idx,
            "tht"
        ].mean()
    )

    spore_ar.loc[
        target_idx,
        "rolling_tht"
    ] = rolling_tht

    # ---------------------------------------
    # 3. Normalize rolling ThT using its
    #    OWN training-set scaler
    # ---------------------------------------

    rolling_min = mins["rolling_tht"]
    rolling_max = maxs["rolling_tht"]

    spore_ar.loc[
        target_idx,
        "norm_rolling_tht"
    ] = (
        (rolling_tht - rolling_min)
        / (rolling_max - rolling_min)
    )


    start_idx = max(0, target_idx - window)

    tht_values = spore_ar.loc[
        start_idx:target_idx,
        "tht"
    ]

    diffs = tht_values.diff().dropna()

    if len(diffs) == 0:
        dtht_dt = 0
    else:
        dtht_dt = diffs.tail(window).mean()

    spore_ar.loc[target_idx, "dtht_dt"] = dtht_dt

    deriv_min, deriv_max = mins["dtht_dt"], maxs["dtht_dt"]

    spore_ar.loc[target_idx, "norm_dtht_dt"] = ((dtht_dt - deriv_min) / (deriv_max - deriv_min))

    return spore_ar

def df_predictions_autoregressive(
    df,
    model,
    input_fts,
    more_input_fts,
    static_fts,
    context_fts,
    window_size,
    track_column,
    mins,
    maxs,
    stride=1,
    time_col='t',
    derived_window=5
):

    num_spores = (
        df[['exp', track_column]]
        .drop_duplicates()
        .shape[0]
    )

    print(
        f'writing autoregressive predictions '
        f'for {num_spores} spores with initial window {window_size} ...'
    )

    temporal_fts = input_fts + more_input_fts

    predictions = []


    for (exp, track_id), spore_df in df.groupby(
        ['exp', track_column]
    ):

        spore_df = (
            spore_df
            .sort_values(time_col)
            .reset_index(drop=True)
            .copy()
        )


        # This dataframe will progressively contain
        # simulated ThT values.
        spore_ar = spore_df.copy()


        # --------------------------------------------------
        # Autoregressive rollout
        # --------------------------------------------------

        for idx in range(
            0,
            len(spore_df) - window_size,
            stride
        ):

            target_idx = idx + window_size


            # --------------------------------------------------
            # Temporal input
            #
            # First window = fully observed
            # Later windows increasingly contain predictions.
            # --------------------------------------------------

            window = spore_ar.iloc[
                idx:idx + window_size
            ]

            X_temporal = (
                window[temporal_fts]
                .values[np.newaxis, ...]
            )


            # --------------------------------------------------
            # Static features
            # --------------------------------------------------

            static_values = (
                spore_df[static_fts]
                .iloc[0]
                .values
            )


            # --------------------------------------------------
            # Context
            #
            # norm_next_germinant is known from the
            # experimental pulse schedule.
            # --------------------------------------------------

            context_values = (
                spore_df[context_fts]
                .iloc[target_idx - 1]
                .values
            )

            X_static = np.concatenate(
                [
                    static_values,
                    context_values
                ]
            )[np.newaxis, ...]


            # --------------------------------------------------
            # Predict next frame
            # --------------------------------------------------

            y_pred = model.predict(
                [X_temporal, X_static],
                verbose=0
            ).flatten()


            # V407:
            #
            # y_pred[0]  = predicted norm_tht
            # y_pred[-1] = germination probability
            #
            # This keeps your existing generic structure.
            pred_feature_values = (
                y_pred[:len(input_fts)]
            )

            germ_prob = y_pred[-1]

            pred_time = (
                spore_df
                .iloc[target_idx][time_col]
            )


            row_data = {
                'exp': exp,
                track_column: track_id,
                time_col: pred_time,
                'pred_germination_prob': germ_prob
            }


            # --------------------------------------------------
            # Insert predicted norm_tht
            # --------------------------------------------------

            for ft, pred_val in zip(
                input_fts,
                pred_feature_values
            ):

                row_data[f'pred_{ft}'] = pred_val

                # Replace true future norm_tht
                # with the model prediction
                spore_ar.loc[
                    target_idx,
                    ft
                ] = pred_val


            # --------------------------------------------------
            # Recalculate ThT-derived model inputs
            #
            # These now depend ONLY on the simulated
            # norm_tht trajectory.
            # --------------------------------------------------

            spore_ar = update_derived_tht_features(
            spore_ar,
            target_idx,
            mins=mins,
            maxs=maxs,
            window=derived_window
        )


            predictions.append(row_data)


    # --------------------------------------------------
    # Convert predictions back to dataframe
    # --------------------------------------------------

    df_predictions = pd.DataFrame(predictions)

    return df.merge(
        df_predictions,
        on=[
            'exp',
            track_column,
            time_col
        ],
        how='left'
    )


if __name__ == "__main__":

  random.seed(42)
  np.random.seed(42)
  tf.random.set_seed(42)
  
  #* load directories
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

  data_dir = Path(config["paths"]["data_dir"])
  results_dir = Path(config["paths"]["results_dir"])

  #* full paths 
  temporal_scaler_path = data_dir/'norm_temporal_scalers.csv'
  test_data_path = data_dir/'test.csv'
  model_path = results_dir/'model_V255.keras'
  test_sim_preds_path = results_dir/'test_preds_sim.csv''

  #* load model parameters
  window = 5
  pos_weight, neg_weight = 1, 1
  n_dim, dropout, lr = 32, 0.2, 1e-5

  predictive_features = ['norm_tht']
  more_predictive_features = ['norm_germinant', 'norm_rolling_tht', 'norm_dtht_dt']
  static_features = ['norm_tht_t0', 'norm_area_um2_t0', 'norm_minor_um_t0']
  context_features = ['norm_next_germinant']
  track_column = 'label'

  #* load model and test data and scalers
  mins, maxs = load_minmax_scaler(temporal_scaler_path)
  model = load_trained_model(model_path, pos_weight = pos_weight, neg_weight = neg_weight)
  df_test = pd.read_csv(test_data_path)
  df_test = df_test[df_test['t'] < 120]

  #* run predictions on test data using autoregressive rollout
  df_sim_preds = df_predictions_autoregressive(
    df_test, model,
    input_fts=predictive_features,
    more_input_fts=more_predictive_features,
    static_fts=static_features,
    context_fts=context_features,
    window_size=5, track_column='label',
    mins=mins, maxs=maxs, stride=1
  )
  df_sim_preds.to_csv(test_sim_preds_path, index=False)