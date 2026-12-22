import tensorflow
import logging
tensorflow.get_logger().setLevel(logging.ERROR)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math 
import random
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import * 
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import RootMeanSquaredError
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from keras.saving import register_keras_serializable
import random

'''df to numpy function'''
def df_to_X_y(df, features, more_features, static_features, context_features,
              window_size, buffer_frame, track_column, time_col='t'):

    X_temporal, X_static, y = [], [], []

    temporal_features = features + more_features
    output_features = features + ["germination"]

    for _, spore in df.groupby(['exp', track_column]):
        spore = spore.sort_values(time_col).reset_index(drop=True)

        max_i = len(spore) - window_size - buffer_frame
        if max_i <= 0:
            continue

        for i in range(max_i):
            target_idx = i + window_size + buffer_frame

            X_temporal.append(
                spore[temporal_features].iloc[i:i + window_size].values
            )

            static_values = spore[static_features].iloc[0].values
            context_values = spore[context_features].iloc[target_idx - 1].values

            X_static.append(
                np.concatenate([static_values, context_values])
            )

            y.append(
                spore[output_features].iloc[target_idx].values
            )

    return np.array(X_temporal), np.array(X_static), np.array(y)
'''model functions'''
@register_keras_serializable()
def make_objective_function(pos_weight=1.0, neg_weight=1.0, alpha=1, beta=1):

    def objective_function(y_true, y_pred):
        y_true_feat = y_true[:, :-1]
        y_pred_feat = y_pred[:, :-1]

        y_true_germ = y_true[:, -1]
        y_pred_germ = y_pred[:, -1]

        germ_loss = (
            -pos_weight * y_true_germ
            * tf.math.log(y_pred_germ + 1e-7)

            -neg_weight * (1 - y_true_germ)
            * tf.math.log(1 - y_pred_germ + 1e-7)
        )

        germ_loss = tf.reduce_mean(germ_loss)

        feature_mse = tf.reduce_mean(
            tf.square(y_true_feat - y_pred_feat)
        )
        feature_rmse = tf.sqrt(feature_mse)

        return alpha * germ_loss + beta * feature_rmse

    return objective_function

@register_keras_serializable()
def mae_feature(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true[:, :-1] - y_pred[:, :-1]))
@register_keras_serializable()
def mae_germination(y_true, y_pred):
    y_true_bin = y_true[:, -1]
    y_pred_bin = tf.cast(y_pred[:, -1] > 0.5, tf.float32)
    return tf.reduce_mean(tf.abs(y_true_bin - y_pred_bin))
@register_keras_serializable()
def germination_loss(y_true, y_pred):
    y_true_germ = y_true[:, -1]
    y_pred_germ = y_pred[:, -1]
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true_germ, y_pred_germ))
@register_keras_serializable()
def feature_rmse(y_true, y_pred):
    y_true_feat = y_true[:, :-1]
    y_pred_feat = y_pred[:, :-1]
    mse = tf.reduce_mean(tf.square(y_true_feat - y_pred_feat))
    return tf.sqrt(mse)


'''model training'''
def train_predict(
    X_train_t, X_train_s, y_train,
    X_val_t, X_val_s, y_val,
    window_size,
    predictive_features,
    more_predictive_features,
    static_features,
    context_features,
    cp, n_dim, dropout, early_stop,
    LR=0.00001,
    pos_weight=1.0,
    neg_weight=1.0
    ):

    max_epochs = 500

    temporal_input = Input(
        shape=(window_size, len(predictive_features) + len(more_predictive_features)),
        name="temporal_input"
    )

    static_input = Input(
        shape=(len(static_features) + len(context_features),),
        name="static_input"
    )


    s = Dense(n_dim, activation='tanh')(static_input)
    h0 = Dense(n_dim, activation='tanh')(s)
    c0 = Dense(n_dim, activation='tanh')(s)

    x = LSTM(n_dim)(
        temporal_input,
        initial_state=[h0, c0]
    )

    x = Dropout(dropout)(x)
    x = Concatenate()([x, s])
    x = Dense(n_dim, activation='relu')(x)

    germ_output = Dense(1, activation='sigmoid', name='germ_output')(x)

    if predictive_features:
        feature_output = Dense(
            len(predictive_features),
            activation='linear',
            name='features'
        )(x)

        pred_output = Concatenate(name='pred_output')(
            [feature_output, germ_output]
        )

        loss = make_objective_function(
            pos_weight=pos_weight,
            neg_weight=neg_weight
        )
        metrics = [germination_loss, feature_rmse]

    else:
        pred_output = germ_output
        loss = "binary_crossentropy"
        metrics = [germination_loss]

    model = Model(
        inputs=[temporal_input, static_input],
        outputs=pred_output
    )

    model.compile(
        loss=loss,
        optimizer=Adam(learning_rate=LR),
        metrics=metrics
    )

    history = model.fit(
        [X_train_t, X_train_s],
        y_train,
        validation_data=([X_val_t, X_val_s], y_val),
        epochs=max_epochs,
        callbacks=[early_stop, cp],
        verbose=0,
        batch_size=32
    )

    return model, history


def plot_training_history(history, save_path=None):
    hist = history.history

    plt.figure(figsize=(4, 3))

    # Germination loss
    #plt.subplot(1, 2, 1)
    plt.plot(hist['germination_loss'], label='Train Germination Loss', color= "tab:green", alpha = 0.5, linewidth = 3)
    plt.plot(hist['val_germination_loss'], label='Val Germination Loss', color= "tab:green", alpha = 1.0, linewidth =3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Germination Loss Over Epochs')
    plt.legend()

    # Feature RMSE
    #plt.subplot(1, 2, 2)
    if "feature_rmse" in hist:
        plt.plot(hist["feature_rmse"], label="Train Feature RMSE", color="tab:purple", alpha=0.5, linewidth=3)
        plt.plot(hist["val_feature_rmse"], label="Val Feature RMSE", color="tab:purple", alpha=1, linewidth=3)

    # total loss
    #plt.subplot(1, 2, 2)
    plt.plot(hist['loss'], label='Train loss', color = "tab:blue", alpha = 0.5, linewidth =3)
    plt.plot(hist['val_loss'], label='Val loss', color = "tab:blue", alpha = 1, linewidth =3)
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()

def add_pred_germ_binary(df, threshold,
                         prob_col="pred_germination_prob",
                         pred_col="pred_germination"):
  df[pred_col] = (df[prob_col] >= threshold).astype(int)
  return df

def train_model(model_version_number, 
                predictive_features, more_predictive_features, 
                static_features, context_features,
                X_train_t, X_train_s, y_train,
                X_val_t, X_val_s, y_val,
                init_model_dir, n_dim, dropout, window_size, num_models = 5,
                target_loss = 'val_germination_loss', early_stop=None, LR=0.00001, pos_weight = 1, neg_weight = 1):
      print(f"training model...")
      histories = []
      val_losses = []
      val_germ_losses = []
      val_feature_losses = []
      best_epochs = []

      for model_idx in range(num_models):

          #print(f"Training model {model_idx + 1}/{num_models}...", end='\n')
          checkpoint_path = f"{init_model_dir}/model_V{model_version_number}_i{model_idx}.keras"
          cp = ModelCheckpoint(checkpoint_path, monitor = target_loss, save_best_only=True, mode='min')

          model, history = train_predict(
                X_train_t, X_train_s, y_train,
                X_val_t, X_val_s, y_val,
                window_size,
                predictive_features,
                more_predictive_features,
                static_features,
                context_features,
                cp, n_dim, dropout,
                early_stop, LR,
                pos_weight,
                neg_weight
            )

          histories.append(history)

          best_epoch = int(np.argmin(history.history[target_loss]))
          val_loss = history.history["val_loss"][best_epoch]
          val_germ_loss = history.history["val_germination_loss"][best_epoch]
          val_feature_loss = (
                history.history["val_feature_rmse"][best_epoch]
                if predictive_features
                else np.nan
            )


          val_losses.append(val_loss)
          val_germ_losses.append(val_germ_loss)
          val_feature_losses.append(val_feature_loss)
          best_epochs.append(best_epoch)

          pd.DataFrame(history.history).to_csv(
              f"{init_model_dir}/history_V{model_version_number}_i{model_idx}.csv",
              index=False,
          )
          print(f'model i{model_idx} had val_loss = {val_loss}, germ_loss = {val_germ_loss}, feature_loss = {val_feature_loss}')
          

      run_metrics = pd.DataFrame({
      "model_idx": range(num_models),
      "best_epoch": np.array(best_epochs) + 1,
      "val_loss": val_losses,
      "val_germination_loss": val_germ_losses,
      "val_feature_rmse": val_feature_losses,
      })

      run_metrics.to_csv(
          f"{init_model_dir}/initializations_V{model_version_number}.csv",
          index=False,
      )

      return 
def load_trained_model(model_path, pos_weight=1.0, neg_weight=1.0):

    loss = make_objective_function(
        pos_weight=pos_weight,
        neg_weight=neg_weight
    )

    model = load_model(
        model_path,
        compile = False,
        custom_objects={
            "objective_function": loss,
            "mae_feature": mae_feature,
            "mae_germination": mae_germination,
            "germination_loss": germination_loss,
            "feature_rmse": feature_rmse
        }
    )

    return model
def df_predictions(df, model, input_fts, more_input_fts,
                   static_fts, context_fts,
                   window_size, buffer_frame, track_column,
                   stride=1, prob=0.5, time_col='t'):

    print('writing predictions...')

    output_columns = [f'pred_{ft}' for ft in input_fts] + ['pred_germination_prob']
    temporal_fts = input_fts + more_input_fts
    predictions = []

    for (exp, track_id), spore_df in df.groupby(['exp', track_column]):
        spore_df = spore_df.sort_values(time_col).reset_index(drop=True)

        for idx in range(0, len(spore_df) - window_size - buffer_frame, stride):

            window = spore_df.iloc[idx:idx + window_size]
            target_idx = idx + window_size + buffer_frame

            X_temporal = window[temporal_fts].values[np.newaxis, ...]

            static_values = spore_df[static_fts].iloc[0].values
            context_values = spore_df[context_fts].iloc[target_idx - 1].values

            X_static = np.concatenate(
                [static_values, context_values]
            )[np.newaxis, ...]

            y_pred = model.predict(
                [X_temporal, X_static],
                verbose=0
            ).flatten()

            pred_frame_idx = spore_df.iloc[
                idx + window_size + buffer_frame
            ][time_col]

            row_data = {
                'exp': exp,
                track_column: track_id,
                time_col: pred_frame_idx
            }

            row_data.update({
                pred_column: pred_val
                for pred_column, pred_val in zip(output_columns, y_pred)
            })

            predictions.append(row_data)

    df_predictions = pd.DataFrame(predictions)

    return df.merge(
        df_predictions,
        on=['exp', track_column, time_col],
        how='left'
    )

