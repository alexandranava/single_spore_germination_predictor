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

