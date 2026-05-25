import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

def plot_styling(data_path):
  if "train_data_CFP" in data_path: 
    hue_order = [
            "10mM Pulses #1",
            "10mM Pulses #2",
            "10mM Pulses #3",
            "0.01mM Cont. #1",
            "0.01mM Cont. #2"]
            #tht
    exp_colors = {
            "0.01mM Cont. #1":"#2ca02c",
            "0.01mM Cont. #2":"#ff7f0e",
            "10mM Pulses #1":"#80afd6",
            "10mM Pulses #2":"#3c809b",
            "10mM Pulses #3":"#5b98ca"
            }
  if "train_data_ThT" in data_path:

        hue_order = ["10mM Pulses #1",
            "10mM Pulses #2",
            "10mM Pulses #3",
            "10mM Pulses #4",
            "10mM Pulses #5",
            "10mM Pulses #6",
            "10mM Pulses #7",
            "1mM Pulses #1",
            "0.1mM Pulses #1"
            ]
        exp_colors = {

                "1mM Pulses #1": "#ff7f0e",
                "0.1mM Pulses #1": "tab:purple",
                "10mM Pulses #1": "#80afd6",
                "10mM Pulses #2": "#3c809b",
                "10mM Pulses #3": "#5b98ca",
                "10mM Pulses #4": "#069AF3",
                "10mM Pulses #5": "#176ec2",
                "10mM Pulses #6": "#0343DF",
                "10mM Pulses #7": "#7BC8F6",
                }
        
  if "CFP-mCHE" in data_path:
    hue_order = ["10mM Pulses #1",
                "10mM Pulses #2",
                "10mM Pulses #3"]
    exp_colors = {
                "10mM Pulses #3": "#80afd6",
                "10mM Pulses #1": "#2ca02c",
                "10mM Pulses #2": "#ff7f0e"
                }
  return exp_colors, hue_order

def count_spores(df, track_col):
      return df.groupby("Exp_Label")[track_col].nunique(), df[track_col].nunique()


def germination_histogram(df, track_col, exp_colors, hue_order = None, exposures=None, bins=10, title="Germination Index Distribution", xlim_max=289 * 5):
    df["time"] = df["Frame"]  * 5
    df["germination_idx_minutes"] = df["Germination_Index_PhC"] * 5
    spore_germ_index = (
        df.groupby([track_col, "Exp_Label"])["germination_idx_minutes"]
        .first()
        .reset_index()
    )
    spore_germ_index["germination_idx_minutes"] = spore_germ_index["germination_idx_minutes"].fillna(-15) # set all ungerm to -15 germ frame

    sns.histplot(
        data=spore_germ_index,
        x="germination_idx_minutes",
        hue="Exp_Label",  # use the readable label
        palette=exp_colors,  # custom color palette
        bins=bins,
        multiple="stack",
        hue_order=hue_order,
        alpha = 0.7,
        stat = "count"
        
    )

    if exposures is not None:
        for exposure in exposures: 
            plt.axvline(exposure, color="lightgrey", linestyle="--")

    plt.xlim([-20, xlim_max])
    plt.xlabel("Time (minutes)", fontsize=16)
    plt.ylabel("Germination Count", fontsize=16)
    plt.xticks(fontsize = 10)
    plt.yticks(fontsize = 12)
    plt.title(title, fontsize=16)
    plt.axvline(200 * 5, color = "black", label = "Model Train/Test Limit")

def get_exposure_times(df):
    return df.loc[df['Germinant'] == 1, 'Frame'].unique()




if __name__ == "__main__":
  base = "/Users/alexandra/Desktop/Spores/LSTM_ThT/"
  if "AutoThT" in base:
    data_type = "CFP-mCHE"
  if "LSTM_ThT" in base: 
    data_type = "ThT"
  version = 8
  train_csv_path = f"train_data_{data_type}_10Mm_v{version}.csv"
  val_csv_path = f"val_data_{data_type}_10Mm_v{version}.csv"
  test_csv_path = f"test_data_{data_type}_10Mm_v{version}.csv"
#   train_csv_path = "train_data_CFP-mCHE.csv"
#   test_csv_path = "test_data_CFP-mCHE.csv"
  
  micr = train_csv_path.split("_")[-1].replace(".csv", "")
  barplot_path = f"{base}/plots/barplot_datasplit_{micr}_minutes.eps"
  
  df_train = pd.read_csv(base + train_csv_path)
  df_val = pd.read_csv(base + val_csv_path)
  df_test = pd.read_csv(base + test_csv_path)

  exposure_frames = get_exposure_times(df_train)

  print(f"train has experiment split: {count_spores(df_train, 'Track_PhC')}...")
  print(f"val has experiment split: {count_spores(df_val, 'Track_PhC')}...")
  print(f"test has experiment split: {count_spores(df_test, 'Track_PhC')}...")
  exp_colors, hue_order = plot_styling(base + train_csv_path)
  fig, axs = plt.subplots(3, 1, figsize=(7,12))

  plt.sca(axs[0])
  germination_histogram(df_train, "Track_PhC", exp_colors, hue_order = hue_order, title="Train Data")

  plt.sca(axs[1])
  germination_histogram(df_val, "Track_PhC", exp_colors, hue_order = hue_order, title="Val. Data")
  plt.sca(axs[2])
  germination_histogram(df_test, "Track_PhC", exp_colors, hue_order = hue_order, title="Test Data")

  plt.tight_layout()
  #plt.show()
  plt.savefig(barplot_path)
  print(f"saved to {barplot_path}...")