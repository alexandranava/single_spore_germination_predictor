# Germination Paper Code

LSTM.ipynb: contains model training and testing 

analyze_simulations.ipynb: computes error between true and simulation ThT trajectories

Data_Exploration.ipynb: contains statistical analysis on spore features in relation to 
germination timing, this include (1) ANOVA analysis between spore size and germination timing, (2) ANOVA analysis between change in ThT and germination timing in various contexts 

exp_metrics.ipynb: summarizes spore counts and experimental conditions between experiments

summarize_model_data.py: summarize model training, validation, and testing data

analyze_model_predictions.ipynb: analysis of performance of LSTM on test set - includes custom binary function determining germination status based on model probability predictions.
