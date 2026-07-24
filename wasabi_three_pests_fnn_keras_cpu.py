# wasabi_three_pests_fnn_keras_cpu.py
# Adapted from the original FNN/ANN R workflow to:
# One wasabi field + three pest species
# CPU-only TensorFlow/Keras implementation

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU mode

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.stats.stattools import durbin_watson

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam, RMSprop


# ============================================================
# Basic settings
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def minmax_scale_train_test(train_x, test_x, train_y, test_y):
    """
    This follows the logic of the R code:
    - X_train scaled with training min/max
    - X_test scaled with its own test min/max in the original R script
    - y_train and y_test scaled using training target min/max

    If you want stricter ML practice, use training scaler for X_test too.
    Here we keep closer to the original R workflow.
    """
    x_train_scaler = MinMaxScaler()
    x_test_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    train_x_scaled = x_train_scaler.fit_transform(train_x)
    test_x_scaled = x_test_scaler.fit_transform(test_x)

    train_y_scaled = y_scaler.fit_transform(train_y)
    test_y_scaled = y_scaler.transform(test_y)

    return train_x_scaled, test_x_scaled, train_y_scaled, test_y_scaled, y_scaler


def build_ann(input_dim, hidden_units, optimizer_name, learning_rate, rmsprop_decay=None):
    model = Sequential()
    model.add(Dense(hidden_units, activation="sigmoid", input_shape=(input_dim,)))
    model.add(Dense(1, activation="linear"))

    if optimizer_name.lower() == "adam":
        optimizer = Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == "rmsprop":
        if rmsprop_decay is None:
            optimizer = RMSprop(learning_rate=learning_rate)
        else:
            optimizer = RMSprop(learning_rate=learning_rate, rho=rmsprop_decay)
    else:
        raise ValueError("optimizer_name must be 'adam' or 'rmsprop'.")

    model.compile(optimizer=optimizer, loss="mse")
    return model


def evaluate_and_plot(model_name, train_y_raw, test_y_raw, pred_train_raw, pred_test_raw):
    train_residuals = train_y_raw - pred_train_raw
    test_residuals = test_y_raw - pred_test_raw

    results = {
        "model_name": model_name,
        "r2_train": r2_score(train_y_raw, pred_train_raw),
        "rmse_train": np.sqrt(mean_squared_error(train_y_raw, pred_train_raw)),
        "mae_train": mean_absolute_error(train_y_raw, pred_train_raw),
        "durbin_watson_train": durbin_watson(train_residuals.flatten()),
        "r2_test": r2_score(test_y_raw, pred_test_raw),
        "rmse_test": np.sqrt(mean_squared_error(test_y_raw, pred_test_raw)),
        "mae_test": mean_absolute_error(test_y_raw, pred_test_raw),
        "durbin_watson_test": durbin_watson(test_residuals.flatten()),
    }

    print("\n==============================")
    print(model_name)
    print("==============================")
    for k, v in results.items():
        print(f"{k}: {v}")

    # Actual vs predicted
    plt.figure()
    plt.scatter(test_y_raw, np.round(pred_test_raw, 0))
    min_v = min(test_y_raw.min(), pred_test_raw.min())
    max_v = max(test_y_raw.max(), pred_test_raw.max())
    plt.plot([min_v, max_v], [min_v, max_v])
    plt.xlabel("Actual pest population density")
    plt.ylabel("Predicted pest population density")
    plt.title(f"Actual versus predicted: {model_name}")
    plt.tight_layout()
    plt.savefig(f"{model_name.replace(' ', '_').replace('-', '_')}_actual_vs_predicted.png", dpi=300)
    plt.show()

    # Time/order plot
    plt.figure()
    plt.plot(test_y_raw, label="Actual")
    plt.plot(pred_test_raw, label="Predicted")
    plt.xlabel("Test sample")
    plt.ylabel("Pest population density")
    plt.title(f"Predicted and actual against test samples: {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{model_name.replace(' ', '_').replace('-', '_')}_time_plot.png", dpi=300)
    plt.show()

    return results


# ============================================================
# Loading data
# ============================================================

excel_path = "C:/Users/kanri5/Desktop/spot1.xlsx"
kakuzi_data = pd.read_excel(excel_path)

# Convert date columns if they exist
if "planting_date" in kakuzi_data.columns:
    kakuzi_data["planting_date"] = pd.to_datetime(kakuzi_data["planting_date"], errors="coerce")

if "observation_date" in kakuzi_data.columns:
    kakuzi_data["observation_date"] = pd.to_datetime(kakuzi_data["observation_date"], errors="coerce")

# If wap_auto is not already available, calculate it from dates
if "wap_auto" not in kakuzi_data.columns:
    kakuzi_data["wap_auto"] = (
        (kakuzi_data["observation_date"] - kakuzi_data["planting_date"]).dt.days // 7 + 1
    )

# If pphysiology_fuzzy is not already available, calculate simple 14-month/60-week progress
if "pphysiology_fuzzy" not in kakuzi_data.columns:
    kakuzi_data["pphysiology_fuzzy"] = kakuzi_data["wap_auto"] / 60.0
    kakuzi_data["pphysiology_fuzzy"] = kakuzi_data["pphysiology_fuzzy"].clip(0, 1)

# Make sure numeric columns are numeric
numeric_cols = [
    "season_id",
    "wap_auto",
    "pphysiology_fuzzy",
    "air_temp",
    "water_temp",
    "humidity",
    "rainfall",
    "wind_speed",
    "plutella_mean",
    "pieris_mean",
    "aphid_mean",
]

for col in numeric_cols:
    if col in kakuzi_data.columns:
        kakuzi_data[col] = pd.to_numeric(kakuzi_data[col], errors="coerce")


# ============================================================
# Creating lagged variables
# Original R code creates:
# fccj.yt_1, fccnde.yt_1, fbij.yt_1, fbinde.yt_1
#
# For wasabi:
# pest_a.yt_1, pest_b.yt_1, pest_c.yt_1
#
# IMPORTANT:
# Use groupby("season_id").shift(1), because wasabi has separate planting cycles.
# The lag must not cross from one season to the next.
# ============================================================

plutella_yt_1 = kakuzi_data.groupby("season_id")["plutella_mean"].shift(1)
pieris_yt_1 = kakuzi_data.groupby("season_id")["pieris_mean"].shift(1)
aphid_yt_1 = kakuzi_data.groupby("season_id")["aphid_mean"].shift(1)


# ============================================================
# MODEL 1
# Dataset for creating model on Pest A in the wasabi field
# Equivalent to original nn1fccj block
# Original inputs:
# lag pest count, pphysiology_fuzzy, rainfall, ave.temp, r_humidity
#
# New inputs:
# lag pest count, pphysiology_fuzzy, air_temp, water_temp, humidity, rainfall, wind_speed
# ============================================================

wasabi11_plutella = pd.DataFrame({
    "plutella": kakuzi_data["plutella_mean"],
    "plutella.yt_1": plutella_yt_1,
    "pphysiology": kakuzi_data["pphysiology_fuzzy"],
    "air.temp": kakuzi_data["air_temp"],
    "water.temp": kakuzi_data["water_temp"],
    "humidity": kakuzi_data["humidity"],
    "rainfall": kakuzi_data["rainfall"],
    "wind.speed": kakuzi_data["wind_speed"],
})

wasabi22_plutella = pd.DataFrame(wasabi11_plutella)
wasabi33_plutella = (wasabi22_plutella.dropna())

# Partitioning data into training and test set
set_seed(2018)
ind_plutella = np.random.choice([1, 2], size=len(wasabi33_plutella), replace=True, p=[0.7, 0.3])

training1_plutella = wasabi33_plutella.loc[ind_plutella == 1].iloc[:, 1:8]
test1_plutella = wasabi33_plutella.loc[ind_plutella == 2].iloc[:, 1:8]

trainingtarget1_plutella = wasabi33_plutella.loc[ind_plutella == 1].iloc[:, 0].values.reshape(-1, 1)
testtarget1_plutella = wasabi33_plutella.loc[ind_plutella == 2].iloc[:, 0].values.reshape(-1, 1)

training2_plutella = np.asarray(trainingtarget1_plutella)
test2_plutella = np.asarray(testtarget1_plutella)

# Normalizing the data
training_plutella, test_plutella, trainingtarget_plutella, testtarget_plutella, y_scaler_plutella = minmax_scale_train_test(
    training1_plutella.values,
    test1_plutella.values,
    trainingtarget1_plutella,
    testtarget1_plutella,
)

# The model
# 7 inputs -> 7 hidden neurons -> 1 output
# You may change hidden_units=5 if you want to stay closer to the original 5 hidden neurons.
nn1plutella = build_ann(
    input_dim=7,
    hidden_units=7,
    optimizer_name="adam",
    learning_rate=0.012,
)

history_plutella = nn1plutella.fit(
    training_plutella,
    trainingtarget_plutella,
    epochs=2000,
    validation_split=0.2,
    verbose=1,
)

pr_nn1plutella = nn1plutella.predict(test_plutella)
pr_nn1_Tplutella = nn1plutella.predict(training_plutella)

pr_nn_1plutella = y_scaler_plutella.inverse_transform(pr_nn1plutella)
pr_nn_1_Tplutella = y_scaler_plutella.inverse_transform(pr_nn1_Tplutella)

test_r1plutella = testtarget1_plutella
train_r1plutella = trainingtarget1_plutella

results_plutella = evaluate_and_plot(
    model_name="Wasabi Pest Plutella",
    train_y_raw=train_r1plutella,
    test_y_raw=test_r1plutella,
    pred_train_raw=pr_nn_1_Tplutella,
    pred_test_raw=pr_nn_1plutella,
)


# ============================================================
# MODEL 2
# Dataset for creating model on Pest B in the wasabi field
# Equivalent to original nn1fbij block
# ============================================================

wasabi11_pieris = pd.DataFrame({
    "pieris": kakuzi_data["pieris_mean"],
    "pieris.yt_1": pieris_yt_1,
    "pphysiology": kakuzi_data["pphysiology_fuzzy"],
    "air.temp": kakuzi_data["air_temp"],
    "water.temp": kakuzi_data["water_temp"],
    "humidity": kakuzi_data["humidity"],
    "rainfall": kakuzi_data["rainfall"],
    "wind.speed": kakuzi_data["wind_speed"],
})

wasabi22_pieris = pd.DataFrame(wasabi11_pieris)
wasabi33_pieris = wasabi22_pieris.dropna()

# Partitioning data into training and test set
set_seed(1002)
ind_pieris = np.random.choice([1, 2], size=len(wasabi33_pieris), replace=True, p=[0.7, 0.3])

training1_pieris = wasabi33_pieris.loc[ind_pieris == 1].iloc[:, 1:8]
test1_pieris = wasabi33_pieris.loc[ind_pieris == 2].iloc[:, 1:8]

trainingtarget1_pieris = wasabi33_pieris.loc[ind_pieris == 1].iloc[:, 0].values.reshape(-1, 1)
testtarget1_pieris = wasabi33_pieris.loc[ind_pieris == 2].iloc[:, 0].values.reshape(-1, 1)

training2_pieris = np.asarray(trainingtarget1_pieris)
test2_pieris = np.asarray(testtarget1_pieris)

# Normalizing the data
training_pieris, test_pieris, trainingtarget_pieris, testtarget_pieris, y_scaler_pieris = minmax_scale_train_test(
    training1_pieris.values,
    test1_pieris.values,
    trainingtarget1_pieris,
    testtarget1_pieris,
)

# The model
# Adapted from original second model:
# hidden.layers = c(6), optimizer = rmsprop, learn.rates = 0.006, n.epochs = 2000
nn1pieris = build_ann(
    input_dim=7,
    hidden_units=7,
    optimizer_name="rmsprop",
    learning_rate=0.006,
)

history_pieris = nn1pieris.fit(
    training_pieris,
    trainingtarget_pieris,
    epochs=2000,
    validation_split=0.2,
    verbose=1,
)

pr_nn1pieris = nn1pieris.predict(test_pieris)
pr_nn1_Tpieris = nn1pieris.predict(training_pieris)

pr_nn_1pieris = y_scaler_pieris.inverse_transform(pr_nn1pieris)
pr_nn_1_Tpieris = y_scaler_pieris.inverse_transform(pr_nn1_Tpieris)

test_r1pieris = testtarget1_pieris
train_r1pieris = trainingtarget1_pieris

results_pieris = evaluate_and_plot(
    model_name="Wasabi Pest Pieris",
    train_y_raw=train_r1pieris,
    test_y_raw=test_r1pieris,
    pred_train_raw=pr_nn_1_Tpieris,
    pred_test_raw=pr_nn_1pieris,
)


# ============================================================
# MODEL 3
# Dataset for creating model on Pest C in the wasabi field
# Equivalent to original nn1fccnde or nn1fbinde block
# ============================================================

wasabi11_aphid = pd.DataFrame({
    "aphid": kakuzi_data["aphid_mean"],
    "aphid.yt_1": aphid_yt_1,
    "pphysiology": kakuzi_data["pphysiology_fuzzy"],
    "air.temp": kakuzi_data["air_temp"],
    "water.temp": kakuzi_data["water_temp"],
    "humidity": kakuzi_data["humidity"],
    "rainfall": kakuzi_data["rainfall"],
    "wind.speed": kakuzi_data["wind_speed"],
})

wasabi22_aphid = pd.DataFrame(wasabi11_aphid)
wasabi33_aphid = wasabi22_aphid.dropna()

# Partitioning data into training and test set
set_seed(4046)
ind_aphid = np.random.choice([1, 2], size=len(wasabi33_aphid), replace=True, p=[0.7, 0.3])

training1_aphid = wasabi33_aphid.loc[ind_aphid == 1].iloc[:, 1:8]
test1_aphid = wasabi33_aphid.loc[ind_aphid == 2].iloc[:, 1:8]

trainingtarget1_aphid = wasabi33_aphid.loc[ind_aphid == 1].iloc[:, 0].values.reshape(-1, 1)
testtarget1_aphid = wasabi33_aphid.loc[ind_aphid == 2].iloc[:, 0].values.reshape(-1, 1)

training2_aphid = np.asarray(trainingtarget1_aphid)
test2_aphid = np.asarray(testtarget1_aphid)

# Normalizing the data
training_aphid, test_aphid, trainingtarget_aphid, testtarget_aphid, y_scaler_aphid = minmax_scale_train_test(
    training1_aphid.values,
    test1_aphid.values,
    trainingtarget1_aphid,
    testtarget1_aphid,
)

# The model
# Adapted from original third model:
# hidden.layers = c(5), optimizer = rmsprop, learn.rates = 0.002, n.epochs = 2700
nn1aphid = build_ann(
    input_dim=7,
    hidden_units=7,
    optimizer_name="rmsprop",
    learning_rate=0.002,
)

history_aphid = nn1aphid.fit(
    training_aphid,
    trainingtarget_aphid,
    epochs=2700,
    validation_split=0.2,
    verbose=1,
)

pr_nn1aphid = nn1aphid.predict(test_aphid)
pr_nn1_Taphid = nn1aphid.predict(training_aphid)

pr_nn_1aphid = y_scaler_aphid.inverse_transform(pr_nn1aphid)
pr_nn_1_Taphid = y_scaler_aphid.inverse_transform(pr_nn1_Taphid)

test_r1aphid = testtarget1_aphid
train_r1aphid = trainingtarget1_aphid

results_aphid = evaluate_and_plot(
    model_name="Wasabi Pest Aphid",
    train_y_raw=train_r1aphid,
    test_y_raw=test_r1aphid,
    pred_train_raw=pr_nn_1_Taphid,
    pred_test_raw=pr_nn_1aphid,
)


# ============================================================
# Save all model results
# ============================================================

all_results = pd.DataFrame([
    results_plutella,
    results_pieris,
    results_aphid,
])

all_results.to_csv("C:/Users/kanri5/Desktop/wasabi_three_pests_fnn_results.csv", index=False)

print("\nSaved results to: wasabi_three_pests_fnn_results.csv")
print("\nSaved prediction plots as PNG files.")
