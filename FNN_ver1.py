# reproduce_fnn_keras_cpu_1to1.py

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # 强制 CPU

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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def lagpad(series, k=1):
    return series.shift(k)


def run_ann_model(
    df,
    target_col,
    model_name,
    hidden_units,
    optimizer_type,
    learning_rate,
    epochs,
    seed,
    rmsprop_decay=None,
    standardize=False,
):
    set_seed(seed)

    lag_col = f"{target_col}_yt_1"

    df_model = pd.DataFrame()
    df_model[target_col] = df[target_col]
    df_model[lag_col] = lagpad(df[target_col], 1)
    df_model["pphysiology"] = df["pphysiology_fuzzy"]
    df_model["rainfall"] = df["rainfall"]
    df_model["average.temp"] = df["ave.temp"]
    df_model["relative.humidity"] = df["r_humidity"]

    df_model = df_model.dropna()

    # R代码：sample(2, nrow(...), replace=T, prob=c(.7,.3))
    np.random.seed(seed)
    ind = np.random.choice([1, 2], size=len(df_model), replace=True, p=[0.7, 0.3])

    training = df_model.loc[ind == 1, [lag_col, "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
    test = df_model.loc[ind == 2, [lag_col, "pphysiology", "rainfall", "average.temp", "relative.humidity"]]

    training_target = df_model.loc[ind == 1, target_col].values.reshape(-1, 1)
    test_target = df_model.loc[ind == 2, target_col].values.reshape(-1, 1)

    # R代码是 train/test 分别用自己的 X min-max；y_test 用 training y 的 min-max
    x_train_scaler = MinMaxScaler()
    x_test_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    X_train = x_train_scaler.fit_transform(training.values)
    X_test = x_test_scaler.fit_transform(test.values)

    y_train = y_scaler.fit_transform(training_target)
    y_test_scaled = y_scaler.transform(test_target)

    model = Sequential()
    model.add(Dense(hidden_units, activation="sigmoid", input_shape=(5,)))
    model.add(Dense(1, activation="linear"))

    if optimizer_type == "adam":
        optimizer = Adam(learning_rate=learning_rate)
    elif optimizer_type == "rmsprop":
        if rmsprop_decay is None:
            optimizer = RMSprop(learning_rate=learning_rate)
        else:
            optimizer = RMSprop(learning_rate=learning_rate, rho=rmsprop_decay)
    else:
        raise ValueError("optimizer_type must be adam or rmsprop")

    model.compile(
        optimizer=optimizer,
        loss="mse"
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        validation_split=0.2,
        verbose=1
    )

    pred_test_scaled = model.predict(X_test)
    pred_train_scaled = model.predict(X_train)

    pred_test = y_scaler.inverse_transform(pred_test_scaled)
    pred_train = y_scaler.inverse_transform(pred_train_scaled)

    residual_test = test_target - pred_test
    residual_train = training_target - pred_train

    r2_test = r2_score(test_target, pred_test)
    rmse_test = np.sqrt(mean_squared_error(test_target, pred_test))
    mae_test = mean_absolute_error(test_target, pred_test)
    dw_test = durbin_watson(residual_test.flatten())

    r2_train = r2_score(training_target, pred_train)
    rmse_train = np.sqrt(mean_squared_error(training_target, pred_train))
    mae_train = mean_absolute_error(training_target, pred_train)
    dw_train = durbin_watson(residual_train.flatten())

    print("\n==============================")
    print(model_name)
    print("==============================")
    print("Samples:", len(df_model))
    print("Train:", len(training_target))
    print("Test:", len(test_target))
    print("R2 train:", r2_train)
    print("RMSE train:", rmse_train)
    print("MAE train:", mae_train)
    print("Durbin-Watson train:", dw_train)
    print("R2 test:", r2_test)
    print("RMSE test:", rmse_test)
    print("MAE test:", mae_test)
    print("Durbin-Watson test:", dw_test)

    plt.figure()
    plt.scatter(test_target, np.round(pred_test, 0))
    min_v = min(test_target.min(), pred_test.min())
    max_v = max(test_target.max(), pred_test.max())
    plt.plot([min_v, max_v], [min_v, max_v])
    plt.xlabel("Actual population density")
    plt.ylabel("Predicted population density")
    plt.title(f"Actual versus predicted: {model_name}")
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(test_target, label="Actual")
    plt.plot(pred_test, label="Predicted")
    plt.xlabel("Time / test sample")
    plt.ylabel("Population density")
    plt.title(f"Predicted and actual against time: {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return {
        "model_name": model_name,
        "target_col": target_col,
        "samples": len(df_model),
        "train": len(training_target),
        "test": len(test_target),
        "r2_train": r2_train,
        "rmse_train": rmse_train,
        "mae_train": mae_train,
        "dw_train": dw_train,
        "r2_test": r2_test,
        "rmse_test": rmse_test,
        "mae_test": mae_test,
        "dw_test": dw_test,
    }


if __name__ == "__main__":
    excel_path = "dataset_insectpests.xlsx"
    df = pd.read_excel(excel_path)

    df["pphysiology"] = pd.to_numeric(df["pphysiology"], errors="coerce")

    results = []

    # Orchard A - Ceratitis spp.
    results.append(
        run_ann_model(
            df=df,
            target_col="Jambo_Fruitfly_cc",
            model_name="Orchard A - Ceratitis spp.",
            hidden_units=5,
            optimizer_type="adam",
            learning_rate=0.012,
            epochs=2000,
            seed=2018,
            standardize=True,
        )
    )

    # Orchard A - B. dorsalis
    results.append(
        run_ann_model(
            df=df,
            target_col="Jambo_Fruitfly_bi",
            model_name="Orchard A - B. dorsalis",
            hidden_units=6,
            optimizer_type="rmsprop",
            learning_rate=0.006,
            epochs=2000,
            seed=1002,
        )
    )

    # Orchard B - Ceratitis spp.
    results.append(
        run_ann_model(
            df=df,
            target_col="Ndera_Fruitfly_cc",
            model_name="Orchard B - Ceratitis spp.",
            hidden_units=5,
            optimizer_type="rmsprop",
            learning_rate=0.002,
            epochs=2700,
            seed=4046,
            standardize=True,
        )
    )

    # Orchard B - B. dorsalis
    results.append(
        run_ann_model(
            df=df,
            target_col="Ndera_Fruitfly_bi",
            model_name="Orchard B - B. dorsalis",
            hidden_units=7,
            optimizer_type="rmsprop",
            learning_rate=0.01,
            epochs=55000,
            seed=3029,
            rmsprop_decay=0.999,
        )
    )

    results_df = pd.DataFrame(results)
    results_df.to_csv("fnn_keras_cpu_1to1_results.csv", index=False)
    print("\nSaved: fnn_keras_cpu_1to1_results.csv")