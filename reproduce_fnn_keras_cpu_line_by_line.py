# -*- coding: utf-8 -*-
"""
Python line-by-line style translation of: FNN CODE.R

Purpose:
- Reproduce the R script structure as closely as possible in Python.
- Keep four ANN models expanded instead of using compact loops/functions.
- Force TensorFlow/Keras to run on CPU.

Important notes:
1. R package ANN2 and TensorFlow/Keras do not have identical internal implementations.
   Therefore, R²/RMSE may not be numerically identical to the R output.
2. R's sample() RNG is not identical to numpy's RNG, so train/test rows may differ.
3. This file intentionally keeps many intermediate variables, because the goal is
   line-by-line readability rather than Pythonic brevity.
4. Put this file in the same folder as dataset_insectpests.xlsx, or change excel_path.
"""

# =============================================================================
# R lines 1-32: package installation / library loading
# Python equivalent imports
# =============================================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU mode before importing TensorFlow

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam, RMSprop

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.stats.stattools import durbin_watson


# =============================================================================
# Utility equivalents used by the translated R script
# =============================================================================


def set_seed(seed_value):
    """Equivalent intention to R set.seed(). Not bit-identical to R RNG."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    tf.random.set_seed(seed_value)

def trapezoidal_membership(x, a, b, c, d):
    """Equivalent to evaluating a TrapezoidalFuzzyNumber(a,b,c,d)."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x, dtype=float)

    # rising edge
    if b != a:
        rising = (a < x) & (x < b)
        y[rising] = (x[rising] - a) / (b - a)
    else:
        y[x == a] = 1.0

    # plateau
    plateau = (b <= x) & (x <= c)
    y[plateau] = 1.0

    # falling edge
    if d != c:
        falling = (c < x) & (x < d)
        y[falling] = (d - x[falling]) / (d - c)
    else:
        y[x == c] = 1.0

    return y


def lagpad(x, k):
    """R lagpad <- function(x, k) { c(rep(NA, k), x)[1:length(x)] }"""
    return pd.Series(x).shift(k)


def scale_minmax_using_own_minmax(matrix_like):
    """Equivalent to scale(x, center=min(x), scale=max(x)-min(x)) by column."""
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(np.asarray(matrix_like, dtype=float))
    return scaled, scaler


def scale_minmax_using_given_scaler(matrix_like, scaler):
    """Use an already fitted scaler."""
    return scaler.transform(np.asarray(matrix_like, dtype=float))


def inverse_minmax(scaled_matrix, scaler):
    """Inverse Min-Max scaling."""
    return scaler.inverse_transform(np.asarray(scaled_matrix, dtype=float))


def gof_print(actual, predicted, label):
    """Replacement for GoF() plus additional common metrics."""
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    print("\n---", label, "---")
    print("R2:", r2_score(actual, predicted))
    print("RMSE:", np.sqrt(mean_squared_error(actual, predicted)))
    print("MAE:", mean_absolute_error(actual, predicted))
    return {
        "R2": r2_score(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
    }


# =============================================================================
# R lines 34-57: Fuzzification of ANN / fuzzy system based on weeks in a year
# =============================================================================

# R: sets_options("universe", seq(0, 52, 1))
universe = np.arange(0, 53, 1)

# R fuzzy_partition is not directly reproduced as a fuzzy inference object here.
# The script keeps the same concept: time periods and plant physiology stages.
time_periods = {
    "period1": 0,
    "period2": 11,
    "period3": 22,
    "period4": 35,
    "period5": 47,
}

pp_stages = {
    "dormant": 0,
    "flowering_fruitset": 11,
    "fruitset_RE": 22,
    "fruit_development": 35,
    "harvest": 47,
}

rules = [
    ("period1", "dormant"),
    ("period2", "flowering_fruitset"),
    ("period3", "fruitset_RE"),
    ("period4", "fruit_development"),
    ("period5", "harvest"),
]

print("Fuzzy system rules:")
for rule in rules:
    print("IF time is", rule[0], "THEN pp is", rule[1])


# =============================================================================
# R lines 59-80: Generalising fuzzification to 172+ weeks using trapezoids
# =============================================================================

# R: dormant <- TrapezoidalFuzzyNumber(1, 4, 4, 7)
dormant_params = (1, 4, 4, 7)
flowering_fruitset_params = (8, 10.5, 10.5, 13)
fruitset_rapidexpansion_params = (14, 22.5, 22.5, 31)
fruitdevelopment_params = (32, 35.5, 35.5, 39)
harvest_params = (40, 46.5, 46.5, 53)

dormant1_params = (54, 56.5, 56.5, 59)
flowering_fruitset1_params = (60, 63, 63, 66)
fruitset_rapidexpansion1_params = (67, 75, 75, 83)
fruitdevelopment1_params = (84, 88, 88, 92)
harvest1_params = (93, 99, 99, 105)

dormant2_params = (106, 108.5, 108.5, 111)
flowering_fruitset2_params = (112, 115, 115, 118)
fruitset_rapidexpansion2_params = (119, 127, 127, 135)
fruitdevelopment2_params = (136, 140, 140, 144)
harvest2_params = (145, 151, 151, 157)

dormant3_params = (158, 161, 161, 164)
flowering_fruitset3_params = (165, 167.5, 167.5, 170)
fruitset_rapidexpansion3_params = (171, 179, 179, 188)


# =============================================================================
# R lines 82-99: evaluate fuzzy numbers week by week
# =============================================================================

dormant_eval = trapezoidal_membership(np.arange(1, 8, 1), *dormant_params)
flowering_fruitset_eval = trapezoidal_membership(np.arange(8, 14, 1), *flowering_fruitset_params)
fruitset_rapidexpansion_eval = trapezoidal_membership(np.arange(14, 32, 1), *fruitset_rapidexpansion_params)
fruitdevelopment_eval = trapezoidal_membership(np.arange(32, 40, 1), *fruitdevelopment_params)
harvest_eval = trapezoidal_membership(np.arange(40, 54, 1), *harvest_params)

dormant1_eval = trapezoidal_membership(np.arange(54, 60, 1), *dormant1_params)
flowering_fruitset1_eval = trapezoidal_membership(np.arange(60, 67, 1), *flowering_fruitset1_params)
fruitset_rapidexpansion1_eval = trapezoidal_membership(np.arange(67, 84, 1), *fruitset_rapidexpansion1_params)
fruitdevelopment1_eval = trapezoidal_membership(np.arange(84, 93, 1), *fruitdevelopment1_params)
harvest1_eval = trapezoidal_membership(np.arange(93, 106, 1), *harvest1_params)

dormant2_eval = trapezoidal_membership(np.arange(106, 112, 1), *dormant2_params)
flowering_fruitset2_eval = trapezoidal_membership(np.arange(112, 119, 1), *flowering_fruitset2_params)
fruitset_rapidexpansion2_eval = trapezoidal_membership(np.arange(119, 136, 1), *fruitset_rapidexpansion2_params)
fruitdevelopment2_eval = trapezoidal_membership(np.arange(136, 145, 1), *fruitdevelopment2_params)
harvest2_eval = trapezoidal_membership(np.arange(145, 158, 1), *harvest2_params)

dormant3_eval = trapezoidal_membership(np.arange(158, 165, 1), *dormant3_params)
flowering_fruitset3_eval = trapezoidal_membership(np.arange(165, 171, 1), *flowering_fruitset3_params)
fruitset_rapidexpansion3_eval = trapezoidal_membership(np.arange(171, 189, 1), *fruitset_rapidexpansion3_params)


# =============================================================================
# R lines 102-127: plot membership grades
# =============================================================================

weeks_plot = np.arange(1, 189, 1)

plt.figure(figsize=(12, 6))
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *dormant_params), linewidth=2, label="Dormant stage")
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *flowering_fruitset_params), linewidth=2, label="Flowering and fruitset")
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitset_rapidexpansion_params), linewidth=2, label="Fruitset and rapid expansion")
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitdevelopment_params), linewidth=2, label="Fruit development")
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *harvest_params), linewidth=2, label="Harvest")

plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *dormant1_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *flowering_fruitset1_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitset_rapidexpansion1_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitdevelopment1_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *harvest1_params), linewidth=2)

plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *dormant2_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *flowering_fruitset2_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitset_rapidexpansion2_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitdevelopment2_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *harvest2_params), linewidth=2)

plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *dormant3_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *flowering_fruitset3_params), linewidth=2)
plt.plot(weeks_plot, trapezoidal_membership(weeks_plot, *fruitset_rapidexpansion3_params), linewidth=2)

plt.title("Membership grades of the fuzzified avocado plant physiology stages")
plt.ylabel("Membership grade")
plt.xlabel("Time (weeks)")
plt.ylim(0, 1.7)
plt.xlim(1, 173)
plt.legend(title="Avocado plant physiology stages", loc="upper right")
plt.tight_layout()
plt.savefig("membership_grades.png", dpi=300)
plt.close()


# =============================================================================
# R lines 130-134: Import dataset with fuzzified variable
# =============================================================================

# R: setwd("D:\\Eric\\Manuscripts")
# Python: change excel_path below if needed.
excel_path = "dataset_insectpests.xlsx"
kakuzi_data = pd.read_excel(excel_path)
kakuzi_data["pphysiology"] = pd.to_numeric(kakuzi_data["pphysiology"], errors="coerce")


# =============================================================================
# R lines 136-145: Defining LAG / lagpad functions
# Already defined above.
# =============================================================================


# =============================================================================
# R lines 147-152: creating lagged variable for pest counts
# =============================================================================

fccj_yt_1 = lagpad(kakuzi_data["Jambo_Fruitfly_cc"], 1)
fccnde_yt_1 = lagpad(kakuzi_data["Ndera_Fruitfly_cc"], 1)
fbij_yt_1 = lagpad(kakuzi_data["Jambo_Fruitfly_bi"], 1)
fbinde_yt_1 = lagpad(kakuzi_data["Ndera_Fruitfly_bi"], 1)


# =============================================================================
# R lines 154-224: Model 1, fruitfly Ceratitis spp. in Orchard A
# =============================================================================

jambo11_fcc = pd.concat(
    [
        kakuzi_data["Jambo_Fruitfly_cc"],
        fccj_yt_1,
        kakuzi_data["pphysiology_fuzzy"],
        kakuzi_data["rainfall"],
        kakuzi_data["ave.temp"],
        kakuzi_data["r_humidity"],
    ],
    axis=1,
)
jambo11_fcc.columns = [
    "fcc.jambo",
    "fccjambo.yt_1",
    "pphysiology",
    "rainfall",
    "average.temp",
    "relative.humidity",
]

jambo22_fcc = pd.DataFrame(jambo11_fcc)
jambo33_fcc = jambo22_fcc.dropna()

set_seed(2018)
ind_fccj = np.random.choice([1, 2], size=jambo33_fcc.shape[0], replace=True, p=[0.7, 0.3])

training1_fccj = jambo33_fcc.loc[ind_fccj == 1, ["fccjambo.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
test1_fccj = jambo33_fcc.loc[ind_fccj == 2, ["fccjambo.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
trainingtarget1_fccj = jambo33_fcc.loc[ind_fccj == 1, ["fcc.jambo"]]
testtarget1_fccj = jambo33_fcc.loc[ind_fccj == 2, ["fcc.jambo"]]
training2_fccj = trainingtarget1_fccj.values
test2_fccj = testtarget1_fccj.values

maxtraining_fccj = training1_fccj.max(axis=0)
maxtrainingtarget_fccj = trainingtarget1_fccj.max(axis=0).iloc[0]
mintraining_fccj = training1_fccj.min(axis=0)
mintrainingtarget_fccj = trainingtarget1_fccj.min(axis=0).iloc[0]

maxtest_fccj = test1_fccj.max(axis=0)
maxtesttarget_fccj = testtarget1_fccj.max(axis=0).iloc[0]
mintest_fccj = test1_fccj.min(axis=0)
mintesttarget_fccj = testtarget1_fccj.min(axis=0).iloc[0]

training_fccj = (training1_fccj - mintraining_fccj) / (maxtraining_fccj - mintraining_fccj)
test_fccj = (test1_fccj - mintest_fccj) / (maxtest_fccj - mintest_fccj)
trainingtarget_fccj = (trainingtarget1_fccj - mintrainingtarget_fccj) / (maxtrainingtarget_fccj - mintrainingtarget_fccj)
testtarget_fccj = (testtarget1_fccj - mintrainingtarget_fccj) / (maxtrainingtarget_fccj - mintrainingtarget_fccj)

nn1fccj = Sequential()
nn1fccj.add(Dense(5, activation="sigmoid", input_shape=(5,)))
nn1fccj.add(Dense(1, activation="linear"))
nn1fccj.compile(optimizer=Adam(learning_rate=0.012), loss="mse")
nn1fccj_history = nn1fccj.fit(
    training_fccj.values,
    trainingtarget_fccj.values,
    epochs=2000,
    validation_split=0.2,
    verbose=0,
)

pr_nn1fccj = nn1fccj.predict(test_fccj.values, verbose=0)
pr_nn1_Tfccj = nn1fccj.predict(training_fccj.values, verbose=0)
pr_nn_1fccj = pr_nn1fccj * (jambo33_fcc["fcc.jambo"].max() - jambo33_fcc["fcc.jambo"].min()) + jambo33_fcc["fcc.jambo"].min()
pr_nn_1_Tfccj = pr_nn1_Tfccj * (jambo33_fcc["fcc.jambo"].max() - jambo33_fcc["fcc.jambo"].min()) + jambo33_fcc["fcc.jambo"].min()
test_r1fccj = testtarget_fccj.values * (jambo33_fcc["fcc.jambo"].max() - jambo33_fcc["fcc.jambo"].min()) + jambo33_fcc["fcc.jambo"].min()
train_r1fccj = trainingtarget_fccj.values * (jambo33_fcc["fcc.jambo"].max() - jambo33_fcc["fcc.jambo"].min()) + jambo33_fcc["fcc.jambo"].min()
gof_train_fccj = gof_print(train_r1fccj, pr_nn_1_Tfccj, "Orchard A Ceratitis spp. train")
gof_test_fccj = gof_print(test_r1fccj, pr_nn_1fccj, "Orchard A Ceratitis spp. test")
print("Model 1 Keras weights:", nn1fccj.get_weights())


# =============================================================================
# R lines 226-291: Model 2, fruitfly B. dorsalis in Orchard A
# =============================================================================

jambo11_fbi = pd.concat(
    [
        kakuzi_data["Jambo_Fruitfly_bi"],
        fbij_yt_1,
        kakuzi_data["pphysiology_fuzzy"],
        kakuzi_data["rainfall"],
        kakuzi_data["ave.temp"],
        kakuzi_data["r_humidity"],
    ],
    axis=1,
)
jambo11_fbi.columns = [
    "fbi.jambo",
    "fbijambo.yt_1",
    "pphysiology",
    "rainfall",
    "average.temp",
    "relative.humidity",
]

jambo22_fbi = pd.DataFrame(jambo11_fbi)
jambo33_fbi = jambo22_fbi.dropna()

set_seed(1002)
ind_fbij = np.random.choice([1, 2], size=jambo33_fbi.shape[0], replace=True, p=[0.7, 0.3])

training1_fbij = jambo33_fbi.loc[ind_fbij == 1, ["fbijambo.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
test1_fbij = jambo33_fbi.loc[ind_fbij == 2, ["fbijambo.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
trainingtarget1_fbij = jambo33_fbi.loc[ind_fbij == 1, ["fbi.jambo"]]
testtarget1_fbij = jambo33_fbi.loc[ind_fbij == 2, ["fbi.jambo"]]
training2_fbij = trainingtarget1_fbij.values
test2_fbij = testtarget1_fbij.values

maxtraining_fbij = training1_fbij.max(axis=0)
maxtrainingtarget_fbij = trainingtarget1_fbij.max(axis=0).iloc[0]
mintraining_fbij = training1_fbij.min(axis=0)
mintrainingtarget_fbij = trainingtarget1_fbij.min(axis=0).iloc[0]

maxtest_fbij = test1_fbij.max(axis=0)
maxtesttarget_fbij = testtarget1_fbij.max(axis=0).iloc[0]
mintest_fbij = test1_fbij.min(axis=0)
mintesttarget_fbij = testtarget1_fbij.min(axis=0).iloc[0]

training_fbij = (training1_fbij - mintraining_fbij) / (maxtraining_fbij - mintraining_fbij)
test_fbij = (test1_fbij - mintest_fbij) / (maxtest_fbij - mintest_fbij)
trainingtarget_fbij = (trainingtarget1_fbij - mintrainingtarget_fbij) / (maxtrainingtarget_fbij - mintrainingtarget_fbij)
testtarget_fbij = (testtarget1_fbij - mintrainingtarget_fbij) / (maxtrainingtarget_fbij - mintrainingtarget_fbij)

nn1fbij = Sequential()
nn1fbij.add(Dense(6, activation="sigmoid", input_shape=(5,)))
nn1fbij.add(Dense(1, activation="linear"))
nn1fbij.compile(optimizer=RMSprop(learning_rate=0.006), loss="mse")
nn1fbij_history = nn1fbij.fit(
    training_fbij.values,
    trainingtarget_fbij.values,
    epochs=2000,
    validation_split=0.2,
    verbose=0,
)

pr_nn1fbij = nn1fbij.predict(test_fbij.values, verbose=0)
pr_nn1_Tfbij = nn1fbij.predict(training_fbij.values, verbose=0)
pr_nn_1fbij = pr_nn1fbij * (jambo33_fbi["fbi.jambo"].max() - jambo33_fbi["fbi.jambo"].min()) + jambo33_fbi["fbi.jambo"].min()
pr_nn_1_Tfbij = pr_nn1_Tfbij * (jambo33_fbi["fbi.jambo"].max() - jambo33_fbi["fbi.jambo"].min()) + jambo33_fbi["fbi.jambo"].min()
test_r1fbij = testtarget_fbij.values * (jambo33_fbi["fbi.jambo"].max() - jambo33_fbi["fbi.jambo"].min()) + jambo33_fbi["fbi.jambo"].min()
train_r1fbij = trainingtarget_fbij.values * (jambo33_fbi["fbi.jambo"].max() - jambo33_fbi["fbi.jambo"].min()) + jambo33_fbi["fbi.jambo"].min()
gof_train_fbij = gof_print(train_r1fbij, pr_nn_1_Tfbij, "Orchard A B. dorsalis train")
gof_test_fbij = gof_print(test_r1fbij, pr_nn_1fbij, "Orchard A B. dorsalis test")
print("Model 2 Keras weights:", nn1fbij.get_weights())


# =============================================================================
# R lines 293-359: Model 3, fruitfly Ceratitis spp. in Orchard B
# =============================================================================

ndera11_fcc = pd.concat(
    [
        kakuzi_data["Ndera_Fruitfly_cc"],
        fccnde_yt_1,
        kakuzi_data["pphysiology_fuzzy"],
        kakuzi_data["rainfall"],
        kakuzi_data["ave.temp"],
        kakuzi_data["r_humidity"],
    ],
    axis=1,
)
ndera11_fcc.columns = [
    "fcc.ndera",
    "fccndera.yt_1",
    "pphysiology",
    "rainfall",
    "average.temp",
    "relative.humidity",
]

ndera22_fcc = pd.DataFrame(ndera11_fcc)
ndera33_fcc = ndera22_fcc.dropna()

set_seed(4046)
ind_fccnde = np.random.choice([1, 2], size=ndera33_fcc.shape[0], replace=True, p=[0.7, 0.3])

training1_fccnde = ndera33_fcc.loc[ind_fccnde == 1, ["fccndera.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
test1_fccnde = ndera33_fcc.loc[ind_fccnde == 2, ["fccndera.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
trainingtarget1_fccnde = ndera33_fcc.loc[ind_fccnde == 1, ["fcc.ndera"]]
testtarget1_fccnde = ndera33_fcc.loc[ind_fccnde == 2, ["fcc.ndera"]]
training2_fccnde = trainingtarget1_fccnde.values
test2_fccnde = testtarget1_fccnde.values

maxtraining_fccnde = training1_fccnde.max(axis=0)
maxtrainingtarget_fccnde = trainingtarget1_fccnde.max(axis=0).iloc[0]
mintraining_fccnde = training1_fccnde.min(axis=0)
mintrainingtarget_fccnde = trainingtarget1_fccnde.min(axis=0).iloc[0]

maxtest_fccnde = test1_fccnde.max(axis=0)
maxtesttarget_fccnde = testtarget1_fccnde.max(axis=0).iloc[0]
mintest_fccnde = test1_fccnde.min(axis=0)
mintesttarget_fccnde = testtarget1_fccnde.min(axis=0).iloc[0]

training_fccnde = (training1_fccnde - mintraining_fccnde) / (maxtraining_fccnde - mintraining_fccnde)
test_fccnde = (test1_fccnde - mintest_fccnde) / (maxtest_fccnde - mintest_fccnde)
trainingtarget_fccnde = (trainingtarget1_fccnde - mintrainingtarget_fccnde) / (maxtrainingtarget_fccnde - mintrainingtarget_fccnde)
testtarget_fccnde = (testtarget1_fccnde - mintrainingtarget_fccnde) / (maxtrainingtarget_fccnde - mintrainingtarget_fccnde)

nn1fccnde = Sequential()
nn1fccnde.add(Dense(5, activation="sigmoid", input_shape=(5,)))
nn1fccnde.add(Dense(1, activation="linear"))
nn1fccnde.compile(optimizer=RMSprop(learning_rate=0.002), loss="mse")
nn1fccnde_history = nn1fccnde.fit(
    training_fccnde.values,
    trainingtarget_fccnde.values,
    epochs=2700,
    validation_split=0.2,
    verbose=0,
)

pr_nn1fccnde = nn1fccnde.predict(test_fccnde.values, verbose=0)
pr_nn1_Tfccnde = nn1fccnde.predict(training_fccnde.values, verbose=0)
pr_nn_1fccnde = pr_nn1fccnde * (ndera33_fcc["fcc.ndera"].max() - ndera33_fcc["fcc.ndera"].min()) + ndera33_fcc["fcc.ndera"].min()
pr_nn_1_Tfccnde = pr_nn1_Tfccnde * (ndera33_fcc["fcc.ndera"].max() - ndera33_fcc["fcc.ndera"].min()) + ndera33_fcc["fcc.ndera"].min()
test_r1fccnde = testtarget_fccnde.values * (ndera33_fcc["fcc.ndera"].max() - ndera33_fcc["fcc.ndera"].min()) + ndera33_fcc["fcc.ndera"].min()
train_r1fccnde = trainingtarget_fccnde.values * (ndera33_fcc["fcc.ndera"].max() - ndera33_fcc["fcc.ndera"].min()) + ndera33_fcc["fcc.ndera"].min()
gof_train_fccnde = gof_print(train_r1fccnde, pr_nn_1_Tfccnde, "Orchard B Ceratitis spp. train")
gof_test_fccnde = gof_print(test_r1fccnde, pr_nn_1fccnde, "Orchard B Ceratitis spp. test")
print("Model 3 Keras weights:", nn1fccnde.get_weights())


# =============================================================================
# R lines 361-428: Model 4, fruitfly B. dorsalis in Orchard B
# =============================================================================

ndera11_fbi = pd.concat(
    [
        kakuzi_data["Ndera_Fruitfly_bi"],
        fbinde_yt_1,
        kakuzi_data["pphysiology_fuzzy"],
        kakuzi_data["rainfall"],
        kakuzi_data["ave.temp"],
        kakuzi_data["r_humidity"],
    ],
    axis=1,
)
ndera11_fbi.columns = [
    "fbi.ndera",
    "fbindera.yt_1",
    "pphysiology",
    "rainfall",
    "average.temp",
    "relative.humidity",
]

ndera22_fbi = pd.DataFrame(ndera11_fbi)
ndera33_fbi = ndera22_fbi.dropna()
print(ndera33_fbi.info())

set_seed(3029)
ind_fbinde = np.random.choice([1, 2], size=ndera33_fbi.shape[0], replace=True, p=[0.7, 0.3])

training1_fbinde = ndera33_fbi.loc[ind_fbinde == 1, ["fbindera.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
test1_fbinde = ndera33_fbi.loc[ind_fbinde == 2, ["fbindera.yt_1", "pphysiology", "rainfall", "average.temp", "relative.humidity"]]
trainingtarget1_fbinde = ndera33_fbi.loc[ind_fbinde == 1, ["fbi.ndera"]]
testtarget1_fbinde = ndera33_fbi.loc[ind_fbinde == 2, ["fbi.ndera"]]
training2_fbinde = trainingtarget1_fbinde.values
test2_fbinde = testtarget1_fbinde.values

maxtraining_fbinde = training1_fbinde.max(axis=0)
maxtrainingtarget_fbinde = trainingtarget1_fbinde.max(axis=0).iloc[0]
mintraining_fbinde = training1_fbinde.min(axis=0)
mintrainingtarget_fbinde = trainingtarget1_fbinde.min(axis=0).iloc[0]

maxtest_fbinde = test1_fbinde.max(axis=0)
maxtesttarget_fbinde = testtarget1_fbinde.max(axis=0).iloc[0]
mintest_fbinde = test1_fbinde.min(axis=0)
mintesttarget_fbinde = testtarget1_fbinde.min(axis=0).iloc[0]

training_fbinde = (training1_fbinde - mintraining_fbinde) / (maxtraining_fbinde - mintraining_fbinde)
test_fbinde = (test1_fbinde - mintest_fbinde) / (maxtest_fbinde - mintest_fbinde)
trainingtarget_fbinde = (trainingtarget1_fbinde - mintrainingtarget_fbinde) / (maxtrainingtarget_fbinde - mintrainingtarget_fbinde)
testtarget_fbinde = (testtarget1_fbinde - mintrainingtarget_fbinde) / (maxtrainingtarget_fbinde - mintrainingtarget_fbinde)

nn1fbinde = Sequential()
nn1fbinde.add(Dense(7, activation="sigmoid", input_shape=(5,)))
nn1fbinde.add(Dense(1, activation="linear"))
nn1fbinde.compile(optimizer=RMSprop(learning_rate=0.01, rho=0.999), loss="mse")
nn1fbinde_history = nn1fbinde.fit(
    training_fbinde.values,
    trainingtarget_fbinde.values,
    epochs=55000,
    validation_split=0.2,
    verbose=0,
)

print(nn1fbinde.summary())
pr_nn1fbinde = nn1fbinde.predict(test_fbinde.values, verbose=0)
pr_nn1_Tfbinde = nn1fbinde.predict(training_fbinde.values, verbose=0)
pr_nn_1fbinde = pr_nn1fbinde * (ndera33_fbi["fbi.ndera"].max() - ndera33_fbi["fbi.ndera"].min()) + ndera33_fbi["fbi.ndera"].min()
pr_nn_1_Tfbinde = pr_nn1_Tfbinde * (ndera33_fbi["fbi.ndera"].max() - ndera33_fbi["fbi.ndera"].min()) + ndera33_fbi["fbi.ndera"].min()
test_r1fbinde = testtarget_fbinde.values * (ndera33_fbi["fbi.ndera"].max() - ndera33_fbi["fbi.ndera"].min()) + ndera33_fbi["fbi.ndera"].min()
train_r1fbinde = trainingtarget_fbinde.values * (ndera33_fbi["fbi.ndera"].max() - ndera33_fbi["fbi.ndera"].min()) + ndera33_fbi["fbi.ndera"].min()
gof_train_fbinde = gof_print(train_r1fbinde, pr_nn_1_Tfbinde, "Orchard B B. dorsalis train")
gof_test_fbinde = gof_print(test_r1fbinde, pr_nn_1fbinde, "Orchard B B. dorsalis test")
print("Model 4 Keras weights:", nn1fbinde.get_weights())


# =============================================================================
# R lines 430-530: Plots
# =============================================================================

# Orchard A Ceratitis spp.
RSq_fcc_j = r2_score(test_r1fccj.reshape(-1), pr_nn_1fccj.reshape(-1))
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(test_r1fccj, np.round(pr_nn_1fccj, 0), marker="D", s=20)
plt.title("Actual verses predicted population density of Ceratitis spp.", fontsize=8)
plt.ylabel("Predicted population density of Ceratitis spp.")
plt.xlabel("Actual population density of Ceratitis spp.")
plt.axline((0, 0), slope=1, linewidth=2)
plt.text(300, 2000, f"$R^2$ = {RSq_fcc_j:.3f}")
plt.subplot(1, 2, 2)
plt.plot(test_r1fccj, linewidth=2, label="Actual")
plt.plot(pr_nn_1fccj, linewidth=2, label="Predicted")
plt.title("Predicted and actual Ceratitis spp. population densities against time", fontsize=8)
plt.ylabel("Population density of Ceratitis spp.")
plt.xlabel("Time (weeks)")
plt.ylim(-10, 3500)
plt.legend(loc="upper left")
plt.suptitle("Orchard A")
plt.tight_layout()
plt.savefig("plot_orchard_A_ceratitis.png", dpi=300)
plt.close()

# Orchard B Ceratitis spp.
RSq_fcc_nde = r2_score(test_r1fccnde.reshape(-1), pr_nn_1fccnde.reshape(-1))
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(test_r1fccnde, np.round(pr_nn_1fccnde, 0), marker="D", s=20)
plt.title("Actual verses predicted population density of Ceratitis spp.", fontsize=8)
plt.ylabel("Predicted population density of Ceratitis spp.")
plt.xlabel("Actual population density of Ceratitis spp.")
plt.axline((0, 0), slope=1, linewidth=2)
plt.text(400, 1300, f"$R^2$ = {RSq_fcc_nde:.3f}")
plt.subplot(1, 2, 2)
plt.plot(test_r1fccnde, linewidth=2, label="Actual")
plt.plot(pr_nn_1fccnde, linewidth=2, label="Predicted")
plt.title("Predicted and actual Ceratitis spp. population densities against time", fontsize=8)
plt.ylabel("Population density of Ceratitis spp.")
plt.xlabel("Time (weeks)")
plt.ylim(-10, 3500)
plt.legend(loc="upper left")
plt.suptitle("Orchard B")
plt.tight_layout()
plt.savefig("plot_orchard_B_ceratitis.png", dpi=300)
plt.close()

# Orchard A B. dorsalis
RSq_fbi_j = r2_score(test_r1fbij.reshape(-1), pr_nn_1fbij.reshape(-1))
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(test_r1fbij, np.round(pr_nn_1fbij, 0), marker="D", s=20)
plt.title("Actual verses predicted population density of B. dorsalis", fontsize=8)
plt.ylabel("Predicted population density of B. dorsalis")
plt.xlabel("Actual population density of B. dorsalis")
plt.axline((0, 0), slope=1, linewidth=2)
plt.text(50, 400, f"$R^2$ = {RSq_fbi_j:.3f}")
plt.subplot(1, 2, 2)
plt.plot(test_r1fbij, linewidth=2, label="Actual")
plt.plot(pr_nn_1fbij, linewidth=2, label="Predicted")
plt.title("Predicted and actual B. dorsalis. population densities against time", fontsize=8)
plt.ylabel("Population density of B. dorsalis")
plt.xlabel("Time (weeks)")
plt.ylim(10, 600)
plt.legend(loc="upper left")
plt.suptitle("Orchard A")
plt.tight_layout()
plt.savefig("plot_orchard_A_b_dorsalis.png", dpi=300)
plt.close()

# Orchard B B. dorsalis
RSq_fbi_nde = r2_score(test_r1fbinde.reshape(-1), pr_nn_1fbinde.reshape(-1))
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(test_r1fbinde, np.round(pr_nn_1fbinde, 0), marker="D", s=20)
plt.title("Actual verses predicted population density of B. dorsalis", fontsize=8)
plt.ylabel("Predicted population density of B. dorsalis")
plt.xlabel("Actual population density of B. dorsalis")
plt.axline((0, 0), slope=1, linewidth=2)
plt.text(50, 150, f"$R^2$ = {RSq_fbi_nde:.3f}")
plt.subplot(1, 2, 2)
plt.plot(test_r1fbinde, linewidth=2, label="Actual")
plt.plot(pr_nn_1fbinde, linewidth=2, label="Predicted")
plt.title("Predicted and actual B. dorsalis. population densities against time", fontsize=8)
plt.ylabel("Population density of B. dorsalis")
plt.xlabel("Time (weeks)")
plt.ylim(-70, 500)
plt.legend(loc="upper left")
plt.suptitle("Orchard B")
plt.tight_layout()
plt.savefig("plot_orchard_B_b_dorsalis.png", dpi=300)
plt.close()


# =============================================================================
# R lines 532-564: Residual analysis / Durbin-Watson test
# =============================================================================

residuals_fccj = np.subtract(test_r1fccj, pr_nn_1fccj)
residuals_training_fccj = np.subtract(train_r1fccj, pr_nn_1_Tfccj)
model_fccj = residuals_fccj.reshape(-1)
model_training_fccj = residuals_training_fccj.reshape(-1)
print("Durbin-Watson Orchard A Ceratitis test:", durbin_watson(model_fccj))
print("Durbin-Watson Orchard A Ceratitis training:", durbin_watson(model_training_fccj))

residuals_fccnde = np.subtract(test_r1fccnde, pr_nn_1fccnde)
residuals_training_fccnde = np.subtract(train_r1fccnde, pr_nn_1_Tfccnde)
model_fccnde = residuals_fccnde.reshape(-1)
model_training_fccnde = residuals_training_fccnde.reshape(-1)
print("Durbin-Watson Orchard B Ceratitis test:", durbin_watson(model_fccnde))
print("Durbin-Watson Orchard B Ceratitis training:", durbin_watson(model_training_fccnde))

residuals_fbij = np.subtract(test_r1fbij, pr_nn_1fbij)
residuals_training_fbij = np.subtract(train_r1fbij, pr_nn_1_Tfbij)
model_fbij = residuals_fbij.reshape(-1)
model_training_fbij = residuals_training_fbij.reshape(-1)
print("Durbin-Watson Orchard A B. dorsalis test:", durbin_watson(model_fbij))
print("Durbin-Watson Orchard A B. dorsalis training:", durbin_watson(model_training_fbij))

residuals_fbinde = np.subtract(test_r1fbinde, pr_nn_1fbinde)
residuals_training_fbinde = np.subtract(train_r1fbinde, pr_nn_1_Tfbinde)
model_fbinde = residuals_fbinde.reshape(-1)
model_training_fbinde = residuals_training_fbinde.reshape(-1)
print("Durbin-Watson Orchard B B. dorsalis test:", durbin_watson(model_fbinde))
print("Durbin-Watson Orchard B B. dorsalis training:", durbin_watson(model_training_fbinde))


# =============================================================================
# Save summary results
# =============================================================================

results_summary = pd.DataFrame(
    [
        {
            "model": "Orchard A - Ceratitis spp.",
            "r2_train": gof_train_fccj["R2"],
            "rmse_train": gof_train_fccj["RMSE"],
            "mae_train": gof_train_fccj["MAE"],
            "dw_train": durbin_watson(model_training_fccj),
            "r2_test": gof_test_fccj["R2"],
            "rmse_test": gof_test_fccj["RMSE"],
            "mae_test": gof_test_fccj["MAE"],
            "dw_test": durbin_watson(model_fccj),
        },
        {
            "model": "Orchard A - B. dorsalis",
            "r2_train": gof_train_fbij["R2"],
            "rmse_train": gof_train_fbij["RMSE"],
            "mae_train": gof_train_fbij["MAE"],
            "dw_train": durbin_watson(model_training_fbij),
            "r2_test": gof_test_fbij["R2"],
            "rmse_test": gof_test_fbij["RMSE"],
            "mae_test": gof_test_fbij["MAE"],
            "dw_test": durbin_watson(model_fbij),
        },
        {
            "model": "Orchard B - Ceratitis spp.",
            "r2_train": gof_train_fccnde["R2"],
            "rmse_train": gof_train_fccnde["RMSE"],
            "mae_train": gof_train_fccnde["MAE"],
            "dw_train": durbin_watson(model_training_fccnde),
            "r2_test": gof_test_fccnde["R2"],
            "rmse_test": gof_test_fccnde["RMSE"],
            "mae_test": gof_test_fccnde["MAE"],
            "dw_test": durbin_watson(model_fccnde),
        },
        {
            "model": "Orchard B - B. dorsalis",
            "r2_train": gof_train_fbinde["R2"],
            "rmse_train": gof_train_fbinde["RMSE"],
            "mae_train": gof_train_fbinde["MAE"],
            "dw_train": durbin_watson(model_training_fbinde),
            "r2_test": gof_test_fbinde["R2"],
            "rmse_test": gof_test_fbinde["RMSE"],
            "mae_test": gof_test_fbinde["MAE"],
            "dw_test": durbin_watson(model_fbinde),
        },
    ]
)

results_summary.to_csv("fnn_keras_cpu_line_by_line_results.csv", index=False)
print("Saved: fnn_keras_cpu_line_by_line_results.csv")
print("Saved plots: membership_grades.png and four prediction figures")
