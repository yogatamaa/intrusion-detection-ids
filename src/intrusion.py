import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.neural_network import MLPClassifier

# 1. Load data
df_train = pd.read_csv("data/Train_data.csv")
df_test = pd.read_csv("data/test_data.csv")
if "Unnamed: 0" in df_test.columns:
    df_test = df_test.drop("Unnamed: 0", axis=1)

print("Train shape:", df_train.shape, "| Test shape:", df_test.shape)

# 2. Pisahkan fitur (X) dan target (Y)
X_train = df_train.drop("xAttack", axis=1).copy()
Y_train = df_train["xAttack"].copy()
X_test = df_test.drop("xAttack", axis=1).copy()
Y_test = df_test["xAttack"].copy()

print("Kelas unik xAttack:", Y_train.unique())

# 3. Encoding kategorikal (fit pada train, transform pada test)
le_proto = LabelEncoder()
X_train["protocol_type"] = le_proto.fit_transform(X_train["protocol_type"])
X_test["protocol_type"] = le_proto.transform(X_test["protocol_type"])

le_target = LabelEncoder()
Y_train = le_target.fit_transform(Y_train)
Y_test = le_target.transform(Y_test)

# 4. Seleksi Fitur Tahap 1: Standard Deviation
con_list = [
    "protocol_type", "service", "flag", "land",
    "logged_in", "su_attempted", "is_host_login", "is_guest_login",
]
con_train = X_train.drop(columns=con_list, errors="ignore")
print("\n10 Fitur kontinu dengan std terkecil:")
print(con_train.std(axis=0).nsmallest(10))

# Hapus num_outbound_cmds (std = 0)
X_train = X_train.drop(["num_outbound_cmds"], axis=1)
X_test = X_test.drop(["num_outbound_cmds"], axis=1)

stdrop_list = [
    "urgent", "num_shells", "root_shell",
    "num_failed_logins", "num_access_files", "dst_host_srv_diff_host_rate",
    "diff_srv_rate", "dst_host_diff_srv_rate", "wrong_fragment",
]
X_train_stdrop = X_train.drop(stdrop_list, axis=1)
X_test_stdrop = X_test.drop(stdrop_list, axis=1)

# 5. Inisialisasi model (kompatibel scikit-learn modern)
def build_models():
    return {
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=100,
            learning_rate=1.0,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=10,
            criterion="entropy",
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=10,
            criterion="gini",
            max_features="sqrt",
            bootstrap=False,
            random_state=42,
        ),
        "GradientBoost": GradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.1,
            n_estimators=200,
            max_features="sqrt",
            random_state=42,
        ),
    }

# Tahap First Model (40 fitur) & ambil feature_importances_
print("\n--- First Model (40 fitur) ---")
lr1 = LinearRegression().fit(X_train, Y_train)
print(f"LinearRegression (R2): {lr1.score(X_test, Y_test):.6f}")

first_models = build_models()
importances = {}
for name, model in first_models.items():
    model.fit(X_train, Y_train)
    score = model.score(X_test, Y_test)
    importances[name] = model.feature_importances_
    print(f"{name}: {score:.6f} ({score*100:.2f}%)")

feature_df = pd.DataFrame(importances, index=X_train.columns)
selected_cols = pd.concat([
    feature_df.nlargest(12, col) for col in first_models.keys()
]).drop_duplicates().index.tolist()

print(f"\nJumlah fitur terpilih dari Ensemble: {len(selected_cols)}")

# Tahap Second Model (stdrop, 31 fitur)
print("\n--- Second Model (stdrop, 31 fitur) ---")
for name, model in build_models().items():
    model.fit(X_train_stdrop, Y_train)
    score = model.score(X_test_stdrop, Y_test)
    print(f"{name}: {score:.6f} ({score*100:.2f}%)")

# 6. Seleksi Fitur Tahap 3: Correlation Drop (19 fitur)
X_train_ens = X_train[selected_cols]
X_test_ens = X_test[selected_cols]

drop_corr = [c for c in ["flag", "dst_host_serror_rate", "serror_rate"] if c in X_train_ens.columns]
X_train_cordrop = X_train_ens.drop(columns=drop_corr)
X_test_cordrop = X_test_ens.drop(columns=drop_corr)
print(f"\nJumlah fitur akhir (cordrop): {X_train_cordrop.shape[1]}")

# 7. Evaluasi Final Model (cordrop)
print("\n--- Final Model (cordrop) ---")
lr_final = LinearRegression().fit(X_train_cordrop, Y_train)
print(f"LinearRegression (R2): {lr_final.score(X_test_cordrop, Y_test):.6f}")

for name, model in build_models().items():
    model.fit(X_train_cordrop, Y_train)
    score = model.score(X_test_cordrop, Y_test)
    print(f"{name}: {score:.6f} ({score*100:.2f}%)")

mlp = MLPClassifier(
    hidden_layer_sizes=(1000, 300, 300),
    solver="adam",
    shuffle=False,
    tol=0.0001,
    random_state=42,
)
mlp.fit(X_train_cordrop, Y_train)
mlp_score = mlp.score(X_test_cordrop, Y_test)
print(f"MLPClassifier: {mlp_score:.6f} ({mlp_score*100:.2f}%)")