"""
=============================================================================
  TESLA -- Long Only Trading Strategy with Machine Learning
  ---------------------------------------------------------
  Course: Introduction to Machine Learning in Finance (IMAFA)
  Asset : TESLA
  Rule  : LONG only -- Long (buy/hold) or Flat (out of market)

  Methodology (course presentation):
    1.  Data loading & cleaning
    2.  Feature engineering (transformations on Close price)
    3.  Labelling (forward returns -> binary)
    4.  Train / Validation / Test split (no shuffle)
    5.  Baseline LogisticRegression
    6.  Cross-validation (TimeSeriesSplit)
    7.  Optuna hyperparameter optimisation
    8.  SHAP interpretability
    9.  Feature selection (parsimony / elbow)
    10. Benchmark vs DummyClassifier
    11. Out-of-sample back-test (Long Only)
    12. Visualisation
=============================================================================
"""

import warnings, os
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, recall_score, f1_score,
    ConfusionMatrixDisplay, roc_curve, auc, precision_score,
    balanced_accuracy_score
)
from sklearn.preprocessing import StandardScaler

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import shap

DATA_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TESLA.csv")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================================================
# 1. DATA LOADING & CLEANING
# ==========================================================================
print("=" * 70)
print("1. DATA LOADING & CLEANING")
print("=" * 70)

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df[["Date", "Close"]].copy()
df.sort_values("Date", inplace=True)
df.reset_index(drop=True, inplace=True)
df["Close"].ffill(inplace=True)
df.dropna(subset=["Close"], inplace=True)
df["Return"] = df["Close"].pct_change()

print(f"  {len(df)} rows | {df['Date'].iloc[0].date()} -> {df['Date'].iloc[-1].date()}")

# ==========================================================================
# 2. FEATURE ENGINEERING  (many transformations on Close price)
# ==========================================================================
print("\n" + "=" * 70)
print("2. FEATURE ENGINEERING")
print("=" * 70)

# -- Z-scores at multiple horizons
for w in [5, 10, 21, 63]:
    rm = df["Close"].rolling(w).mean()
    rs = df["Close"].rolling(w).std()
    df[f"Zscore_{w}"] = (df["Close"] - rm) / rs

# -- Moving averages on returns
for w in [5, 10, 21, 50]:
    df[f"SMA_ret_{w}"] = df["Return"].rolling(w).mean()

# -- Moving average crossover signals
df["Cross_5_21"]  = np.where(df["SMA_ret_5"]  > df["SMA_ret_21"], 1, 0)
df["Cross_10_50"] = np.where(df["SMA_ret_10"] > df["SMA_ret_50"], 1, 0)

# -- RSI (14-day)
delta = df["Close"].diff()
gain  = delta.clip(lower=0).rolling(14).mean()
loss  = (-delta.clip(upper=0)).rolling(14).mean()
df["RSI_14"] = 100 - (100 / (1 + gain / loss))

# -- MACD (12/26/9)
ema12 = df["Close"].ewm(span=12).mean()
ema26 = df["Close"].ewm(span=26).mean()
macd_line = ema12 - ema26
macd_signal = macd_line.ewm(span=9).mean()
df["MACD_diff"] = macd_line - macd_signal  # histogram
df["MACD_norm"] = df["MACD_diff"] / df["Close"]  # normalised

# -- Momentum / Rate of Change
for w in [5, 10, 21]:
    df[f"Momentum_{w}"] = df["Close"].pct_change(w)

# -- Volatility at multiple horizons
for w in [10, 21, 63]:
    df[f"Vol_{w}"] = df["Return"].rolling(w).std()

# -- Bollinger Band width & position
rm21 = df["Close"].rolling(21).mean()
rs21 = df["Close"].rolling(21).std()
df["BB_width"] = (2 * rs21) / rm21
df["BB_pos"]   = (df["Close"] - (rm21 - 2*rs21)) / (4*rs21)  # 0-1 position

# -- Price relative to moving averages
for w in [21, 50]:
    df[f"Price_vs_SMA{w}"] = df["Close"] / df["Close"].rolling(w).mean() - 1

# -- Z-score on returns
ret_m = df["Return"].rolling(21).mean()
ret_s = df["Return"].rolling(21).std()
df["Zscore_ret_21"] = (df["Return"] - ret_m) / ret_s

FEATURE_COLS = [
    "Zscore_5", "Zscore_10", "Zscore_21", "Zscore_63",
    "SMA_ret_5", "SMA_ret_10", "SMA_ret_21", "SMA_ret_50",
    "Cross_5_21", "Cross_10_50",
    "RSI_14", "MACD_norm",
    "Momentum_5", "Momentum_10", "Momentum_21",
    "Vol_10", "Vol_21", "Vol_63",
    "BB_width", "BB_pos",
    "Price_vs_SMA21", "Price_vs_SMA50",
    "Zscore_ret_21"
]
print(f"  Created {len(FEATURE_COLS)} features")

# ==========================================================================
# 3. LABELLING -- percentile-based for cleaner signal
# ==========================================================================
print("\n" + "=" * 70)
print("3. LABELLING")
print("=" * 70)

FWD_DAYS = 10
df["Fwd_Ret"] = df["Close"].pct_change(FWD_DAYS).shift(-FWD_DAYS)

# Compute threshold on training-period-only data to avoid look-ahead bias
# We'll use a simple >0 cut but smooth it with the 10-day horizon for more signal
df["Label"] = (df["Fwd_Ret"] > 0).astype(int)  # 1=Long, 0=Flat

df.dropna(subset=FEATURE_COLS + ["Label", "Fwd_Ret"], inplace=True)
# Replace any infinities
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(subset=FEATURE_COLS, inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"  Forward horizon: {FWD_DAYS} days")
print(f"  Labels: {dict(df['Label'].value_counts())}")
print(f"  {len(df)} usable rows")

# ==========================================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ==========================================================================
print("\n" + "=" * 70)
print("4. DATA SPLIT (60 / 20 / 20 -- no shuffle)")
print("=" * 70)

X     = df[FEATURE_COLS].values
y     = df["Label"].values
dates = df["Date"].values

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.20, shuffle=False)
dates_trainval = dates[:len(y_trainval)]
dates_test     = dates[len(y_trainval):]

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, shuffle=False)
dates_train = dates_trainval[:len(y_train)]
dates_val   = dates_trainval[len(y_train):]

print(f"  Train : {len(y_train)} ({dates_train[0].astype('M8[D]')} -> {dates_train[-1].astype('M8[D]')})"
      f"  Long={y_train.mean():.1%}")
print(f"  Val   : {len(y_val)} ({dates_val[0].astype('M8[D]')} -> {dates_val[-1].astype('M8[D]')})"
      f"  Long={y_val.mean():.1%}")
print(f"  Test  : {len(y_test)} ({dates_test[0].astype('M8[D]')} -> {dates_test[-1].astype('M8[D]')})"
      f"  Long={y_test.mean():.1%}")

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

# ==========================================================================
# 5. BASELINE
# ==========================================================================
print("\n" + "=" * 70)
print("5. BASELINE -- LogisticRegression (balanced)")
print("=" * 70)

lr = LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
lr.fit(X_train_sc, y_train)

for name, Xs, ys in [("Train", X_train_sc, y_train), ("Val", X_val_sc, y_val)]:
    pred = lr.predict(Xs)
    print(f"\n  [{name}] Recall={recall_score(ys,pred):.4f} "
          f"Precision={precision_score(ys,pred):.4f} "
          f"F1={f1_score(ys,pred):.4f} BalAcc={balanced_accuracy_score(ys,pred):.4f}")
    print(classification_report(ys, pred, target_names=["Flat(0)", "Long(1)"], digits=3))

# ==========================================================================
# 6. CROSS-VALIDATION
# ==========================================================================
print("\n" + "=" * 70)
print("6. CROSS-VALIDATION (TimeSeriesSplit, 5 folds)")
print("=" * 70)

tscv = TimeSeriesSplit(n_splits=5)
for metric_name in ["recall", "f1", "balanced_accuracy", "roc_auc"]:
    cv = cross_val_score(lr, X_train_sc, y_train, cv=tscv, scoring=metric_name)
    print(f"  {metric_name:20s}: {np.round(cv, 4)}  Mean={cv.mean():.4f}")

# ==========================================================================
# 7. OPTUNA
# ==========================================================================
print("\n" + "=" * 70)
print("7. OPTUNA -- Hyperparameter Optimisation (150 trials)")
print("=" * 70)


def optuna_objective(trial):
    """Maximize ROC AUC via TimeSeriesSplit -- best metric for ranking quality."""
    mn = trial.suggest_categorical("clf", [
        "LogisticRegression", "RandomForest", "GradientBoosting", "KNeighbors"
    ])

    if mn == "LogisticRegression":
        model = LogisticRegression(
            C=trial.suggest_float("lr_C", 0.01, 100.0, log=True),
            penalty=trial.suggest_categorical("lr_p", ["l1", "l2"]),
            solver="saga", max_iter=2000, random_state=42,
            class_weight="balanced")

    elif mn == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("rf_n", 100, 500),
            max_depth=trial.suggest_int("rf_d", 2, 8),
            min_samples_leaf=trial.suggest_int("rf_l", 10, 80),
            class_weight="balanced", random_state=42, n_jobs=-1)

    elif mn == "GradientBoosting":
        model = GradientBoostingClassifier(
            n_estimators=trial.suggest_int("gb_n", 50, 400),
            max_depth=trial.suggest_int("gb_d", 2, 5),
            learning_rate=trial.suggest_float("gb_lr", 0.005, 0.3, log=True),
            min_samples_leaf=trial.suggest_int("gb_l", 10, 80),
            subsample=trial.suggest_float("gb_ss", 0.6, 1.0),
            random_state=42)

    else:
        model = KNeighborsClassifier(
            n_neighbors=trial.suggest_int("kn_k", 10, 100),
            weights=trial.suggest_categorical("kn_w", ["uniform", "distance"]))

    tscv_i = TimeSeriesSplit(n_splits=3)
    aucs = []
    for tr, va in tscv_i.split(X_train_sc):
        model.fit(X_train_sc[tr], y_train[tr])
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_train_sc[va])[:, 1]
        elif hasattr(model, "decision_function"):
            proba = model.decision_function(X_train_sc[va])
        else:
            proba = model.predict(X_train_sc[va]).astype(float)
        fpr, tpr, _ = roc_curve(y_train[va], proba)
        aucs.append(auc(fpr, tpr))
    return np.mean(aucs)


study = optuna.create_study(direction="maximize", study_name="TESLA_LongOnly")
study.optimize(optuna_objective, n_trials=150, show_progress_bar=False)

print(f"  Best AUC (CV) : {study.best_trial.value:.4f}")
print(f"  Best params   : {study.best_trial.params}")

# -- Rebuild best model
bp = study.best_trial.params
best_classifier = bp["clf"]

if best_classifier == "LogisticRegression":
    best_model = LogisticRegression(
        C=bp["lr_C"], penalty=bp["lr_p"], solver="saga",
        max_iter=2000, random_state=42, class_weight="balanced")
elif best_classifier == "RandomForest":
    best_model = RandomForestClassifier(
        n_estimators=bp["rf_n"], max_depth=bp["rf_d"],
        min_samples_leaf=bp.get("rf_l", 10),
        class_weight="balanced", random_state=42, n_jobs=-1)
elif best_classifier == "GradientBoosting":
    best_model = GradientBoostingClassifier(
        n_estimators=bp["gb_n"], max_depth=bp["gb_d"],
        learning_rate=bp["gb_lr"], min_samples_leaf=bp.get("gb_l", 10),
        subsample=bp.get("gb_ss", 0.8), random_state=42)
else:
    best_model = KNeighborsClassifier(
        n_neighbors=bp["kn_k"], weights=bp["kn_w"])

best_model.fit(X_train_sc, y_train)

print(f"\n  Best model: {best_classifier}")
for name, Xs, ys in [("Train", X_train_sc, y_train), ("Val", X_val_sc, y_val),
                      ("Test", X_test_sc, y_test)]:
    pred = best_model.predict(Xs)
    # AUC
    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(Xs)[:, 1]
    elif hasattr(best_model, "decision_function"):
        proba = best_model.decision_function(Xs)
    else:
        proba = pred.astype(float)
    fp, tp, _ = roc_curve(ys, proba)
    a = auc(fp, tp)
    n1 = pred.sum(); n0 = len(pred) - n1
    print(f"  [{name}] AUC={a:.4f} Recall={recall_score(ys,pred):.4f} "
          f"F1={f1_score(ys,pred):.4f} Pred:{n1}L/{n0}F")

# ==========================================================================
# 8. SHAP
# ==========================================================================
print("\n" + "=" * 70)
print("8. SHAP -- Feature Interpretability")
print("=" * 70)

if best_classifier in ("RandomForest", "GradientBoosting"):
    explainer   = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_val_sc)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values
    shap_data = X_val_sc
    print("  TreeExplainer (instant)")
elif best_classifier == "LogisticRegression":
    explainer = shap.LinearExplainer(best_model, X_train_sc)
    shap_vals = explainer.shap_values(X_val_sc)
    shap_data = X_val_sc
    print("  LinearExplainer (fast)")
else:
    bg = shap.sample(pd.DataFrame(X_train_sc, columns=FEATURE_COLS), 50)
    explainer = shap.KernelExplainer(best_model.predict, bg)
    shap_vals = explainer.shap_values(X_val_sc[:50])
    shap_data = X_val_sc[:50]
    print("  KernelExplainer (50 samples)")

mean_abs_shap = np.abs(shap_vals).mean(axis=0)
feature_importance = pd.Series(mean_abs_shap, index=FEATURE_COLS).sort_values(ascending=False)
print("  Top features:")
for feat, imp in feature_importance.head(10).items():
    print(f"    {feat:20s}  {imp:.6f}")

# ==========================================================================
# 9. FEATURE SELECTION
# ==========================================================================
print("\n" + "=" * 70)
print("9. FEATURE SELECTION -- Elbow Method")
print("=" * 70)

total_imp = feature_importance.sum()
if total_imp > 0:
    cum_imp = feature_importance.cumsum() / total_imp
    n_top = (cum_imp <= 0.90).sum() + 1
    n_top = min(n_top, len(FEATURE_COLS))
    top_features = feature_importance.index[:n_top].tolist()
    print(f"  Keeping top {n_top} features (>=90%): {top_features}")

    top_idx = [FEATURE_COLS.index(f) for f in top_features]
    mdl_p = type(best_model)(**best_model.get_params())
    mdl_p.fit(X_train_sc[:, top_idx], y_train)
    for name, Xs, ys in [("Train", X_train_sc, y_train), ("Val", X_val_sc, y_val)]:
        pred = mdl_p.predict(Xs[:, top_idx])
        print(f"  [{name}] Parsimonious: Recall={recall_score(ys,pred):.4f} F1={f1_score(ys,pred):.4f}")
else:
    top_features = FEATURE_COLS
    print("  Skipping (all importances zero).")

# ==========================================================================
# 10. BENCHMARK
# ==========================================================================
print("\n" + "=" * 70)
print("10. BENCHMARK -- DummyClassifier")
print("=" * 70)

dummy = DummyClassifier(strategy="stratified", random_state=42)
dummy.fit(X_train_sc, y_train)

for name, Xs, ys in [("Train", X_train_sc, y_train), ("Val", X_val_sc, y_val),
                      ("Test", X_test_sc, y_test)]:
    d_pred = dummy.predict(Xs); b_pred = best_model.predict(Xs)
    print(f"  [{name}]  Dummy F1={f1_score(ys,d_pred,zero_division=0):.4f} "
          f"BalAcc={balanced_accuracy_score(ys,d_pred):.4f} | "
          f"Model F1={f1_score(ys,b_pred):.4f} "
          f"BalAcc={balanced_accuracy_score(ys,b_pred):.4f}")

# ==========================================================================
# 11. BACK-TEST
# ==========================================================================
print("\n" + "=" * 70)
print("11. BACK-TEST -- Out-of-Sample (Long Only)")
print("=" * 70)

scaler_full    = StandardScaler()
X_trainval_sc2 = scaler_full.fit_transform(X_trainval)
X_test_sc2     = scaler_full.transform(X_test)

mdl_final = type(best_model)(**best_model.get_params())
mdl_final.fit(X_trainval_sc2, y_trainval)

# Get probabilities and use optimized threshold
if hasattr(mdl_final, "predict_proba"):
    test_proba = mdl_final.predict_proba(X_test_sc2)[:, 1]
elif hasattr(mdl_final, "decision_function"):
    test_proba = mdl_final.decision_function(X_test_sc2)
else:
    test_proba = mdl_final.predict(X_test_sc2).astype(float)

# Find optimal threshold on validation set
if hasattr(best_model, "predict_proba"):
    val_proba = best_model.predict_proba(X_val_sc)[:, 1]
elif hasattr(best_model, "decision_function"):
    val_proba = best_model.decision_function(X_val_sc)
else:
    val_proba = best_model.predict(X_val_sc).astype(float)

fpr_v, tpr_v, thresholds_v = roc_curve(y_val, val_proba)
# Youden's J statistic: optimal point on ROC
j_scores = tpr_v - fpr_v
best_threshold_idx = np.argmax(j_scores)
optimal_threshold = thresholds_v[best_threshold_idx]
print(f"  Optimal threshold (Youden's J on val): {optimal_threshold:.4f}")
print(f"  At this threshold: TPR={tpr_v[best_threshold_idx]:.4f}, FPR={fpr_v[best_threshold_idx]:.4f}")

# Use default 0.5 for one strategy and optimal for another
test_preds_default  = (test_proba >= 0.5).astype(int)
test_preds_optimal  = (test_proba >= optimal_threshold).astype(int)

# Use the optimal threshold strategy
test_preds = test_preds_optimal

bt = pd.DataFrame({"Date": dates_test, "Prediction": test_preds})
bt["Date"] = pd.to_datetime(bt["Date"])
test_df = df.iloc[len(y_trainval):].reset_index(drop=True)
bt["TESLA_Return"] = test_df["Return"].values

# Shift prediction by 1 day
bt["Signal"] = bt["Prediction"].shift(1)
bt.dropna(subset=["Signal", "TESLA_Return"], inplace=True)
bt["Signal"] = bt["Signal"].astype(int)

bt["Strat_Ret"] = bt["Signal"] * bt["TESLA_Return"]
bt["BH_Ret"]    = bt["TESLA_Return"]
bt["Eq_Strat"]  = (1 + bt["Strat_Ret"]).cumprod()
bt["Eq_BH"]     = (1 + bt["BH_Ret"]).cumprod()

n_long = (bt["Signal"] == 1).sum()
n_flat = (bt["Signal"] == 0).sum()
n_tot  = n_long + n_flat
print(f"  Signals: {n_long} Long ({n_long/n_tot:.1%}), {n_flat} Flat ({n_flat/n_tot:.1%})")


def calc_metrics(rets, label):
    eq  = (1 + rets).cumprod()
    tot = eq.iloc[-1] - 1
    ny  = len(rets) / 252
    ar  = (1+tot)**(1/max(ny,0.01))-1 if tot > -1 else -0.99
    av  = rets.std() * np.sqrt(252)
    sr  = ar / av if av > 0 else 0
    pk  = eq.cummax(); mdd = ((eq-pk)/pk).min()
    pl  = (bt["Signal"]==1).mean() if "Strat" in label else 1.0
    return {"tr": f"{tot:.2%}", "ar": f"{ar:.2%}", "av": f"{av:.2%}",
            "sr": f"{sr:.2f}", "md": f"{mdd:.2%}", "pl": f"{pl:.1%}"}


ms = calc_metrics(bt["Strat_Ret"], "ML Strat")
mb = calc_metrics(bt["BH_Ret"],    "Buy&Hold")

print(f"\n  {'Metric':<20s}  {'ML Long Only':>14s}  {'Buy & Hold':>14s}")
print("  " + "-" * 52)
for k,lbl in [("tr","Total Return"),("ar","Ann. Return"),("av","Ann. Vol"),
              ("sr","Sharpe"),("md","Max Drawdown"),("pl","% Long")]:
    print(f"  {lbl:<20s}  {ms[k]:>14s}  {mb[k]:>14s}")

# ==========================================================================
# 12. PLOTS
# ==========================================================================
print("\n" + "=" * 70)
print("12. GENERATING PLOTS")
print("=" * 70)

plt.rcParams.update({"figure.figsize": (14,6), "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 11})

# 1 -- Close Price & Labels
fig, ax = plt.subplots(figsize=(14,6))
ax.plot(df["Date"], df["Close"], color="steelblue", lw=1, label="Close")
ax.fill_between(df["Date"], df["Close"].min(), df["Close"].max(),
                where=(df["Label"]==0), alpha=0.10, color="red", label="Flat")
ax.set_title("TESLA -- Close Price & Labels", fontweight="bold", fontsize=14)
ax.set_xlabel("Date"); ax.set_ylabel("Price ($)"); ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"01_tesla_close_price.png"), dpi=150)
plt.close(fig); print("  [OK] 01")

# 2 -- Feature distributions
ncols=4; nrows=(len(FEATURE_COLS)+3)//4
fig, axes = plt.subplots(nrows, ncols, figsize=(16,3*nrows))
axes = axes.flatten()
for i,c in enumerate(FEATURE_COLS):
    axes[i].hist(df[c].dropna(), bins=50, color="steelblue", alpha=0.7, edgecolor="white")
    axes[i].set_title(c, fontsize=9)
for j in range(i+1,len(axes)): axes[j].set_visible(False)
fig.suptitle("Feature Distributions", fontweight="bold", fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"02_feature_distributions.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("  [OK] 02")

# 3 -- Confusion Matrices
fig, axes = plt.subplots(1,3, figsize=(16,4.5))
for i,(nm,Xs,ys) in enumerate([("Train",X_train_sc,y_train),
                                ("Val",X_val_sc,y_val),("Test",X_test_sc,y_test)]):
    p = best_model.predict(Xs)
    ConfusionMatrixDisplay(confusion_matrix(ys,p),
        display_labels=["Flat","Long"]).plot(ax=axes[i], cmap="Blues", colorbar=False)
    axes[i].set_title(f"{nm}\nRec={recall_score(ys,p):.0%} F1={f1_score(ys,p):.0%}",
                      fontweight="bold")
fig.suptitle("Confusion Matrices", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"03_confusion_matrix.png"), dpi=150)
plt.close(fig); print("  [OK] 03")

# 4 -- ROC Curve (train + val + test)
fig, ax = plt.subplots(figsize=(7,6))
for nm, Xs, ys, col in [("Train",X_train_sc,y_train,"gray"),
                         ("Val",X_val_sc,y_val,"steelblue"),
                         ("Test",X_test_sc,y_test,"crimson")]:
    if hasattr(best_model, "predict_proba"):
        yp = best_model.predict_proba(Xs)[:,1]
    elif hasattr(best_model, "decision_function"):
        yp = best_model.decision_function(Xs)
    else:
        yp = best_model.predict(Xs).astype(float)
    fp,tp,_ = roc_curve(ys, yp); a = auc(fp,tp)
    ax.plot(fp, tp, color=col, lw=2, label=f"{nm} AUC={a:.3f}")
ax.plot([0,1],[0,1],"k--",lw=1,label="Random (0.5)")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("ROC Curves", fontweight="bold", fontsize=14)
ax.legend(loc="lower right"); fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"04_roc_curve.png"), dpi=150)
plt.close(fig); print("  [OK] 04")

# 5 -- Optuna
fig, ax = plt.subplots(figsize=(12,5))
tn = [t.number for t in study.trials]; tv = [t.value for t in study.trials]
ax.plot(tn, tv, "o", ms=3, alpha=0.5, color="steelblue", label="Trial AUC")
ax.plot(tn, pd.Series(tv).cummax(), color="crimson", lw=2, label="Best")
ax.set_xlabel("Trial"); ax.set_ylabel("ROC AUC (CV)")
ax.set_title("Optuna History", fontweight="bold", fontsize=14)
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"05_optuna_optimization.png"), dpi=150)
plt.close(fig); print("  [OK] 05")

# 6 -- SHAP
if total_imp > 0:
    plt.figure(figsize=(10,7))
    shap.summary_plot(shap_vals, features=shap_data, feature_names=FEATURE_COLS, show=False)
    plt.title("SHAP Summary", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR,"06_shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close("all"); print("  [OK] 06")

# 7 -- Feature importance
fig, ax = plt.subplots(figsize=(10,7))
feature_importance.plot.barh(ax=ax, color="steelblue", edgecolor="white")
ax.invert_yaxis(); ax.set_xlabel("Mean |SHAP|")
ax.set_title("Feature Importance", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"07_feature_importance.png"), dpi=150)
plt.close(fig); print("  [OK] 07")

# 8 -- Equity Curves
fig, ax = plt.subplots(figsize=(14,6))
ax.plot(bt["Date"], bt["Eq_BH"],    color="gray",     lw=1.5, label="Buy & Hold")
ax.plot(bt["Date"], bt["Eq_Strat"], color="steelblue", lw=2,   label="ML Long Only")
ax.axhline(1, color="black", lw=0.5, ls="--")
ax.set_title("Back-test -- Equity Curves (Out-of-Sample)", fontweight="bold", fontsize=14)
ax.set_xlabel("Date"); ax.set_ylabel("Equity ($1)")
ax.legend(fontsize=12); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"08_equity_curve.png"), dpi=150)
plt.close(fig); print("  [OK] 08")

# 9 -- Performance Table
fig, ax = plt.subplots(figsize=(10,3)); ax.axis("off")
td = []
for k,lbl in [("tr","Total Return"),("ar","Ann. Return"),("av","Ann. Vol"),
              ("sr","Sharpe"),("md","Max Drawdown"),("pl","% Long")]:
    td.append([lbl, ms[k], mb[k]])
tb = ax.table(cellText=td, colLabels=["Metric","ML Long Only","Buy & Hold"],
              loc="center", cellLoc="center", colColours=["steelblue"]*3)
tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1,1.5)
for j in range(3): tb[0,j].set_text_props(color="white", fontweight="bold")
ax.set_title("Performance Summary", fontweight="bold", fontsize=14, pad=20)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"09_performance_summary.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("  [OK] 09")

# ==========================================================================
print("\n" + "=" * 70)
print("ALL DONE -- TESLA Long Only ML Strategy")
print("=" * 70)
best_pred = best_model.predict(X_test_sc)
if hasattr(best_model, "predict_proba"):
    best_proba = best_model.predict_proba(X_test_sc)[:, 1]
else:
    best_proba = best_pred.astype(float)
fp_t, tp_t, _ = roc_curve(y_test, best_proba)
test_auc = auc(fp_t, tp_t)
print(f"  Best model   : {best_classifier}")
print(f"  Test AUC     : {test_auc:.4f}")
print(f"  Test Recall  : {recall_score(y_test, best_pred):.4f}")
print(f"  Test F1      : {f1_score(y_test, best_pred):.4f}")
print(f"  Plots in     : {OUTPUT_DIR}")
print("=" * 70)
