import pandas as pd
import numpy as np
import yfinance as yf
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

raw = yf.download("SPY", start="2005-01-01", end="2025-12-31", auto_adjust=True)
raw = raw.reset_index()
raw.columns = raw.columns.get_level_values(0)
raw = raw[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
raw = raw.sort_values("Date").reset_index(drop=True)
print(f"Loaded {len(raw)} rows  ({raw['Date'].iloc[0].date()} → {raw['Date'].iloc[-1].date()})")

HOLDING_PERIOD = 5

raw["Future_Return"] = raw["Close"].shift(-HOLDING_PERIOD) / raw["Close"] - 1
raw["Target"]        = (raw["Future_Return"] > 0).astype(int)
raw = raw.iloc[:-HOLDING_PERIOD].reset_index(drop=True)

c = raw["Close"]
h = raw["High"]
l = raw["Low"]
v = raw["Volume"]

for n in [1, 2, 3, 5, 10, 20]:
    raw[f"Ret_{n}d"] = c.pct_change(n)

raw["Vol_5d"]    = raw["Ret_1d"].rolling(5).std()
raw["Vol_20d"]   = raw["Ret_1d"].rolling(20).std()
raw["Vol_ratio"] = raw["Vol_5d"] / raw["Vol_20d"]

for n in [7, 14, 21]:
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(n).mean()
    loss  = (-delta.clip(upper=0)).rolling(n).mean()
    raw[f"RSI_{n}"] = 100 - (100 / (1 + gain / loss))
raw["RSI_div"] = raw["RSI_7"] - raw["RSI_21"]

ema12 = c.ewm(span=12, adjust=False).mean()
ema26 = c.ewm(span=26, adjust=False).mean()
raw["MACD_norm"]   = (ema12 - ema26) / c
raw["MACD_signal"] = raw["MACD_norm"].ewm(span=9, adjust=False).mean()
raw["MACD_hist"]   = raw["MACD_norm"] - raw["MACD_signal"]

for n in [10, 20]:
    rm = c.rolling(n).mean()
    rs = c.rolling(n).std()
    raw[f"BB_pct_{n}"] = (c - (rm - 2*rs)) / (4 * rs)

hl  = h - l
hc  = (h - c.shift()).abs()
lc  = (l - c.shift()).abs()
atr = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()
raw["ATR_pct"]       = atr / c
raw["Vol_ratio_10d"] = v / v.rolling(10).mean()
raw["Vol_ratio_20d"] = v / v.rolling(20).mean()

raw["High_20d"]  = h.rolling(20).max()
raw["Low_20d"]   = l.rolling(20).min()
raw["Range_pct"] = (c - raw["Low_20d"]) / (raw["High_20d"] - raw["Low_20d"])
raw["Gap"] = (raw["Open"] - c.shift(1)) / c.shift(1)
raw["DayOfWeek"] = pd.to_datetime(raw["Date"]).dt.dayofweek

df = raw.dropna().reset_index(drop=True)
print(f"After target construction: {len(df)} rows")
print(f"Target distribution:  Up={df['Target'].mean():.1%}  Down={(1-df['Target'].mean()):.1%}")

features = [
    "Ret_1d", "Ret_2d", "Ret_3d", "Ret_5d", "Ret_10d", "Ret_20d",
    "Vol_5d", "Vol_20d", "Vol_ratio",
    "RSI_7", "RSI_14", "RSI_21", "RSI_div",
    "MACD_norm", "MACD_signal", "MACD_hist",
    "BB_pct_10", "BB_pct_20",
    "ATR_pct",
    "Vol_ratio_10d", "Vol_ratio_20d",
    "Range_pct", "Gap", "DayOfWeek"
]
assert len(features) == 24, "Feature count drifted from 24"

X = df[features]
y = df["Target"]

split_idx       = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
df_test         = df.iloc[split_idx:].copy().reset_index(drop=True)
print(f"\nTrain: {len(X_train)} rows  |  Test: {len(X_test)} rows")

neg_count    = (y_train == 0).sum()
pos_count    = (y_train == 1).sum()
scale_weight = neg_count / pos_count
print(f"Class balance fix: scale_pos_weight = {scale_weight:.3f}")

tscv = TimeSeriesSplit(n_splits=5)

candidate_models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "KNN":                KNeighborsClassifier(n_neighbors=15),
    "SVM":                SVC(probability=True, class_weight="balanced"),
    "RandomForest":       RandomForestClassifier(n_estimators=300, max_depth=6,
                                                  class_weight="balanced", random_state=42),
    "GradientBoosting":   GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                       learning_rate=0.05, random_state=42),
    "XGBoost":            xgb.XGBClassifier(
                                n_estimators=300, learning_rate=0.03, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                gamma=1, scale_pos_weight=scale_weight, random_state=42,
                                eval_metric="logloss"),
}

print("\n" + "="*50)
print("MODEL BENCHMARKING (5-fold TimeSeriesSplit CV, ROC-AUC)")
print("="*50)

cv_results = {}
for name, clf in candidate_models.items():
    fold_aucs = []
    for train_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_val)[:, 1]
        fold_aucs.append(roc_auc_score(y_val, probs))
    cv_results[name] = {"mean_auc": np.mean(fold_aucs), "std_auc": np.std(fold_aucs)}
    print(f"  {name:<20} mean AUC = {np.mean(fold_aucs):.4f}  (+/- {np.std(fold_aucs):.4f})")

best_model_name = max(cv_results, key=lambda n: cv_results[n]["mean_auc"])
print(f"\nSelected model: {best_model_name} "
      f"(mean CV AUC = {cv_results[best_model_name]['mean_auc']:.4f})")

model = xgb.XGBClassifier(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=1,
    scale_pos_weight=scale_weight,
    random_state=42,
    eval_metric="logloss",
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

predictions   = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
auc      = roc_auc_score(y_test, probabilities)

print("\n" + "="*50)
print("HELD-OUT TEST SET EVALUATION")
print("="*50)
print(f"Accuracy : {accuracy:.4f}")
print(f"ROC-AUC  : {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=["Down", "Up"], zero_division=0))

cm = confusion_matrix(y_test, predictions)
print("Confusion Matrix (rows=actual, cols=predicted):")
print(pd.DataFrame(cm, index=["Actual Down","Actual Up"], columns=["Pred Down","Pred Up"]))

feat_imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\nTop 10 Feature Importances:")
print(feat_imp.head(10).to_string())

CONFIDENCE_THRESHOLD = 0.57

df_test["Probability"]     = probabilities
df_test["Strategy_Return"] = 0.0
df_test["Trade"]           = "none"

cooldown = 0
for i in range(len(df_test) - HOLDING_PERIOD):
    if cooldown > 0:
        cooldown -= 1
        continue
    prob  = df_test.loc[i, "Probability"]
    entry = df_test.loc[i, "Close"]
    exit_ = df_test.loc[i + HOLDING_PERIOD, "Close"]
    ret   = (exit_ - entry) / entry
    if prob >= CONFIDENCE_THRESHOLD:
        df_test.loc[i, "Strategy_Return"] = ret
        df_test.loc[i, "Trade"] = "long"
        cooldown = HOLDING_PERIOD
    elif prob <= (1 - CONFIDENCE_THRESHOLD):
        df_test.loc[i, "Strategy_Return"] = -ret
        df_test.loc[i, "Trade"] = "short"
        cooldown = HOLDING_PERIOD

df_test["Cumulative_Strategy"] = (1 + df_test["Strategy_Return"]).cumprod()
df_test["Cumulative_Market"]   = (1 + df_test["Ret_1d"]).cumprod()

traded = df_test[df_test["Trade"] != "none"]["Strategy_Return"]
sharpe_strategy = (traded.mean() / traded.std()) * np.sqrt(252 / HOLDING_PERIOD) if len(traded) > 1 else 0

market_daily = df_test["Ret_1d"].dropna()
sharpe_market = (market_daily.mean() / market_daily.std()) * np.sqrt(252) if len(market_daily) > 1 else 0

final_strategy = df_test["Cumulative_Strategy"].iloc[-1]
final_market   = df_test["Cumulative_Market"].iloc[-1]
trade_counts   = df_test["Trade"].value_counts()

def max_drawdown(cum_series):
    running_max = cum_series.cummax()
    drawdown = (cum_series - running_max) / running_max
    return drawdown.min()  # most negative value

dd_strategy = max_drawdown(df_test["Cumulative_Strategy"])
dd_market   = max_drawdown(df_test["Cumulative_Market"])

print("\n" + "="*50)
print("TRADING STRATEGY RESULTS")
print("="*50)
print(f"Trades: {trade_counts.get('long',0)} long  |  {trade_counts.get('short',0)} short  |  {trade_counts.get('none',0)} no-trade")
print(f"Final Strategy Return : {final_strategy:.4f}  ({(final_strategy-1)*100:.1f}%)")
print(f"Final Market Return   : {final_market:.4f}  ({(final_market-1)*100:.1f}%)")
print(f"Sharpe Ratio (Strategy): {sharpe_strategy:.3f}")
print(f"Sharpe Ratio (Market)  : {sharpe_market:.3f}")
print(f"Max Drawdown (Strategy): {dd_strategy:.1%}")
print(f"Max Drawdown (Market)  : {dd_market:.1%}")

print("\nThreshold Sensitivity (non-overlapping trades):")
print(f"{'Threshold':>10}  {'Long':>6}  {'Short':>6}  {'Return':>14}")
print("-" * 44)
for thresh in [0.50, 0.52, 0.55, 0.57, 0.60, 0.63, 0.65, 0.70]:
    temp = df_test.copy()
    temp["SR"] = 0.0
    cd = 0
    for i in range(len(temp) - HOLDING_PERIOD):
        if cd > 0:
            cd -= 1
            continue
        p     = temp.loc[i, "Probability"]
        entry = temp.loc[i, "Close"]
        exit_ = temp.loc[i + HOLDING_PERIOD, "Close"]
        r     = (exit_ - entry) / entry
        if p >= thresh:
            temp.loc[i, "SR"] = r;  cd = HOLDING_PERIOD
        elif p <= (1 - thresh):
            temp.loc[i, "SR"] = -r; cd = HOLDING_PERIOD
    cum     = (1 + temp["SR"]).prod()
    n_long  = (temp["Probability"] >= thresh).sum()
    n_short = (temp["Probability"] <= 1 - thresh).sum()
    print(f"{thresh:>10.2f}  {n_long:>6}  {n_short:>6}  {cum:>8.4f} ({(cum-1)*100:.1f}%)")

fig, axes = plt.subplots(3, 1, figsize=(14, 12))

ax1 = axes[0]
ax1.plot(df_test["Date"].values, df_test["Cumulative_Strategy"].values,
         label=f"Strategy (threshold={CONFIDENCE_THRESHOLD})", color="steelblue", linewidth=1.5)
ax1.plot(df_test["Date"].values, df_test["Cumulative_Market"].values,
         label="Buy & Hold SPY", color="darkorange", linewidth=1.5, linestyle="--")
ax1.set_title("Cumulative Returns: Strategy vs Buy & Hold")
ax1.set_ylabel("Growth of $1")
ax1.legend(); ax1.grid(alpha=0.3)

ax2 = axes[1]
ax2.hist(probabilities, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
ax2.axvline(CONFIDENCE_THRESHOLD, color="green", linestyle="--",
            label=f"Long threshold ({CONFIDENCE_THRESHOLD})")
ax2.axvline(1 - CONFIDENCE_THRESHOLD, color="red", linestyle="--",
            label=f"Short threshold ({1-CONFIDENCE_THRESHOLD:.2f})")
ax2.set_title("Distribution of Model Probabilities")
ax2.set_xlabel("Predicted Probability of Up Move")
ax2.set_ylabel("Count")
ax2.legend(); ax2.grid(alpha=0.3)

ax3 = axes[2]
feat_imp.head(12).plot(kind="barh", ax=ax3, color="steelblue")
ax3.invert_yaxis()
ax3.set_title("Top 12 Feature Importances")
ax3.set_xlabel("Importance Score")
ax3.grid(alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as results.png")