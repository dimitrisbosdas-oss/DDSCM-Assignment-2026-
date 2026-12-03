import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# a)
flm_1 = pd.read_csv("Data2014-2016DemandWeather.csv")
#flnm_2 = pd.read_csv("Data2014-2016DemandWeather.csv")
D = flm_1["D_demand"].to_numpy()

dates = pd.to_datetime(flm_1["Date"], format="%Y%m%d")
plt.plot(dates, D)
plt.xlabel("Date")
plt.ylabel("Demand")
plt.gcf().autofmt_xdate()
plt.show()

weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
weekday_avg = np.zeros(7)

for k in range(7):
    weekday_avg[k] = D[k::7].mean()
    print(weekday_names[k], "average =", round(weekday_avg[k], 3))

plt.figure(figsize=(7, 4))
plt.bar(weekday_names, weekday_avg)
plt.xlabel("Day of the week")
plt.ylabel("Average demand")
plt.title("Average demand per weekday 2014-2016")
plt.show()

#a3) Share of zero-demand days in 2014-2016
d_total  = len(D)
d_zero   = np.sum(D == 0)
share    = d_zero / d_total

print("a3) Total days:", d_total)
print("Zero-demand days:", d_zero)
print("Share of zero-demand days:", round(share * 100, 1), "%")

#Seasonal rend.

# b)
# 1) generate mean demand forecast 𝐷̂𝑡, using historic demands 𝐷0, 𝐷1, ... , 𝐷𝑡−1 
d_MA = []  # Moving Average n = 4
for t in range(4, len(D)):
    d_w = D[t-4:t]
    avg = float(np.mean(d_w))
    d_MA.append(avg)
    
print(f"b1) MA(4) forecast for Jan 10, 2014: {d_MA[0]}")

# 2) Exponential smoothing
a = 2 / (4 + 1)
d_MA_ES = [float(np.mean(D[:4]))]
for t in range(4, len(D)):
    F = float(a * D[t-1] + (1 - a) * d_MA_ES[-1])
    d_MA_ES.append(F)
    
print(f"b2) XS(0.4) forecast for Jan 10, 2014: {d_MA_ES[0]}")

# 3. MA_Wkd(n = 4): Moving average on the past 4 same weekdays
d_MA_Wkd = []
for t in range(28, len(D)):
  avg_wkd = float(np.mean(D[t - 28 : t : 7]))
  d_MA_Wkd.append(avg_wkd)

# c) Autoregressive ML models with lag variables

# c1) Choice of lag variables:
# We use p = 4 lags to match the MA(4) baseline from part b,
# so the comparison is fair. The features are D_{t-1}, D_{t-2}, D_{t-3}, D_{t-4}.
p = 4

# Build feature matrix X and target vector y from training data.
# y[t] = D[t], predicted from the previous p values.
# First predictable index is t = p.
X = []
y = []
for t in range(p, len(D)):
    row = []
    for lag in range(1, p + 1):
        row.append(D[t - lag])
    X.append(row)
    y.append(D[t])

X = np.array(X)
y = np.array(y)

print("Shape of X:", X.shape)   # (n - p, p)
print("Shape of y:", y.shape)   # (n - p,)

# c2) Scaling:
# All features are lags of the same demand series, so they are
# already on the same scale. Scaling is therefore not needed here
# for OLS, Lasso, or Ridge. (It would be needed if we later add
# weather features or a time index on a different scale.)

# c3) Parameter tuning:
# OLS has no hyperparameters.
# Lasso and Ridge have alpha. We try a small grid and pick the
# best by training score, keeping it simple.

from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# --- OLS ---
ols = LinearRegression()
ols.fit(X, y)
y_pred_ols = ols.predict(X)
print("\nOLS")
print("  R2 train:", round(ols.score(X, y), 4))
print("  RMSE train:", round(rmse(y, y_pred_ols), 4))
print("  coefficients:", np.round(ols.coef_, 4))
print("  intercept:", round(ols.intercept_, 4))

# --- Lasso: try a few alpha values ---
print("\nLasso")
best_lasso = None
best_lasso_score = -1e9
for alpha in [0.001, 0.01, 0.1, 1]:
    las = Lasso(alpha=alpha, max_iter=100000)
    las.fit(X, y)
    sc = las.score(X, y)
    print("  alpha =", alpha, " R2 =", round(sc, 4),
          " RMSE =", round(rmse(y, las.predict(X)), 4))
    if sc > best_lasso_score:
        best_lasso_score = sc
        best_lasso = las

# --- Ridge: try a few alpha values ---
print("\nRidge")
best_ridge = None
best_ridge_score = -1e9
for alpha in [0.001, 0.01, 0.1, 1, 10]:
    rid = Ridge(alpha=alpha)
    rid.fit(X, y)
    sc = rid.score(X, y)
    print("  alpha =", alpha, " R2 =", round(sc, 4),
          " RMSE =", round(rmse(y, rid.predict(X)), 4))
    if sc > best_ridge_score:
        best_ridge_score = sc
        best_ridge = rid

print("\nBest Lasso alpha R2:", round(best_lasso_score, 4))
print("Best Ridge alpha R2:", round(best_ridge_score, 4))

from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error
import numpy as np

# A geometric (logarithmic) grid of alphas
alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

best_alpha = None
best_rmse = np.inf

# train on 2014-2015, validate on 2016
# 2014 + 2015 = 730 days - 4 for lag = 726
n_train_val = 730 - 4   # = 726

X_train = X[:n_train_val]
y_train = y[:n_train_val]
X_val   = X[n_train_val:]
y_val   = y[n_train_val:]

print(f"Train: {X_train.shape}, Val: {X_val.shape}")

for alpha in alphas:
    # Fit on training data
    model = Ridge(alpha=alpha)      # or Lasso(alpha=alpha, max_iter=100000)
    model.fit(X_train, y_train)

    # Evaluate on VALIDATION data (NOT the test set!)
    y_pred = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))

    print(f"alpha = {alpha:>7}  ->  RMSE = {rmse:.4f}")

    if rmse < best_rmse:
        best_rmse = rmse
        best_alpha = alpha

print(f"\nBest alpha: {best_alpha}")
