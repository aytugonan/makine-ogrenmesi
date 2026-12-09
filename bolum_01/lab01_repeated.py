import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
rng = np.random.default_rng(42)
X = rng.uniform(30, 80, size=(120, 1))
y = 1500 + 220 * X[:, 0] + rng.normal(0, 900, 120)
results = []
for seed in [1, 7, 21, 42, 99]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed
    )
    model = LinearRegression().fit(X_tr, y_tr)
    mae = mean_absolute_error(y_te, model.predict(X_te))
    results.append(mae)
    print(f"seed={seed}: Test MAE={mae:.2f} TL")
print(f"Ortalama={np.mean(results):.2f}; Örnek std={np.std(results, ddof=1):.2f}")
