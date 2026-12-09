import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(42)
X = rng.uniform(30, 80, size=(120, 1))  # ekran büyüklüğü (inç)
y = 1500 + 220 * X[:, 0] + rng.normal(0, 900, 120)  # fiyat (TL)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=42
)
models = [
    ("Başlangıç (ortalama)", DummyRegressor(strategy="mean")),
    ("Doğrusal model", LinearRegression()),
]
for name, model in models:
    model.fit(X_tr, y_tr)
    train_mae = mean_absolute_error(y_tr, model.predict(X_tr))
    test_mae = mean_absolute_error(y_te, model.predict(X_te))
    print(f"{name}: Eğitim MAE={train_mae:.2f}; Test MAE={test_mae:.2f}")
