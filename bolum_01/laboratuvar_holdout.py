"""Holdout protokolüyle model seçimi ve tek seferlik test (Algoritma 1.2)."""
import numpy as np

rng = np.random.default_rng(1)
def gercek(t): return .35 + .49 * t + .18 * np.sin(2.4 * t)
def veri(n):
    t = rng.uniform(0, 3, n)
    return t, gercek(t) + rng.normal(0, .12, n)
def mse(c, t, u): return np.mean((np.polyval(c, t) - u) ** 2)

xe, ye = veri(20); xd, yd = veri(20); xt, yt = veri(200)   # satır 1
dogrulama = {}
for d in range(1, 9):                                     # satır 2
    c = np.polyfit(xe, ye, d)                             # satır 3
    dogrulama[d] = mse(c, xd, yd)                         # satır 4
    print(f'derece {d}: doğrulama MSE = {dogrulama[d]:.4f}')
d_sec = min(dogrulama, key=dogrulama.get)                 # satır 5
c_son = np.polyfit(np.r_[xe, xd], np.r_[ye, yd], d_sec)   # satır 6
print('seçilen derece:', d_sec,
      ' test MSE (bir kez):', round(mse(c_son, xt, yt), 4))   # satır 7
