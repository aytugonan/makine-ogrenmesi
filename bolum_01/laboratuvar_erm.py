"""Sonlu model ailesinde deneysel risk en küçükleme (Algoritma 1.1)."""
import numpy as np

x = np.array([32., 43., 55., 65.])      # ekran (inç)
y = np.array([4., 7., 12., 17.])        # fiyat (bin TL)
aile = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]   # f_w(x) = w * x

en_iyi_risk, w_hat = np.inf, None       # satır 1
for w in aile:                          # satır 2
    risk = np.mean((y - w * x) ** 2)    # satır 3
    print(f'w = {w:.2f}  eğitim riski = {risk:.3f}')
    if risk < en_iyi_risk:              # satır 4
        en_iyi_risk, w_hat = risk, w    # satır 5
print('seçilen w:', w_hat)              # satır 6

# Aile sonlu değil de bütün gerçek sayılar olsaydı: kapalı çözüm (Bölüm 6)
w_kapali = (x @ y) / (x @ x)
print(f'kapalı çözüm w = {w_kapali:.4f}, risk = {np.mean((y - w_kapali * x) ** 2):.3f}')
