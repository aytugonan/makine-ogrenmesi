"""Bölüm 26–30 laboratuvarlarının ortak veri protokolü: satıcıya göre ayrık bölme ve lojistik model."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

KOK = Path(__file__).resolve().parent
veri = pd.read_csv(KOK / 'TVMarket10000_v1_1.csv')
SAY = ['ekran', 'yas', 'ilan_fiyati', 'hesap_yasi_gun', 'aciklama_uzunlugu',
       'garanti_bilgisi_eksik', 'dogrulanmis_satici']
KAT = ['panel', 'marka_segmenti', 'durum']

# Satıcıya göre ayrık eğitim / doğrulama / test (Bölüm 26–30 protokolü)
dis = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=41)
egdo, test = next(dis.split(veri, groups=veri.satici_id))
ic = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
eg, do = next(ic.split(veri.iloc[egdo], groups=veri.iloc[egdo].satici_id))
E, D, T = veri.iloc[egdo[eg]], veri.iloc[egdo[do]], veri.iloc[test]

on_isleme = ColumnTransformer([
    ('say', Pipeline([('doldur', SimpleImputer(strategy='median')),
                      ('olcek', StandardScaler())]), SAY),
    ('kat', OneHotEncoder(handle_unknown='ignore'), KAT)])
model = Pipeline([('on', on_isleme),
                  ('lr', LogisticRegression(max_iter=800, random_state=11))])
model.fit(E[SAY + KAT], E.sahte_ilan)
