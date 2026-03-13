# hava durumu sicaklik tahmini - regresyon
# gradient boosting en iyi sonucu verdi, linear regression cok kotu cikti
# arda emre karabacak

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def veri_uret(n=1000, seed=42):
    # gercek projede open-meteo apisi kullanilacak (ucretsiz)
    np.random.seed(seed)

    gun          = np.random.randint(1, 366, n)
    saat         = np.random.randint(0, 24, n)
    nem          = np.random.normal(65, 15, n).clip(20, 100)
    basinc       = np.random.normal(1013, 10, n).clip(980, 1040)
    ruzgar       = np.random.normal(15, 8, n).clip(0, 60)
    bulut        = np.random.randint(0, 101, n)
    uv           = np.random.normal(4, 2, n).clip(0, 11)

    mevsim       = 15 + 12 * np.sin(2 * np.pi * (gun - 80) / 365)
    saat_etkisi  = 3 * np.sin(np.pi * (saat - 6) / 12)

    sicaklik = (
        mevsim + saat_etkisi
        - 0.05 * nem
        - 0.02 * basinc
        - 0.05 * ruzgar
        - 0.02 * bulut
        + 0.30 * uv
        + np.random.normal(0, 1.5, n)
    )

    df = pd.DataFrame({
        'gun':      gun,
        'saat':     saat,
        'nem':      nem.round(1),
        'basinc':   basinc.round(1),
        'ruzgar':   ruzgar.round(1),
        'bulut':    bulut,
        'uv':       uv.round(1),
        'sicaklik': sicaklik.round(1)
    })
    return df


def karsilastir(X_egitim, X_test, y_egitim, y_test):
    modeller = {
        'Linear Regression': Pipeline([('s', StandardScaler()), ('m', LinearRegression())]),
        'Ridge':             Pipeline([('s', StandardScaler()), ('m', Ridge(alpha=1.0))]),
        'Lasso':             Pipeline([('s', StandardScaler()), ('m', Lasso(alpha=0.1))]),
        'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    sonuclar = []
    egitilmis = {}
    for isim, m in modeller.items():
        m.fit(X_egitim, y_egitim)
        tahmin = m.predict(X_test)
        sonuclar.append({
            'model': isim,
            'r2':    round(r2_score(y_test, tahmin), 4),
            'mae':   round(mean_absolute_error(y_test, tahmin), 3),
            'rmse':  round(np.sqrt(mean_squared_error(y_test, tahmin)), 3),
        })
        egitilmis[isim] = m

    sonuc_df = pd.DataFrame(sonuclar).sort_values('r2', ascending=False)
    return sonuc_df, egitilmis


def grafik_kaydet(df, sonuc_df, en_iyi, X_test, y_test):
    fig, axlar = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Hava Durumu Tahmini', fontsize=12)

    tahmin = en_iyi.predict(X_test)

    # gercek vs tahmin
    axlar[0, 0].scatter(y_test, tahmin, alpha=0.3, s=15, color='steelblue')
    mn, mx = y_test.min(), y_test.max()
    axlar[0, 0].plot([mn, mx], [mn, mx], 'r--', lw=1.5)
    axlar[0, 0].set_xlabel('Gercek')
    axlar[0, 0].set_ylabel('Tahmin')
    axlar[0, 0].set_title('Gercek vs Tahmin')

    # hata dagilimi
    hata = y_test - tahmin
    axlar[0, 1].hist(hata, bins=40, color='steelblue', alpha=0.7)
    axlar[0, 1].axvline(0, color='tomato', linestyle='--')
    axlar[0, 1].set_title('Hata Dagilimi')
    axlar[0, 1].set_xlabel('Hata (C)')

    # r2 karsilastirma
    renkler = ['#2ecc71' if i == 0 else '#bdc3c7' for i in range(len(sonuc_df))]
    axlar[1, 0].barh(sonuc_df['model'], sonuc_df['r2'], color=renkler)
    axlar[1, 0].set_xlim(-0.1, 1.1)
    axlar[1, 0].set_title('R2 Karsilastirma')
    for i, v in enumerate(sonuc_df['r2']):
        axlar[1, 0].text(max(v, 0) + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

    # aylik ortalama
    aylik = df.groupby('gun')['sicaklik'].mean()
    axlar[1, 1].plot(aylik.index, aylik.values, color='steelblue', lw=1, alpha=0.6)
    axlar[1, 1].set_title('Gunluk Ort Sicaklik')
    axlar[1, 1].set_xlabel('Yilin gunu')
    axlar[1, 1].set_ylabel('C')

    plt.tight_layout()
    plt.savefig('hava_durumu_sonuclari.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    df = veri_uret(1000)
    print(f'veri: {df.shape}')
    print(f'sicaklik  min:{df.sicaklik.min():.1f}  max:{df.sicaklik.max():.1f}  ort:{df.sicaklik.mean():.1f}\n')

    kolonlar = [c for c in df.columns if c != 'sicaklik']
    X = df[kolonlar]
    y = df['sicaklik']

    X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    sonuc_df, egitilmis = karsilastir(X_egitim, X_test, y_egitim, y_test)
    print(sonuc_df.to_string(index=False))

    en_iyi_isim = sonuc_df.iloc[0]['model']
    en_iyi = egitilmis[en_iyi_isim]
    print(f'\nen iyi: {en_iyi_isim}')

    grafik_kaydet(df, sonuc_df, en_iyi, X_test, y_test)
    print('grafik kaydedildi.')

    # test
    ornek = pd.DataFrame([{
        'gun': 200, 'saat': 14, 'nem': 55,
        'basinc': 1010, 'ruzgar': 12, 'bulut': 20, 'uv': 8
    }])
    t = en_iyi.predict(ornek)[0]
    print(f'\n19 temmuz 14:00  tahmin: {t:.1f} C')


if __name__ == '__main__':
    main()
