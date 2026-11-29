import matplotlib
matplotlib.use("Agg")  

import sys
from pathlib import Path

# Folder projektu
WORK_DIR = Path.cwd()

# Ścieżki do plików
DATA_FILE = WORK_DIR / "data" / "ka02.csv"
REF_FILE = WORK_DIR / "wyniki_3a" / "ancova_mar_rubin.csv"
OUT_DIR = WORK_DIR / "wyniki_3c"

# Folder na wyniki
OUT_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import optimize

# Import silnika imputacji przygotowanego w poprzedniej części projektu
sys.path.insert(0, str(WORK_DIR))
import mi_engine as mi

# Parametry analizy MNAR i analizy wrażliwości
M = 500
SEED = 2012
ALPHA = 0.05
DELTA_GRID = np.round(np.arange(0, -2.01, -0.1), 2)
DIFF = "LSM diff 1-2"                     
KOL = {1: "#08519c", 2: "#e6550d"}        

pd.set_option("display.width", 170, "display.max_columns", 25,
              "display.float_format", lambda v: f"{v:,.4f}")
sns.set_theme(style="whitegrid")

# Funkcja zapisująca wykresy w folderze wynikowym i wyświetlająca je
def zapisz(fig, nazwa):
    fig.tight_layout()
    fig.savefig(OUT_DIR / nazwa, dpi=200, bbox_inches="tight")
    plt.show()


# Dane

df = pd.read_csv(DATA_FILE)
# Obliczenie zmiany wyniku między pomiarami
df["chg"] = df["y_t2"] - df["y_t1"]
# Podsumowanie liczby obserwacji i braków danych
n, n_mis = len(df), int(df["y_t2"].isna().sum())
print(f"n = {n}, braki y_t2 = {n_mis} ({n_mis / n:.1%})")
# Statystyki opisowe i odsetek braków w poszczególnych grupach
opis = df.groupby("trt").agg(n=("trt", "size"), braki=("y_t2", lambda s: int(s.isna().sum())),
                             sr_chg=("chg", "mean"), sd_chg=("chg", "std"))
opis["% braków"] = opis["braki"] / opis["n"] * 100
print(opis)
# Średnia i odchylenie standardowe zmiany w grupie TRT=1 (do interpretacji parametru delta)
SD_CHG1 = df.loc[df.trt == 1, "chg"].std()   # sd zmiany w TRT=1 (do interpretacji δ)
SR_CHG1 = df.loc[df.trt == 1, "chg"].mean()


# Test poprawności

imps0 = mi.impute(df, m=M, seed=SEED, delta=0.0, delta_group=1)   # MAR
res0 = mi.analyze(imps0)
ref = pd.read_csv(REF_FILE, index_col="parametr")
kol = ["estimate", "se", "p"]
print(pd.concat({"moje (δ=0)": res0[kol], "część 3b": ref[kol]}, axis=1).loc[["trt=1", DIFF]])
zgodne = np.allclose(res0[kol].values, ref.loc[res0.index, kol].values, rtol=1e-8)
print("\nZgodność z częścią 3b:", "TAK" if zgodne else "NIE – sprawdź ziarno, m i wersję silnika")
assert zgodne


# Funkcja pomocnicza: analiza dla zadanego δ

def run_delta(delta, delta_group=1, m=M, seed=SEED):
    imps = mi.impute(df, m=m, seed=seed, delta=delta, delta_group=delta_group)
    r = mi.analyze(imps)
    d = r.loc[DIFF]
    return dict(delta=delta, estimate=d.estimate, se=d.se, ci_low=d.ci_low, ci_high=d.ci_high,
                df=d.df, t=d.t, p=d.p, gamma=d.gamma, lambda_=d.lambda_,
                lsm_trt1=r.loc["LSM trt=1", "estimate"], lsm_trt2=r.loc["LSM trt=2", "estimate"])


# Analiza tipping point dla różnych wartości delta, ocena istotności wyników i zapis rezultatów

tab_tp = pd.DataFrame([run_delta(d) for d in DELTA_GRID])
tab_tp["decyzja"] = np.where(tab_tp.p < ALPHA, "istotny", "nieistotny")
print(tab_tp[["delta", "estimate", "se", "ci_low", "ci_high", "p", "decyzja"]].to_string(index=False))
tab_tp.to_csv(OUT_DIR / "tipping_trt1.csv", index=False)

# Wyznaczenie granicy, przy której wynik analizy tipping point traci istotność statystyczną

nieist = tab_tp[tab_tp.p >= ALPHA]
d_hi = tab_tp.loc[tab_tp.p < ALPHA, "delta"].min()       
d_lo = nieist["delta"].max() if len(nieist) else np.nan  
print(f"Siatka: ostatnie istotne δ = {d_hi}, pierwsze nieistotne δ = {d_lo}")

# Wyznaczenie dokładnego punktu krytycznego delta, w którym wynik traci istotność statystyczną

f = lambda d: run_delta(d)["p"] - ALPHA
DELTA_KRYT = optimize.brentq(f, d_lo, tab_tp.loc[tab_tp.delta > d_lo, "delta"].min(), xtol=1e-5)
res_kryt = run_delta(DELTA_KRYT)
print(f"\nPUNKT KRYTYCZNY δ* = {DELTA_KRYT:.4f}")
print(f"przy δ*: efekt = {res_kryt['estimate']:.4f}, SE = {res_kryt['se']:.4f}, "
      f"95% CI [{res_kryt['ci_low']:.4f}; {res_kryt['ci_high']:.4f}], p = {res_kryt['p']:.4f}")

# Sprawdzenie liniowej zależności efektu od parametru delta i przybliżona weryfikacja punktu krytycznego

nach = np.polyfit(tab_tp.delta, tab_tp.estimate, 1)[0]
print(f"\nNachylenie d(efekt)/dδ = {nach:.4f}  (oczekiwane ≈ udział brakujących w TRT=1 = {85/380:.4f})")
print(f"Efekt przy MAR = {tab_tp.estimate.iloc[0]:.4f}  ->  δ* ≈ -(efekt − 1,96·SE)/nachylenie (grube sprawdzenie): "
      f"{-(tab_tp.estimate.iloc[0] - 1.96*tab_tp.se.iloc[0]) / nach:.3f}")


# Wykresy

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].fill_between(tab_tp.delta, tab_tp.ci_low, tab_tp.ci_high, color=KOL[1], alpha=0.2, label="95% CI")
ax[0].plot(tab_tp.delta, tab_tp.estimate, "o-", color=KOL[1], ms=4, label="efekt TRT1 − TRT2")
ax[0].axhline(0, color="grey", ls="--", lw=1)
ax[0].axvline(DELTA_KRYT, color="#cb181d", ls=":", lw=1.6, label=f"δ* = {DELTA_KRYT:.2f}")
ax[0].set_xlabel("δ (przesunięcie wartości imputowanych w TRT=1)")
ax[0].set_ylabel("różnica LS-means zmiany CHG")
ax[0].set_title("Oszacowanie efektu a δ")
ax[0].legend()

ax[1].plot(tab_tp.delta, tab_tp.p, "o-", color=KOL[1], ms=4)
ax[1].axhline(ALPHA, color="grey", ls="--", lw=1, label="α = 0,05")
ax[1].axvline(DELTA_KRYT, color="#cb181d", ls=":", lw=1.6, label=f"δ* = {DELTA_KRYT:.2f}")
ax[1].set_xlabel("δ (przesunięcie wartości imputowanych w TRT=1)")
ax[1].set_ylabel("p-value")
ax[1].set_title("p-value a δ")
ax[1].legend()
fig.suptitle("Tipping-point analysis (MNAR, δ tylko w TRT=1), m = 500", y=1.02)
zapisz(fig, "w_tipping_trt1.png")

imp_chg1 = np.mean([d.loc[(d.imp == 1) & (d.trt == 1), "chg"].mean() for d in imps0])   # MAR
chg_mnar = imp_chg1 + DELTA_KRYT
tab_pl = pd.Series({
    "δ*": DELTA_KRYT,
    "sd CHG, TRT=1 (obserwowane)": SD_CHG1,
    "|δ*| / sd CHG (TRT=1)": abs(DELTA_KRYT) / SD_CHG1,
    "obserwowana średnia CHG, TRT=1": SR_CHG1,
    "średnia CHG brakujących TRT=1, MAR": imp_chg1,
    "średnia CHG brakujących TRT=1, po δ*": chg_mnar,
    "średnia CHG, TRT=2 (obserwowane)": df.loc[df.trt == 2, "chg"].mean(),
}).to_frame("wartość")
print(tab_pl)
tab_pl.to_csv(OUT_DIR / "plausibility_delta.csv")


# Błąd Monte Carlo punktu krytycznego

def tipping(seed, lo=-0.2, hi=-1.5):
    g = lambda d: run_delta(d, seed=seed)["p"] - ALPHA
    return optimize.brentq(g, lo, hi, xtol=1e-4)

ziarna = [2012, 1, 2, 3, 4, 5, 6, 7]
dk = pd.Series({s: tipping(s) for s in ziarna}, name="δ*")
print(dk.to_frame())
print(f"\nśrednia δ* = {dk.mean():.3f}, sd = {dk.std():.3f}, zakres [{dk.min():.3f}; {dk.max():.3f}]")
dk.to_csv(OUT_DIR / "tipping_ziarna.csv")

podsum = pd.DataFrame({
    "scenariusz": ["MAR (δ=0)", "MNAR: punkt krytyczny, δ w TRT=1"],
    "δ": [0.0, DELTA_KRYT],
}).set_index("scenariusz")

