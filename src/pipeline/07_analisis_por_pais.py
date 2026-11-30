"""
Etapa 07 - Análisis por país (hipótesis H3), con foco en Argentina

H3: existen diferencias entre países en los factores asociados al éxito.

Criterios fijados ANTES de ver los resultados (se evalúan al final del reporte):
  C1. El AUC del modelo global difiere entre países: el intervalo del país con menor AUC
      no se solapa con el del país con mayor AUC.
  C2. Los modelos locales superan al global en al menos un país, con diferencia pareada
      por pliegue estadísticamente significativa (IC 95 % de la diferencia por encima de 0).
  C3. El perfil de audio de Argentina difiere del resto de los mercados en al menos un atributo
      (q < 0,05 tras corrección de Benjamini-Hochberg y |d de Cohen| >= 0,2).

Bloques:
  A) AUC por país del modelo global (E5, GBT), con predicciones fuera de muestra y bootstrap por canción.
  B) Perfil sonoro del éxito por país: tamaño del efecto (d de Cohen) Top 50 vs resto, por atributo.
  C) Modelo local frente a modelo global (diferencias pareadas por pliegue).
  D) Argentina en detalle: perfil del mercado, géneros, similitud con otros países.

Notas metodológicas:
  - Validación cruzada agrupada por canción (Uri), igual que en las etapas 05 y 06.
  - El bootstrap remuestrea CANCIONES (no filas): una misma canción aparece en varios países.
  - 35 países x 10 atributos = 350 pruebas: se corrige con Benjamini-Hochberg (FDR 5 %).
  - No se usan letras (cobertura baja en Argentina y sin aporte en las etapas 05 y 06).

Uso:    python src/pipeline/07_analisis_por_pais.py [--rapido]
Requiere: etapa 02 (final_clean.parquet).
Salida: results/07_analisis_por_pais/{reporte.txt y tablas CSV}
        docs/informe/figuras/f07_*.png   (figuras SIN leyenda; la numeración la define el informe)
Informe: Desarrollo (análisis por país) y Discusión (H3).
"""
import math
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.metrics import average_precision_score, roc_auc_score

from tpf import config
from tpf.modeling import FULL_GROUPS, class_weights, gbt_classifier, pipeline, spec
from tpf.report import Report
from tpf.spark_session import get_spark

RAPIDO = "--rapido" in sys.argv
K = 3 if RAPIDO else config.K_FOLDS
B_BOOT = 100 if RAPIDO else 300
FOCO = "Argentina"
LOCAL_COUNTRIES = ["Argentina", "USA", "UK", "Global", "Spain", "Mexico", "Brazil", "Chile", "Germany", "France", "Indonesia"]
ATTRS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
ATTR_LABEL = {"danceability": "Bailabilidad", "energy": "Energía", "loudness": "Volumen", "speechiness": "Presencia de voz hablada",
              "acousticness": "Acústica", "instrumentalness": "Instrumentalidad", "liveness": "Presencia de público",
              "valence": "Valencia (positividad)", "tempo": "Tempo", "duration_ms": "Duración"}
FIG_DIR = config.FIGURAS_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

rep = Report("07_analisis_por_pais")
out, show = rep.out, rep.show
rng = np.random.default_rng(42)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
COL_FOCO, COL_BASE, COL_GLOBAL = "#c0392b", "#34495e", "#7f8c8d"


def savefig(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    out(f"   figura guardada: {p}")


def bh(p):
    """Corrección de Benjamini-Hochberg (devuelve q-valores)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    s = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / s if s > 0 else 0.0
    se = math.sqrt((n1 + n2) / (n1 * n2) + d * d / (2 * (n1 + n2)))
    p = 2 * (1 - stats.norm.cdf(abs(d / se))) if se > 0 else 1.0
    return d, d - 1.96 * se, d + 1.96 * se, p, n1, n2


spark = get_spark("tpf-analisis-pais")
df = (spark.read.parquet(str(config.FINAL_CLEAN_PQ))
      .withColumn("label", F.col("Top50_dummy"))
      .withColumn("fold", F.abs(F.hash(F.col("Uri"))) % K)
      .cache())
out(f"Filas: {df.count():,} | pliegues: {K} | bootstrap: {B_BOOT} réplicas | modo: {'RÁPIDO' if RAPIDO else 'COMPLETO'}")

num_all, cat_all = spec(FULL_GROUPS)

# =========================================================================================
# A) AUC por país del modelo global (predicciones fuera de muestra)
# =========================================================================================
out("\n" + "=" * 70)
out("A) AUC POR PAÍS DEL MODELO GLOBAL (E5, GBT; predicciones fuera de muestra)")
t0 = time.time()
parts = []
for k in range(K):
    train = class_weights(df.filter(F.col("fold") != k))
    test = df.filter(F.col("fold") == k)
    pred = pipeline(num_all, cat_all, gbt_classifier()).fit(train).transform(test)
    parts.append(pred.select("Uri", "Country", "label", "fold", vector_to_array("probability")[1].alias("p")).toPandas())
oof = pd.concat(parts, ignore_index=True)
out(f"   predicciones fuera de muestra: {len(oof):,} filas ({time.time() - t0:.0f} s)")

y, p = oof["label"].to_numpy(), oof["p"].to_numpy()
ctry = oof["Country"].to_numpy()
songs, song_idx = np.unique(oof["Uri"].to_numpy(), return_inverse=True)
by_c = {c: np.where(ctry == c)[0] for c in np.unique(ctry)}
all_idx = np.arange(len(y))


def auc_w(idx, w):
    ww = w[song_idx[idx]]
    m = ww > 0
    yy = y[idx][m]
    if len(yy) == 0 or yy.min() == yy.max():
        return np.nan
    return roc_auc_score(yy, p[idx][m], sample_weight=ww[m])


point = {c: roc_auc_score(y[i], p[i]) for c, i in by_c.items()}
glob_point = roc_auc_score(y, p)
foco_idx, resto_idx = by_c.get(FOCO), (np.where(ctry != FOCO)[0] if FOCO in by_c else None)
boot = {c: [] for c in by_c}
boot_glob, boot_resto = [], []
t0 = time.time()
for b in range(B_BOOT):
    w = np.bincount(rng.integers(0, len(songs), len(songs)), minlength=len(songs))
    for c, i in by_c.items():
        boot[c].append(auc_w(i, w))
    boot_glob.append(auc_w(all_idx, w))
    if resto_idx is not None:
        boot_resto.append(auc_w(resto_idx, w))
boot = {c: np.array(v) for c, v in boot.items()}
boot_glob = np.array(boot_glob)
out(f"   bootstrap por canción: {B_BOOT} réplicas ({time.time() - t0:.0f} s)")

rows = []
for c, i in by_c.items():
    lo, hi = np.nanpercentile(boot[c], [2.5, 97.5])
    dif = boot[c] - boot_glob
    dlo, dhi = np.nanpercentile(dif, [2.5, 97.5])
    rows.append(dict(pais=c, filas=len(i), positivos=int(y[i].sum()), tasa_top50=round(y[i].mean(), 3),
                     AUC=round(point[c], 4), IC95_bajo=round(lo, 4), IC95_alto=round(hi, 4),
                     AUC_PR=round(average_precision_score(y[i], p[i]), 4),
                     dif_vs_global=round(point[c] - glob_point, 4), dif_IC95_bajo=round(dlo, 4), dif_IC95_alto=round(dhi, 4),
                     difiere_del_global="sí" if (dlo > 0 or dhi < 0) else "no"))
auc_df = pd.DataFrame(rows).sort_values("AUC", ascending=False).reset_index(drop=True)
rep.csv(auc_df, "auc_por_pais.csv")
out(f"AUC global (todas las filas): {glob_point:.4f}   IC95 bootstrap: "
    f"[{np.nanpercentile(boot_glob, 2.5):.4f}; {np.nanpercentile(boot_glob, 97.5):.4f}]")
show(auc_df)

if FOCO in by_c:
    dif = boot[FOCO] - np.array(boot_resto)
    lo, hi = np.nanpercentile(dif, [2.5, 97.5])
    out(f"\n{FOCO} frente al resto de los mercados: AUC {point[FOCO]:.4f} vs {roc_auc_score(y[resto_idx], p[resto_idx]):.4f}"
        f"  | diferencia {point[FOCO] - roc_auc_score(y[resto_idx], p[resto_idx]):+.4f}  IC95 [{lo:+.4f}; {hi:+.4f}]")

top, bottom = auc_df.iloc[0], auc_df.iloc[-1]
c1 = bool(bottom["IC95_alto"] < top["IC95_bajo"])
out(f"\nC1) País con mayor AUC: {top['pais']} ({top['AUC']:.3f} [{top['IC95_bajo']:.3f}; {top['IC95_alto']:.3f}]); "
    f"menor: {bottom['pais']} ({bottom['AUC']:.3f} [{bottom['IC95_bajo']:.3f}; {bottom['IC95_alto']:.3f}])")
out(f"    Países cuyo AUC difiere del global (IC95 de la diferencia sin el 0): {(auc_df['difiere_del_global'] == 'sí').sum()} de {len(auc_df)}")
out(f"    C1 {'SE CUMPLE' if c1 else 'NO SE CUMPLE'} (intervalos extremos {'sin' if c1 else 'con'} solapamiento)")
# Robustez: "Global" es un ranking agregado, no un país; se repite la comparación de extremos sin él
sin_g = auc_df[auc_df["pais"] != "Global"]
if len(sin_g) > 1:
    t2, b2 = sin_g.iloc[0], sin_g.iloc[-1]
    out(f"    Robustez (sin el ranking 'Global'): mayor {t2['pais']} ({t2['AUC']:.3f}) y menor {b2['pais']} ({b2['AUC']:.3f}); "
        f"intervalos {'sin' if b2['IC95_alto'] < t2['IC95_bajo'] else 'con'} solapamiento")
# Aviso: 35 comparaciones contra el AUC global sin corrección (esperables ~2 falsos positivos al 5 %)
out(f"    Nota: son {len(auc_df)} comparaciones sin corrección por pruebas múltiples; con 5 % se esperan ~{0.05 * len(auc_df):.1f} falsos positivos.")

# ---- Figura: AUC por país --------------------------------------------------------------
# DESCRIPCIÓN PARA EL INFORME: AUC del modelo global (E5, GBT) calculado por país con predicciones fuera de
# muestra de la validación cruzada por canción. Cada punto es el AUC del país y la barra su intervalo de confianza
# del 95 % (bootstrap por canción). La línea vertical punteada es el AUC global; Argentina se destaca en rojo.
# Los países están ordenados de mayor a menor AUC. Lectura: cuanto más a la derecha, mejor discrimina el modelo
# entre canciones que llegan al Top 50 y las que no; si el intervalo no cruza la línea, el país difiere del global.
d = auc_df.sort_values("AUC")
fig, ax = plt.subplots(figsize=(7, 0.28 * len(d) + 1.2))
yy = np.arange(len(d))
colors = [COL_FOCO if c == FOCO else COL_BASE for c in d["pais"]]
ax.hlines(yy, d["IC95_bajo"], d["IC95_alto"], color=colors, lw=1.6)
ax.scatter(d["AUC"], yy, color=colors, zorder=3, s=22)
ax.axvline(glob_point, color=COL_GLOBAL, ls="--", lw=1)
ax.set_yticks(yy, d["pais"])
for lab, c in zip(ax.get_yticklabels(), d["pais"]):
    if c == FOCO:
        lab.set_color(COL_FOCO)
        lab.set_fontweight("bold")
ax.set_xlabel("AUC (modelo global, predicciones fuera de muestra)")
savefig(fig, "f07_auc_por_pais.png")

# =========================================================================================
# B) Perfil sonoro del éxito por país
# =========================================================================================
out("\n" + "=" * 70)
out("B) PERFIL SONORO DEL ÉXITO POR PAÍS (d de Cohen, Top 50 menos resto)")
pdf = df.select("Uri", "Country", "label", "Genre_new", *ATTRS).toPandas()
rows = []
for c, g in pdf.groupby("Country"):
    a, r = g[g["label"] == 1], g[g["label"] == 0]
    for att in ATTRS:
        d_, lo, hi, pv, n1, n2 = cohen_d(a[att], r[att])
        rows.append(dict(pais=c, atributo=att, n_top50=n1, n_resto=n2, d=d_, IC95_bajo=lo, IC95_alto=hi, p=pv))
eff = pd.DataFrame(rows)
eff["q_BH"] = bh(eff["p"])
eff["significativo"] = eff["q_BH"] < 0.05
rep.csv(eff.round(5), "efecto_perfil_exito_por_pais.csv")
out(f"Pruebas realizadas: {len(eff)}; significativas con q < 0,05: {int(eff['significativo'].sum())}; "
    f"con |d| >= 0,2: {int((eff['d'].abs() >= 0.2).sum())}")
out("\nEfecto medio por atributo (todos los países) y países con signo opuesto al promedio:")
summ = eff.groupby("atributo").agg(d_medio=("d", "mean"), d_min=("d", "min"), d_max=("d", "max"),
                                   paises_signif=("significativo", "sum")).round(3).reindex(ATTRS)
show(summ.reset_index())
if FOCO in set(eff["pais"]):
    out(f"\n{FOCO}: perfil del éxito (Top 50 menos resto)")
    show(eff[eff["pais"] == FOCO][["atributo", "d", "IC95_bajo", "IC95_alto", "q_BH", "significativo"]].round(3))

mat = eff.pivot(index="pais", columns="atributo", values="d")[ATTRS]
sig = eff.pivot(index="pais", columns="atributo", values="significativo")[ATTRS]
order = leaves_list(linkage(mat.fillna(0).to_numpy(), method="ward")) if len(mat) > 2 else np.arange(len(mat))
mat, sig = mat.iloc[order], sig.iloc[order]

# ---- Figura: mapa de calor del perfil del éxito -------------------------------------------
# DESCRIPCIÓN PARA EL INFORME: mapa de calor del tamaño del efecto (d de Cohen) de cada atributo de audio entre
# las canciones que llegan al Top 50 y el resto, calculado dentro de cada país. Rojo indica que el atributo es
# mayor en las canciones exitosas y azul que es menor. El asterisco marca los efectos significativos tras corregir
# por comparaciones múltiples (Benjamini-Hochberg, q < 0,05). Los países se ordenaron por similitud de perfil
# (agrupamiento jerárquico de Ward). Lectura: cuanto más intensa la celda, más distinto es el atributo de las
# canciones exitosas; los efectos son en general pequeños (|d| < 0,3).
vmax = max(0.05, float(np.nanmax(np.abs(mat.to_numpy()))))
fig, ax = plt.subplots(figsize=(8.2, 0.26 * len(mat) + 2.4))
im = ax.imshow(mat.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(ATTRS)), [ATTR_LABEL[a] for a in ATTRS], rotation=40, ha="right")
ax.set_yticks(range(len(mat)), mat.index)
for lab, c in zip(ax.get_yticklabels(), mat.index):
    if c == FOCO:
        lab.set_color(COL_FOCO)
        lab.set_fontweight("bold")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if bool(sig.iloc[i, j]):
            ax.text(j, i, "*", ha="center", va="center", fontsize=9)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("d de Cohen (Top 50 menos resto)")
for s in ax.spines.values():
    s.set_visible(False)
savefig(fig, "f07_heatmap_perfil_exito.png")

# =========================================================================================
# C) Modelo local frente a modelo global
# =========================================================================================
out("\n" + "=" * 70)
out("C) MODELO LOCAL FRENTE A MODELO GLOBAL (GBT, validación cruzada por canción)")
avail = set(df.select("Country").distinct().toPandas()["Country"])
locales = [c for c in LOCAL_COUNTRIES if c in avail]
omit = [c for c in LOCAL_COUNTRIES if c not in avail]
if omit:
    out(f"   (países no presentes en los datos, omitidos: {omit})")
num_l, cat_l = spec([g for g in FULL_GROUPS if g != "pais"])
tcrit = stats.t.ppf(0.975, K - 1)
rows = []
for c in locales:
    t0 = time.time()
    sub = df.filter(F.col("Country") == c)
    d_loc, d_glo = [], []
    for k in range(K):
        train, test = class_weights(sub.filter(F.col("fold") != k)), sub.filter(F.col("fold") == k)
        tr_y = train.agg(F.min("label"), F.max("label")).collect()[0]
        te = oof[(oof["Country"] == c) & (oof["fold"] == k)]
        if tr_y[0] == tr_y[1] or len(te) == 0 or te["label"].nunique() < 2:
            continue
        pred = pipeline(num_l, cat_l, gbt_classifier()).fit(train).transform(test)
        pl = pred.select("label", vector_to_array("probability")[1].alias("p")).toPandas()
        d_loc.append(roc_auc_score(pl["label"], pl["p"]))
        d_glo.append(roc_auc_score(te["label"], te["p"]))
    d_loc, d_glo = np.array(d_loc), np.array(d_glo)
    if len(d_loc) < 2:
        continue
    dd = d_loc - d_glo
    m, s = dd.mean(), dd.std(ddof=1)
    lo, hi = m - tcrit * s / math.sqrt(len(dd)), m + tcrit * s / math.sqrt(len(dd))
    rows.append(dict(pais=c, filas=int(sub.count()), AUC_local=round(d_loc.mean(), 4), AUC_global=round(d_glo.mean(), 4),
                     delta=round(m, 4), IC95_bajo=round(lo, 4), IC95_alto=round(hi, 4),
                     resultado=("local mejor" if lo > 0 else "global mejor" if hi < 0 else "sin diferencia significativa")))
    out(f"   {c:<12} local={d_loc.mean():.4f} global={d_glo.mean():.4f} delta={m:+.4f} [{lo:+.4f}; {hi:+.4f}]  ({time.time() - t0:.0f} s)")
loc_df = pd.DataFrame(rows)
rep.csv(loc_df, "modelo_local_vs_global.csv")
out("\nResumen:")
show(loc_df)
c2 = bool((loc_df["resultado"] == "local mejor").any()) if len(loc_df) else False
out(f"\nC2) Países donde el modelo local supera significativamente al global: "
    f"{list(loc_df.loc[loc_df['resultado'] == 'local mejor', 'pais'])}")
out(f"    Países donde el global supera al local: {list(loc_df.loc[loc_df['resultado'] == 'global mejor', 'pais'])}")
out(f"    C2 {'SE CUMPLE' if c2 else 'NO SE CUMPLE'}")

# ---- Figura: local vs global ---------------------------------------------------------------
# DESCRIPCIÓN PARA EL INFORME: diferencia de AUC (modelo local menos modelo global) en cada país seleccionado,
# con intervalo de confianza del 95 % calculado sobre las diferencias pareadas por pliegue de la validación
# cruzada. El modelo local se entrenó solo con canciones de ese país (sin la variable país); el global con todos
# los mercados. Los puntos a la derecha del cero indican que el modelo local discrimina mejor; a la izquierda,
# que el global es mejor. Argentina se destaca en rojo. Los intervalos son aproximados (pliegues no independientes).
if len(loc_df):
    d = loc_df.sort_values("delta")
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(d) + 1.3))
    yy = np.arange(len(d))
    colors = [COL_FOCO if c == FOCO else COL_BASE for c in d["pais"]]
    ax.hlines(yy, d["IC95_bajo"], d["IC95_alto"], color=colors, lw=1.8)
    ax.scatter(d["delta"], yy, color=colors, zorder=3, s=24)
    ax.axvline(0, color=COL_GLOBAL, ls="--", lw=1)
    ax.set_yticks(yy, d["pais"])
    ax.set_xlabel("Diferencia de AUC (modelo local menos modelo global)")
    savefig(fig, "f07_local_vs_global.png")

# =========================================================================================
# D) Argentina en detalle
# =========================================================================================
out("\n" + "=" * 70)
out(f"D) {FOCO.upper()} EN DETALLE")
if FOCO in avail:
    arg, resto = pdf[pdf["Country"] == FOCO], pdf[pdf["Country"] != FOCO]
    out(f"Filas {FOCO}: {len(arg):,} | resto: {len(resto):,} | tasa Top 50: {arg['label'].mean():.3f} vs {resto['label'].mean():.3f}")

    rows = []
    for att in ATTRS:
        d_, lo, hi, pv, n1, n2 = cohen_d(arg[att], resto[att])
        rows.append(dict(atributo=att, media_foco=arg[att].mean(), media_resto=resto[att].mean(), d=d_, IC95_bajo=lo, IC95_alto=hi, p=pv))
    mk = pd.DataFrame(rows)
    mk["q_BH"] = bh(mk["p"])
    mk["relevante"] = (mk["q_BH"] < 0.05) & (mk["d"].abs() >= 0.2)
    rep.csv(mk.round(5), "argentina_perfil_mercado.csv")
    out(f"\nD1) Perfil sonoro del mercado: canciones de {FOCO} frente a las de los demás países (d de Cohen)")
    out("    (las filas no son independientes: una canción puede estar en varios países; es una descripción, no una prueba exacta)")
    show(mk.round(3))
    c3 = bool(mk["relevante"].any())
    out(f"    C3 {'SE CUMPLE' if c3 else 'NO SE CUMPLE'}: atributos con q < 0,05 y |d| >= 0,2: {list(mk.loc[mk['relevante'], 'atributo'])}")

    g_arg = arg["Genre_new"].value_counts(normalize=True)
    g_res = resto["Genre_new"].value_counts(normalize=True)
    gen = pd.DataFrame({"pct_foco": 100 * g_arg, "pct_resto": 100 * g_res}).fillna(0)
    gen["dif_pp"] = gen["pct_foco"] - gen["pct_resto"]
    gen = gen.sort_values("pct_foco", ascending=False).head(12).round(2).reset_index().rename(columns={"index": "genero", "Genre_new": "genero"})
    rep.csv(gen, "argentina_generos.csv")
    out(f"\nD2) Géneros más frecuentes en {FOCO} (% de filas) frente al resto")
    show(gen)

    # ---- Figura: perfil del mercado argentino -------------------------------------------------
    # DESCRIPCIÓN PARA EL INFORME: tamaño del efecto (d de Cohen) de cada atributo de audio al comparar las
    # canciones del ranking argentino con las de los demás países. Los puntos a la derecha del cero indican que
    # el atributo es mayor en Argentina; a la izquierda, menor. Las barras son intervalos de confianza del 95 %.
    # Lectura: muestra en qué se diferencia el gusto del mercado argentino; |d| < 0,2 se considera un efecto
    # pequeño. Las filas no son independientes (una canción puede figurar en varios países).
    m = mk.sort_values("d")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    yy = np.arange(len(m))
    ax.hlines(yy, m["IC95_bajo"], m["IC95_alto"], color=COL_FOCO, lw=1.8)
    ax.scatter(m["d"], yy, color=COL_FOCO, zorder=3, s=26)
    ax.axvline(0, color=COL_GLOBAL, ls="--", lw=1)
    ax.axvspan(-0.2, 0.2, color="#ecf0f1", zorder=0)
    ax.set_yticks(yy, [ATTR_LABEL[a] for a in m["atributo"]])
    ax.set_xlabel("d de Cohen (Argentina menos resto de los mercados)")
    savefig(fig, "f07_argentina_perfil_mercado.png")

    # Similitud entre países: canciones compartidas (Jaccard) y perfil sonoro medio
    pa = sorted(avail)
    sidx = {u: i for i, u in enumerate(pd.unique(pdf["Uri"]))}
    M = np.zeros((len(pa), len(sidx)), dtype=np.int32)
    cidx = {c: i for i, c in enumerate(pa)}
    M[pdf["Country"].map(cidx).to_numpy(), pdf["Uri"].map(sidx).to_numpy()] = 1
    inter = M @ M.T
    sizes = np.diag(inter)
    jac = inter / (sizes[:, None] + sizes[None, :] - inter)
    jdf = pd.DataFrame(jac, index=pa, columns=pa)
    rep.csv(jdf.round(4).reset_index().rename(columns={"index": "pais"}), "similitud_jaccard.csv")

    z = (pdf[ATTRS] - pdf[ATTRS].mean()) / pdf[ATTRS].std()
    prof = z.groupby(pdf["Country"]).mean()
    dist = pd.DataFrame(np.linalg.norm(prof.to_numpy()[:, None, :] - prof.to_numpy()[None, :, :], axis=2), index=prof.index, columns=prof.index)
    near = pd.DataFrame({
        "vecino_por_canciones": jdf[FOCO].drop(FOCO).sort_values(ascending=False).head(8).index,
        "jaccard": jdf[FOCO].drop(FOCO).sort_values(ascending=False).head(8).round(3).values,
        "vecino_por_perfil_sonoro": dist[FOCO].drop(FOCO).sort_values().head(8).index,
        "distancia": dist[FOCO].drop(FOCO).sort_values().head(8).round(3).values,
    })
    rep.csv(near, "argentina_vecinos.csv")
    out(f"\nD3) Países más parecidos a {FOCO}: por canciones compartidas (Jaccard) y por perfil sonoro medio (distancia euclídea de z-scores)")
    show(near)

    # ---- Figura: similitud entre países ------------------------------------------------------
    # DESCRIPCIÓN PARA EL INFORME: mapa de calor de la similitud de Jaccard entre los repertorios de cada par de
    # países (proporción de canciones compartidas sobre el total de canciones distintas de ambos rankings). Los
    # países se ordenaron por agrupamiento jerárquico, de modo que los mercados con repertorios parecidos quedan
    # juntos (por ejemplo, bloques lingüísticos o regionales). Argentina se destaca en rojo. Lectura: colores más
    # intensos indican mayor solapamiento de canciones entre los dos mercados.
    o = leaves_list(linkage(1 - jac[np.triu_indices(len(pa), 1)], method="average"))
    jo = jdf.iloc[o, o]
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    im = ax.imshow(jo.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(len(jo)), jo.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(jo)), jo.index, fontsize=7)
    for labs in (ax.get_xticklabels(), ax.get_yticklabels()):
        for lab in labs:
            if lab.get_text() == FOCO:
                lab.set_color(COL_FOCO)
                lab.set_fontweight("bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Similitud de Jaccard (canciones compartidas)")
    savefig(fig, "f07_similitud_paises.png")
else:
    c3 = False
    out(f"   {FOCO} no está en los datos.")

# =========================================================================================
# Veredicto sobre H3
# =========================================================================================
out("\n" + "=" * 70)
out("VEREDICTO SOBRE H3 (criterios fijados de antemano)")
out(f"  C1 (el AUC difiere entre países, intervalos extremos sin solapar): {'SÍ' if c1 else 'NO'}")
out(f"  C2 (algún modelo local supera significativamente al global):      {'SÍ' if c2 else 'NO'}")
out(f"  C3 (el perfil de {FOCO} difiere en algún atributo, q<0,05 y |d|>=0,2): {'SÍ' if c3 else 'NO'}")
n_ok = int(c1) + int(c2) + int(c3)
out(f"  Criterios cumplidos: {n_ok} de 3 -> H3 {'respaldada' if n_ok == 3 else 'respaldada parcialmente' if n_ok > 0 else 'no respaldada'}")

rep.done()
spark.stop()
