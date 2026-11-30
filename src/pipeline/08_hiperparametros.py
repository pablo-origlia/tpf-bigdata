"""
Etapa 08 - Ajuste de hiperparámetros (validación cruzada ANIDADA y agrupada por canción)

Objetivos:
  1. Medir cuánto mejora cada algoritmo (GBT, random forest, regresión logística) al ajustar sus
     hiperparámetros, frente a la configuración por defecto de las etapas 05 a 07.
  2. Repetir la comparación modelo local vs modelo global (etapa 07) con el modelo ajustado, para ver si la
     ventaja de los modelos locales sobrevive o se debía a la limitada capacidad del global.

Diseño (evita el sesgo optimista de ajustar y evaluar sobre los mismos datos):
  - Pliegues EXTERNOS (K=5), agrupados por canción (Uri): cada uno actúa de conjunto de prueba.
  - Dentro del entrenamiento de cada pliegue externo, un CrossValidator con pliegues INTERNOS (3), también
    agrupados por canción (parámetro foldCol), elige los hiperparámetros por AUC.
  - Se reentrena con la mejor combinación y se evalúa en el pliegue externo; se compara con la configuración
    por defecto en los mismos pliegues (diferencias pareadas con IC 95 %).
  - Hiperparámetros de consenso = combinación elegida con mayor frecuencia en los pliegues externos.

Grillas:
  GBT                : maxDepth {3, 5, 7} x maxIter {30, 80} x stepSize {0.1, 0.3}   (12)
  Random forest      : numTrees {50, 150} x maxDepth {8, 12}                          (4)
  Regresión logística: regParam {0, 0.001, 0.01, 0.1} x elasticNetParam {0, 0.5}      (8)

Uso:    python src/pipeline/08_hiperparametros.py [--rapido] [--algoritmos gbt,rf,lr]
        --rapido       3 pliegues externos, 2 internos y grillas reducidas (prueba)
        --algoritmos   subconjunto a ajustar (por defecto los tres; "gbt" es la opción más rápida)
Requiere: etapa 02 (final_clean.parquet).
Salida: results/08_hiperparametros/{reporte.txt y tablas CSV}
        docs/informe/figuras/f08_*.png   (figuras SIN leyenda; la numeración la define el informe)
Informe: Desarrollo (ajuste de hiperparámetros) y Discusión (cautela de la etapa 07).
"""
import math
import sys
import time
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F
from scipy import stats
from sklearn.metrics import roc_auc_score

from tpf import config
from tpf.modeling import FULL_GROUPS, class_weights, pipeline, spec
from tpf.report import Report
from tpf.spark_session import get_spark

RAPIDO = "--rapido" in sys.argv
ALGS = ["gbt", "rf", "lr"]
if "--algoritmos" in sys.argv:
    ALGS = [a.strip().lower() for a in sys.argv[sys.argv.index("--algoritmos") + 1].split(",")]
    assert set(ALGS) <= {"gbt", "rf", "lr"}, "--algoritmos admite: gbt, rf, lr"
K = 3 if RAPIDO else config.K_FOLDS          # pliegues externos
K_IN = 2 if RAPIDO else 3                    # pliegues internos
FOCO = "Argentina"
LOCAL_COUNTRIES = ["Argentina", "USA", "UK", "Global", "Spain", "Mexico", "Brazil", "Chile", "Germany", "France", "Indonesia"]
NOMBRE = {"gbt": "GBT", "rf": "Random forest", "lr": "Regresión logística"}
FIG_DIR = config.FIGURAS_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

rep = Report("08_hiperparametros")
out, show = rep.out, rep.show
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
COL_DEF, COL_AJU, COL_FOCO = "#7f8c8d", "#1f4e79", "#c0392b"


def savefig(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    out(f"   figura guardada: {p}")


def tci(x):
    """Media e IC 95 % (t de Student) de un vector de diferencias o métricas por pliegue."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * s / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return m, m - h, m + h


# ------------------------------------------------------------------ fábricas de algoritmos y grillas
def make(alg, **p):
    if alg == "gbt":
        return GBTClassifier(featuresCol="features", labelCol="label", weightCol="w", seed=42, **{"maxIter": 30, "maxDepth": 5, **p})
    if alg == "rf":
        return RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="w", seed=42, **{"numTrees": 50, "maxDepth": 8, **p})
    return LogisticRegression(featuresCol="features", labelCol="label", weightCol="w", **{"maxIter": 50, **p})


def grid(alg, algo):
    b = ParamGridBuilder()
    if alg == "gbt":
        b.addGrid(algo.maxDepth, [3, 5] if RAPIDO else [3, 5, 7]).addGrid(algo.maxIter, [30] if RAPIDO else [30, 80]).addGrid(algo.stepSize, [0.1, 0.3])
    elif alg == "rf":
        b.addGrid(algo.numTrees, [50] if RAPIDO else [50, 150]).addGrid(algo.maxDepth, [8, 12])
    else:
        b.addGrid(algo.regParam, [0.0, 0.01] if RAPIDO else [0.0, 0.001, 0.01, 0.1]).addGrid(algo.elasticNetParam, [0.0] if RAPIDO else [0.0, 0.5])
    return b.build()




def metrics(pred):
    return dict(AUC=ev_auc.evaluate(pred), AUC_PR=ev_pr.evaluate(pred), F1=ev_f1.evaluate(pred))


spark = get_spark("tpf-hiperparametros")
# los evaluadores requieren la sesión Spark ya iniciada
ev_auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
ev_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
ev_f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
df = (spark.read.parquet(str(config.FINAL_CLEAN_PQ))
      .withColumn("label", F.col("Top50_dummy"))
      .withColumn("fold", F.abs(F.hash(F.col("Uri"))) % K)
      .withColumn("inner", F.abs(F.hash(F.concat(F.col("Uri"), F.lit("_interno")))) % K_IN)
      .cache())
out(f"Filas: {df.count():,} | pliegues externos: {K} | internos: {K_IN} | algoritmos: {ALGS} | modo: {'RÁPIDO' if RAPIDO else 'COMPLETO'}")
num, cat = spec(FULL_GROUPS)

# =========================================================================================
# A) Ajuste con validación cruzada anidada
# =========================================================================================
out("\n" + "=" * 70)
out("A) AJUSTE DE HIPERPARÁMETROS (validación cruzada anidada, pliegues agrupados por canción)")
rows, chosen = [], {a: [] for a in ALGS}
for alg in ALGS:
    n_comb = len(grid(alg, make(alg)))
    out(f"\n--- {NOMBRE[alg]}: {n_comb} combinaciones x {K_IN} pliegues internos x {K} pliegues externos ---")
    for k in range(K):
        t0 = time.time()
        train = class_weights(df.filter(F.col("fold") != k))
        test = df.filter(F.col("fold") == k)
        algo = make(alg)
        pipe = pipeline(num, cat, algo)
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid(alg, algo), evaluator=ev_auc,
                            numFolds=K_IN, foldCol="inner", seed=42, parallelism=1)
        cvm = cv.fit(train)
        best_i = int(np.argmax(cvm.avgMetrics))
        best = {p.name: v for p, v in cvm.getEstimatorParamMaps()[best_i].items()}
        m_aju = metrics(cvm.transform(test))
        m_def = metrics(pipeline(num, cat, make(alg)).fit(train).transform(test))
        chosen[alg].append(dict(pliegue=k, params=tuple(sorted(best.items())), AUC_interno=float(cvm.avgMetrics[best_i])))
        for cfg, m in (("defecto", m_def), ("ajustado", m_aju)):
            rows.append(dict(algoritmo=NOMBRE[alg], pliegue=k, configuracion=cfg, **m))
        out(f"   pliegue {k}: mejor={best}  AUC interno={cvm.avgMetrics[best_i]:.4f} | prueba: defecto={m_def['AUC']:.4f} "
            f"ajustado={m_aju['AUC']:.4f}  ({time.time() - t0:.0f} s)")

res = pd.DataFrame(rows)
rep.csv(res.round(5), "auc_defecto_vs_ajustado_por_pliegue.csv")

summ = []
for alg in ALGS:
    r = res[res["algoritmo"] == NOMBRE[alg]]
    d = r[r["configuracion"] == "defecto"].sort_values("pliegue")
    a = r[r["configuracion"] == "ajustado"].sort_values("pliegue")
    for met in ("AUC", "AUC_PR", "F1"):
        md, lod, hid = tci(d[met])
        ma, loa, hia = tci(a[met])
        dm, dlo, dhi = tci(a[met].to_numpy() - d[met].to_numpy())
        summ.append(dict(algoritmo=NOMBRE[alg], metrica=met, defecto=round(md, 4), defecto_IC_bajo=round(lod, 4), defecto_IC_alto=round(hid, 4),
                         ajustado=round(ma, 4), ajustado_IC_bajo=round(loa, 4), ajustado_IC_alto=round(hia, 4),
                         delta=round(dm, 4), delta_IC_bajo=round(dlo, 4), delta_IC_alto=round(dhi, 4),
                         significativo="sí" if (dlo > 0 or dhi < 0) else "no"))
summ = pd.DataFrame(summ)
rep.csv(summ, "resumen_ajuste.csv")
out("\n" + "=" * 70)
out("RESUMEN: configuración por defecto frente a ajustada (media de pliegues externos; IC 95 % t de Student)")
show(summ[summ["metrica"] == "AUC"].drop(columns="metrica"))
out("\nOtras métricas (delta ajustado - defecto):")
show(summ[summ["metrica"] != "AUC"][["algoritmo", "metrica", "defecto", "ajustado", "delta", "delta_IC_bajo", "delta_IC_alto", "significativo"]])

# hiperparámetros elegidos y consenso
cons = {}
hp_rows = []
out("\nHIPERPARÁMETROS ELEGIDOS POR PLIEGUE EXTERNO")
for alg in ALGS:
    cnt = Counter(c["params"] for c in chosen[alg])
    tie = {p: np.mean([c["AUC_interno"] for c in chosen[alg] if c["params"] == p]) for p in cnt}
    mejor = sorted(cnt, key=lambda p: (-cnt[p], -tie[p]))[0]
    cons[alg] = dict(mejor)
    for c in chosen[alg]:
        hp_rows.append(dict(algoritmo=NOMBRE[alg], pliegue=c["pliegue"], AUC_interno=round(c["AUC_interno"], 4),
                            **{k: v for k, v in c["params"]}))
    out(f"  {NOMBRE[alg]:<20} consenso: {dict(mejor)}  (elegido en {cnt[mejor]} de {K} pliegues; combinaciones distintas: {len(cnt)})")
rep.csv(pd.DataFrame(hp_rows), "hiperparametros_elegidos.csv")

# ---- Figura: AUC por defecto frente a ajustado ----------------------------------------------
# DESCRIPCIÓN PARA EL INFORME: AUC de cada algoritmo con su configuración por defecto (gris) y con los
# hiperparámetros ajustados por validación cruzada anidada (azul). Cada punto es la media de los pliegues
# externos de la validación cruzada agrupada por canción y la barra su intervalo de confianza del 95 %.
# Lectura: la distancia entre los dos puntos de cada algoritmo es la ganancia atribuible al ajuste; si los
# intervalos se solapan y la diferencia pareada no es significativa, el ajuste no mejora de forma apreciable.
fig, ax = plt.subplots(figsize=(6.4, 0.9 * len(ALGS) + 1.2))
for i, alg in enumerate(ALGS):
    s = summ[(summ["algoritmo"] == NOMBRE[alg]) & (summ["metrica"] == "AUC")].iloc[0]
    for dy, (v, lo, hi, c, lab) in zip((0.14, -0.14), ((s["defecto"], s["defecto_IC_bajo"], s["defecto_IC_alto"], COL_DEF, "Configuración por defecto"),
                                                       (s["ajustado"], s["ajustado_IC_bajo"], s["ajustado_IC_alto"], COL_AJU, "Hiperparámetros ajustados"))):
        ax.hlines(i + dy, lo, hi, color=c, lw=2)
        ax.scatter(v, i + dy, color=c, s=28, zorder=3, label=lab if i == 0 else None)
ax.set_yticks(range(len(ALGS)), [NOMBRE[a] for a in ALGS])
ax.invert_yaxis()
ax.set_xlabel("AUC (validación cruzada externa agrupada por canción)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
savefig(fig, "f08_auc_defecto_vs_ajustado.png")

# =========================================================================================
# B) Modelo local frente a modelo global con los hiperparámetros ajustados (GBT)
# =========================================================================================
if "gbt" in ALGS:
    out("\n" + "=" * 70)
    out(f"B) MODELO LOCAL FRENTE A GLOBAL CON GBT AJUSTADO  (hiperparámetros de consenso: {cons['gbt']})")
    out("   Nota: los hiperparámetros de consenso se eligieron con todos los datos; se aplican por igual al modelo global y a los locales,")
    out("   por lo que la comparación entre ambos es justa aunque el nivel absoluto de AUC sea algo optimista.")
    cfgs = {"defecto": {}, "ajustado": cons["gbt"]}

    def oof_global(params):
        parts = []
        for k in range(K):
            train = class_weights(df.filter(F.col("fold") != k))
            test = df.filter(F.col("fold") == k)
            pr = pipeline(num, cat, make("gbt", **params)).fit(train).transform(test)
            parts.append(pr.select("Uri", "Country", "label", "fold", vector_to_array("probability")[1].alias("p")).toPandas())
        return pd.concat(parts, ignore_index=True)

    t0 = time.time()
    oof = {n: oof_global(p) for n, p in cfgs.items()}
    out(f"   predicciones globales fuera de muestra (defecto y ajustado): {time.time() - t0:.0f} s")
    for n in cfgs:
        out(f"   AUC global ({n}): {roc_auc_score(oof[n]['label'], oof[n]['p']):.4f}")

    avail = set(df.select("Country").distinct().toPandas()["Country"])
    locales = [c for c in LOCAL_COUNTRIES if c in avail]
    num_l, cat_l = spec([g for g in FULL_GROUPS if g != "pais"])
    res_loc = []
    for c in locales:
        t0 = time.time()
        sub = df.filter(F.col("Country") == c)
        auc = {(n, t): [] for n in cfgs for t in ("local", "global")}
        for k in range(K):
            train, test = class_weights(sub.filter(F.col("fold") != k)), sub.filter(F.col("fold") == k)
            mm = train.agg(F.min("label"), F.max("label")).collect()[0]
            tes = {n: oof[n][(oof[n]["Country"] == c) & (oof[n]["fold"] == k)] for n in cfgs}
            if mm[0] == mm[1] or any(len(t) == 0 or t["label"].nunique() < 2 for t in tes.values()):
                for key in auc:
                    auc[key].append(float("nan"))
                continue
            for n, p in cfgs.items():
                pl = pipeline(num_l, cat_l, make("gbt", **p)).fit(train).transform(test).select("label", vector_to_array("probability")[1].alias("p")).toPandas()
                auc[(n, "local")].append(roc_auc_score(pl["label"], pl["p"]))
                auc[(n, "global")].append(roc_auc_score(tes[n]["label"], tes[n]["p"]))
        row = dict(pais=c, filas=int(sub.count()))
        for n in cfgs:
            d = np.array(auc[(n, "local")]) - np.array(auc[(n, "global")])
            m, lo, hi = tci(d)
            row.update({f"delta_{n}": round(m, 4), f"IC_bajo_{n}": round(lo, 4), f"IC_alto_{n}": round(hi, 4),
                        f"AUC_local_{n}": round(np.nanmean(auc[(n, 'local')]), 4), f"AUC_global_{n}": round(np.nanmean(auc[(n, 'global')]), 4),
                        f"resultado_{n}": "local mejor" if lo > 0 else "global mejor" if hi < 0 else "sin diferencia significativa"})
        res_loc.append(row)
        out(f"   {c:<12} delta defecto={row['delta_defecto']:+.4f} [{row['IC_bajo_defecto']:+.4f}; {row['IC_alto_defecto']:+.4f}] | "
            f"ajustado={row['delta_ajustado']:+.4f} [{row['IC_bajo_ajustado']:+.4f}; {row['IC_alto_ajustado']:+.4f}]  ({time.time() - t0:.0f} s)")
    loc = pd.DataFrame(res_loc)
    rep.csv(loc, "local_vs_global_ajustado.csv")
    out("\nResumen:")
    show(loc[["pais", "filas", "AUC_local_defecto", "AUC_global_defecto", "delta_defecto", "resultado_defecto",
              "AUC_local_ajustado", "AUC_global_ajustado", "delta_ajustado", "resultado_ajustado"]])
    nd, na = int((loc["resultado_defecto"] == "local mejor").sum()), int((loc["resultado_ajustado"] == "local mejor").sum())
    out(f"\nMercados donde el modelo local supera significativamente al global: {nd} de {len(loc)} con la configuración por defecto; "
        f"{na} de {len(loc)} con el GBT ajustado.")
    out(f"Diferencia media local - global: {loc['delta_defecto'].mean():+.4f} (defecto) -> {loc['delta_ajustado'].mean():+.4f} (ajustado)")
    if FOCO in set(loc["pais"]):
        r = loc[loc["pais"] == FOCO].iloc[0]
        out(f"{FOCO}: {r['delta_defecto']:+.4f} [{r['IC_bajo_defecto']:+.4f}; {r['IC_alto_defecto']:+.4f}] -> "
            f"{r['delta_ajustado']:+.4f} [{r['IC_bajo_ajustado']:+.4f}; {r['IC_alto_ajustado']:+.4f}]")

    # ---- Figura: ventaja local antes y después del ajuste ------------------------------------
    # DESCRIPCIÓN PARA EL INFORME: diferencia de AUC entre el modelo local (entrenado solo con canciones del país)
    # y el modelo global, en cada mercado seleccionado, con la configuración por defecto (gris) y con los
    # hiperparámetros ajustados (azul); las barras son intervalos de confianza del 95 % de las diferencias
    # pareadas por pliegue. Los puntos a la derecha del cero indican ventaja del modelo local. Lectura: si tras el
    # ajuste los puntos azules se acercan al cero, parte de la ventaja local se debía a la limitada capacidad del
    # modelo global; si se mantienen, la ventaja refleja heterogeneidad real entre mercados. Argentina en rojo.
    d = loc.sort_values("delta_defecto")
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(d) + 1.3))
    yy = np.arange(len(d))
    for dy, n, c in ((0.16, "defecto", COL_DEF), (-0.16, "ajustado", COL_AJU)):
        ax.hlines(yy + dy, d[f"IC_bajo_{n}"], d[f"IC_alto_{n}"], color=c, lw=1.6)
        ax.scatter(d[f"delta_{n}"], yy + dy, color=c, s=22, zorder=3, label="Configuración por defecto" if n == "defecto" else "Hiperparámetros ajustados")
    ax.axvline(0, color="#34495e", ls="--", lw=1)
    ax.set_yticks(yy, d["pais"])
    for lab, c in zip(ax.get_yticklabels(), d["pais"]):
        if c == FOCO:
            lab.set_color(COL_FOCO)
            lab.set_fontweight("bold")
    ax.set_xlabel("Diferencia de AUC (modelo local menos modelo global)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    savefig(fig, "f08_local_vs_global_ajustado.png")

# =========================================================================================
# Conclusión
# =========================================================================================
out("\n" + "=" * 70)
out("CONCLUSIONES DE LA ETAPA")
for alg in ALGS:
    s = summ[(summ["algoritmo"] == NOMBRE[alg]) & (summ["metrica"] == "AUC")].iloc[0]
    out(f"  {NOMBRE[alg]:<20} AUC {s['defecto']:.4f} -> {s['ajustado']:.4f}  (delta {s['delta']:+.4f} [{s['delta_IC_bajo']:+.4f}; {s['delta_IC_alto']:+.4f}], "
        f"{'significativo' if s['significativo'] == 'sí' else 'no significativo'})")
rep.done()
spark.stop()
