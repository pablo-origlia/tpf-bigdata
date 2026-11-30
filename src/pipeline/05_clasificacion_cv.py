"""Etapa 05 - Clasificación (Top50_dummy) con validación cruzada agrupada por canción

Decisiones metodológicas:
  1. Objetivo: Top50_dummy.  2. Artist_followers siempre aparte (posible fuga: medido en nov-2020).
  3. Country como variable categórica.  4. K=5 pliegues agrupados por canción (Uri).

Bloques: A) incremental (audio -> +género -> +metadatos -> +tiempo -> +país -> +followers);
B) ablación (se quita un grupo por vez, GBT); C) letras (subconjunto con/sin variables de letra);
D) diferencias pareadas de AUC con IC 95 %; E) importancia de variables agrupada.

Uso:    python src/pipeline/05_clasificacion_cv.py [--rapido]
Requiere: etapa 02 (final_clean.parquet).
Salida: results/05_clasificacion/{reporte.txt, cv_por_pliegue.csv, cv_resumen.csv,
        cv_diferencias_pareadas.csv, importancia_variables.csv}
Informe: Desarrollo (modelos de clasificación) y Discusión.
"""
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import functions as F

from tpf import config
from tpf.final_db import load_final_clean
from tpf.modeling import GROUPS, spec, pipeline
from tpf.report import Report
from tpf.spark_session import get_spark

RAPIDO = "--rapido" in sys.argv
K = 3 if RAPIDO else config.K_FOLDS
T975 = config.T975[K]                  # t de Student (0.975, K-1 g.l.)
FINAL_CSV = str(config.FINAL_CSV)
CLEAN_PQ = str(config.FINAL_CLEAN_PQ)
rep = Report("05_clasificacion", "reporte.txt")
out = rep.out
show = rep.show


spark = get_spark("tpf-modelos-v2")

# ------------------------------------------------------------------ datos
if os.path.exists(CLEAN_PQ):
    df = spark.read.parquet(CLEAN_PQ)
    out(f"Datos: {CLEAN_PQ}")
else:
    df, _ = load_final_clean(spark, FINAL_CSV)
    out("Datos: leídos y limpiados desde el CSV")
df = (df.withColumn("label", F.col("Top50_dummy"))
        .withColumn("fold", F.abs(F.hash(F.col("Uri"))) % K)
        .cache())
n = df.count()
lyr = df.filter(F.col("syuzhet_norm").isNotNull()).cache()
out(f"Filas: {n:,} | Canciones: {df.select('Uri').distinct().count():,} | pliegues: {K} | modo: {'RÁPIDO' if RAPIDO else 'COMPLETO'}")
out("Filas por pliegue:", {int(r['fold']): r['count'] for r in df.groupBy('fold').count().orderBy('fold').collect()})
out("Tasa Top50 por pliegue:", {int(r['fold']): round(r['avg(label)'], 3) for r in df.groupBy('fold').avg('label').orderBy('fold').collect()})

# ------------------------------------------------------------------ grupos de variables


ALGOS = {
    "LogReg": lambda: LogisticRegression(featuresCol="features", labelCol="label", weightCol="w", maxIter=50),
    "RandomForest": lambda: RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="w",
                                                   numTrees=50, maxDepth=8, seed=42),
    "GBT": lambda: GBTClassifier(featuresCol="features", labelCol="label", weightCol="w", maxIter=30, maxDepth=5, seed=42),
}
MODELS_ALL = ["GBT"] if RAPIDO else ["LogReg", "RandomForest", "GBT"]

auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
aupr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
records = []


def run_cv(exp, data, groups, models):
    num, cat = spec(groups)
    for m in models:
        t0 = time.time()
        aucs = []
        for k in range(K):
            train, test = data.filter(F.col("fold") != k), data.filter(F.col("fold") == k).withColumn("w", F.lit(1.0))
            pos = train.filter("label = 1").count()
            neg = train.filter("label = 0").count()
            train = train.withColumn("w", F.when(F.col("label") == 1, F.lit(neg / max(pos, 1))).otherwise(F.lit(1.0)))
            pred = pipeline(num, cat, ALGOS[m]()).fit(train).transform(test)
            r = dict(experimento=exp, modelo=m, pliegue=k, AUC=auc.evaluate(pred),
                     AUC_PR=aupr.evaluate(pred), F1=f1.evaluate(pred), n_vars=len(num) + len(cat))
            records.append(r)
            aucs.append(r["AUC"])
        out(f"   {exp:<34} {m:<13} AUC = {np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f}   ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ A) incremental
out("\n" + "=" * 70)
out("A) MODELOS INCREMENTALES (todas las filas)")
INCR = [
    ("E1 audio", ["audio"]),
    ("E2 +género", ["audio", "genero"]),
    ("E3 +metadatos", ["audio", "genero", "meta"]),
    ("E4 +tiempo", ["audio", "genero", "meta", "tiempo"]),
    ("E5 +país", ["audio", "genero", "meta", "tiempo", "pais"]),
    ("E6 +followers (fuga?)", ["audio", "genero", "meta", "tiempo", "pais", "followers"]),
]
for exp, g in INCR:
    run_cv(exp, df, g, MODELS_ALL)

# ------------------------------------------------------------------ B) ablación
out("\n" + "=" * 70)
out("B) ABLACIÓN (modelo E5 sin followers; se quita un grupo por vez; GBT)")
FULL = ["audio", "genero", "meta", "tiempo", "pais"]
for g in FULL:
    run_cv(f"E5 sin {g}", df, [x for x in FULL if x != g], ["GBT"])

# ------------------------------------------------------------------ C) letras
out("\n" + "=" * 70)
out(f"C) SUBCONJUNTO CON LETRAS ({lyr.count():,} filas)")
run_cv("L0 E5 (subset letras)", lyr, FULL, MODELS_ALL)
run_cv("L1 E5 + letras", lyr, FULL + ["letras"], MODELS_ALL)

res = pd.DataFrame(records)
rep.csv(res, "cv_por_pliegue.csv")

# ------------------------------------------------------------------ resumen
summ = (res.groupby(["experimento", "modelo"])
        .agg(AUC=("AUC", "mean"), AUC_sd=("AUC", lambda s: s.std(ddof=1)), AUC_PR=("AUC_PR", "mean"),
             F1=("F1", "mean"), n_vars=("n_vars", "first")).reset_index())
summ["IC95_bajo"] = summ["AUC"] - T975 * summ["AUC_sd"] / math.sqrt(K)
summ["IC95_alto"] = summ["AUC"] + T975 * summ["AUC_sd"] / math.sqrt(K)
summ = summ.round(4)
rep.csv(summ, "cv_resumen.csv")
out("\n" + "=" * 70)
out(f"RESUMEN (media de {K} pliegues; IC 95% con t de Student)")
out(summ.to_string(index=False))

# ------------------------------------------------------------------ D) diferencias pareadas
out("\n" + "=" * 70)
out("D) DIFERENCIAS PAREADAS DE AUC (B - A) por pliegue")
out("   Nota: los pliegues comparten datos de entrenamiento, por lo que los IC son aproximados (levemente optimistas).")
piv = res.pivot_table(index=["modelo", "pliegue"], columns="experimento", values="AUC")
COMP = [("E1 audio", "E2 +género", "aporte del género"),
        ("E2 +género", "E3 +metadatos", "aporte de metadatos"),
        ("E3 +metadatos", "E4 +tiempo", "aporte de variables de tiempo"),
        ("E4 +tiempo", "E5 +país", "aporte del país"),
        ("E5 +país", "E6 +followers (fuga?)", "aporte de Artist_followers"),
        ("L0 E5 (subset letras)", "L1 E5 + letras", "aporte de las letras")]
rows = []
for a, b, lab in COMP:
    for m in MODELS_ALL:
        try:
            d = (piv.loc[m][b] - piv.loc[m][a]).dropna().to_numpy()
        except KeyError:
            continue
        mean, sd = d.mean(), d.std(ddof=1)
        lo, hi = mean - T975 * sd / math.sqrt(len(d)), mean + T975 * sd / math.sqrt(len(d))
        rows.append(dict(comparacion=lab, modelo=m, delta_AUC=round(mean, 4), IC95_bajo=round(lo, 4), IC95_alto=round(hi, 4),
                         significativo="sí" if lo > 0 or hi < 0 else "no"))
dd = pd.DataFrame(rows)
rep.csv(dd, "cv_diferencias_pareadas.csv")
out(dd.to_string(index=False))

# ------------------------------------------------------------------ E) importancia
out("\n" + "=" * 70)
out("E) IMPORTANCIA DE VARIABLES (GBT, modelo E5, todos los datos)")
num, cat = spec(FULL)
w = df.withColumn("w", F.when(F.col("label") == 1, F.lit(2.4)).otherwise(F.lit(1.0)))
fit = pipeline(num, cat, ALGOS["GBT"]()).fit(w)
imp = fit.stages[-1].featureImportances.toArray()
attrs = fit.transform(w.limit(5)).schema["raw"].metadata["ml_attr"]["attrs"]
names = {a["idx"]: a["name"] for kind in attrs.values() for a in kind}
group_of = {}
for g, (gn, gc) in GROUPS.items():
    for c in gn:
        group_of[f"{c}_imp"] = g
    for c in gc:
        group_of[c] = g
rows = []
for i, v in enumerate(imp):
    nm = names.get(i, f"f{i}")
    g = group_of.get(nm) or next((grp for key, grp in group_of.items() if nm.startswith(key)), "otros")
    rows.append(dict(variable=nm, grupo=g, importancia=float(v)))
im = pd.DataFrame(rows).sort_values("importancia", ascending=False)
rep.csv(im, "importancia_variables.csv")
out("Por grupo:")
out(im.groupby("grupo")["importancia"].sum().sort_values(ascending=False).round(4).to_string())
out("\nTop 15 variables:")
out(im.head(15).round(4).to_string(index=False))

rep.done()
spark.stop()
