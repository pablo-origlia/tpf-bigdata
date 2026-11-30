"""Etapa 06 - Regresión (log(Popularity) y log(dias_en_chart)) con validación cruzada agrupada por canción

Mismo diseño que la etapa 05 (mismos pliegues y grupos de variables) para poder comparar
clasificación y regresión. Línea base: predecir la media.

Bloques por objetivo: 0) línea base; A) incremental; B) ablación; C) letras;
D) diferencias pareadas de R² con IC 95 %; E) importancia de variables.

Uso:    python src/pipeline/06_regresion_cv.py [--rapido]
Requiere: etapas 02 y 04.
Salida: results/06_regresion/{reporte.txt, reg_por_pliegue.csv, reg_resumen.csv,
        reg_diferencias_pareadas.csv, reg_importancia.csv}
Informe: Desarrollo (modelos de regresión) y Discusión.
"""
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import functions as F

from tpf import config
from tpf.final_db import load_final_clean
from tpf.modeling import GROUPS, spec, pipeline
from tpf.report import Report
from tpf.spark_session import get_spark

RAPIDO = "--rapido" in sys.argv
K = 3 if RAPIDO else config.K_FOLDS
T975 = config.T975[K]
FINAL_CSV = str(config.FINAL_CSV)
CLEAN_PQ = str(config.FINAL_CLEAN_PQ)
RECALC_PQ = str(config.POPULARITY_PQ)
rep = Report("06_regresion", "reporte.txt")
out = rep.out
show = rep.show


spark = get_spark("tpf-regresion")

# ------------------------------------------------------------------ datos
if os.path.exists(CLEAN_PQ):
    final = spark.read.parquet(CLEAN_PQ)
else:
    final, _ = load_final_clean(spark, FINAL_CSV)
recalc = spark.read.parquet(RECALC_PQ).select(F.col("country").alias("Country"), F.col("uri").alias("Uri"),
                                              "dias_en_chart", "mejor_posicion")
df = (final.join(recalc, ["Country", "Uri"], "inner")
      .withColumn("y_logpop", F.log("Popularity"))
      .withColumn("y_logdias", F.log(F.col("dias_en_chart").cast("double")))
      .withColumn("fold", F.abs(F.hash(F.col("Uri"))) % K)
      .cache())
n = df.count()
out(f"Filas (Final x recalculado): {n:,} | pliegues: {K} | modo: {'RÁPIDO' if RAPIDO else 'COMPLETO'}")
out(f"Filas de la Final database sin pareja en el recalculado: {final.count() - n:,}")


ALGOS = {
    "LinReg": lambda: LinearRegression(featuresCol="features", labelCol="label", regParam=0.001, maxIter=100),
    "RandomForest": lambda: RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=50, maxDepth=8, seed=42),
    "GBT": lambda: GBTRegressor(featuresCol="features", labelCol="label", maxIter=30, maxDepth=5, seed=42),
}
ev = {m: RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName=m) for m in ("rmse", "mae", "r2")}
ALL3 = ["GBT"] if RAPIDO else ["LinReg", "RandomForest", "GBT"]
records = []


def run_cv(obj, exp, data, groups, models):
    num, cat = spec(groups)
    data = data.withColumn("label", F.col(obj))
    for m in models:
        t0, r2s = time.time(), []
        for k in range(K):
            train, test = data.filter(F.col("fold") != k), data.filter(F.col("fold") == k)
            pred = pipeline(num, cat, ALGOS[m]()).fit(train).transform(test)
            r = dict(objetivo=obj, experimento=exp, modelo=m, pliegue=k, RMSE=ev["rmse"].evaluate(pred),
                     MAE=ev["mae"].evaluate(pred), R2=ev["r2"].evaluate(pred), n_vars=len(num) + len(cat))
            records.append(r)
            r2s.append(r["R2"])
        out(f"   {exp:<30} {m:<13} R² = {np.mean(r2s):.4f} ± {np.std(r2s, ddof=1):.4f}   ({time.time() - t0:.0f} s)")


def baseline(obj):
    data = df.withColumn("label", F.col(obj))
    for k in range(K):
        mu = data.filter(F.col("fold") != k).agg(F.avg("label")).collect()[0][0]
        pred = data.filter(F.col("fold") == k).withColumn("prediction", F.lit(float(mu)))
        records.append(dict(objetivo=obj, experimento="E0 línea base (media)", modelo="Media", pliegue=k,
                            RMSE=ev["rmse"].evaluate(pred), MAE=ev["mae"].evaluate(pred), R2=ev["r2"].evaluate(pred), n_vars=0))


OBJ = [("y_logpop", "log(Popularity)"), ("y_logdias", "log(dias_en_chart)")]
FULL = ["audio", "genero", "meta", "tiempo", "pais"]
INCR = [("E1 audio", ["audio"], ALL3), ("E2 +género", ["audio", "genero"], ["GBT"]),
        ("E3 +metadatos", ["audio", "genero", "meta"], ["GBT"]),
        ("E4 +tiempo", ["audio", "genero", "meta", "tiempo"], ["GBT"]),
        ("E5 +país", FULL, ALL3), ("E6 +followers (fuga?)", FULL + ["followers"], ALL3)]

for obj, label in OBJ:
    out("\n" + "#" * 70)
    out(f"OBJETIVO: {label}")
    out("#" * 70)
    d = df.select(F.avg(obj).alias("media"), F.stddev(obj).alias("sd"), F.min(obj).alias("min"), F.max(obj).alias("max")).toPandas()
    out("Descripción:", d.round(3).to_dict("records")[0])
    baseline(obj)
    out("\nA) INCREMENTAL")
    for exp, g, models in INCR:
        run_cv(obj, exp, df, g, models)
    out("\nB) ABLACIÓN (E5 sin un grupo; GBT)")
    for g in FULL:
        run_cv(obj, f"E5 sin {g}", df, [x for x in FULL if x != g], ["GBT"])
    out("\nC) SUBCONJUNTO CON LETRAS (GBT)")
    lyr = df.filter(F.col("syuzhet_norm").isNotNull())
    run_cv(obj, "L0 E5 (subset letras)", lyr, FULL, ["GBT"])
    run_cv(obj, "L1 E5 + letras", lyr, FULL + ["letras"], ["GBT"])

res = pd.DataFrame(records)
rep.csv(res, "reg_por_pliegue.csv")
summ = (res.groupby(["objetivo", "experimento", "modelo"])
        .agg(R2=("R2", "mean"), R2_sd=("R2", lambda s: s.std(ddof=1)), RMSE=("RMSE", "mean"), MAE=("MAE", "mean"),
             n_vars=("n_vars", "first")).reset_index())
summ["IC95_bajo"] = summ["R2"] - T975 * summ["R2_sd"] / math.sqrt(K)
summ["IC95_alto"] = summ["R2"] + T975 * summ["R2_sd"] / math.sqrt(K)
summ = summ.round(4)
rep.csv(summ, "reg_resumen.csv")
out("\n" + "=" * 70)
out(f"RESUMEN (media de {K} pliegues; IC 95% con t de Student)")
out(summ.to_string(index=False))

# ------------------------------------------------------------------ D) pareadas
out("\n" + "=" * 70)
out("D) DIFERENCIAS PAREADAS DE R² (B - A) por pliegue [GBT]. IC aproximados (pliegues no independientes).")
COMP = [("E1 audio", "E2 +género", "aporte del género"),
        ("E2 +género", "E3 +metadatos", "aporte de metadatos"),
        ("E3 +metadatos", "E4 +tiempo", "aporte de variables de tiempo"),
        ("E4 +tiempo", "E5 +país", "aporte del país"),
        ("E5 +país", "E6 +followers (fuga?)", "aporte de Artist_followers"),
        ("E5 sin audio", "E5 +país", "aporte del AUDIO (E5 vs E5 sin audio)"),
        ("L0 E5 (subset letras)", "L1 E5 + letras", "aporte de las letras")]
rows = []
for obj, label in OBJ:
    sub = res[(res["objetivo"] == obj) & (res["modelo"] == "GBT")]
    piv = sub.pivot_table(index="pliegue", columns="experimento", values="R2")
    for a, b, lab in COMP:
        if a not in piv or b not in piv:
            continue
        d = (piv[b] - piv[a]).dropna().to_numpy()
        mean, sd = d.mean(), d.std(ddof=1)
        lo, hi = mean - T975 * sd / math.sqrt(len(d)), mean + T975 * sd / math.sqrt(len(d))
        rows.append(dict(objetivo=label, comparacion=lab, delta_R2=round(mean, 4), IC95_bajo=round(lo, 4),
                         IC95_alto=round(hi, 4), significativo="sí" if lo > 0 or hi < 0 else "no"))
dd = pd.DataFrame(rows)
rep.csv(dd, "reg_diferencias_pareadas.csv")
out(dd.to_string(index=False))

# ------------------------------------------------------------------ E) importancia
out("\n" + "=" * 70)
out("E) IMPORTANCIA DE VARIABLES (GBT, E5). Interpretar con cautela: la ablación es más fiable.")
num, cat = spec(FULL)
group_of = {}
for g, (gn, gc) in GROUPS.items():
    group_of.update({f"{c}_imp": g for c in gn})
    group_of.update({c: g for c in gc})
all_im = []
for obj, label in OBJ:
    w = df.withColumn("label", F.col(obj))
    fit = pipeline(num, cat, ALGOS["GBT"]()).fit(w)
    imp = fit.stages[-1].featureImportances.toArray()
    attrs = fit.transform(w.limit(5)).schema["raw"].metadata["ml_attr"]["attrs"]
    names = {a["idx"]: a["name"] for kind in attrs.values() for a in kind}
    for i, v in enumerate(imp):
        nm = names.get(i, f"f{i}")
        g = group_of.get(nm) or next((grp for key, grp in group_of.items() if nm.startswith(key)), "otros")
        all_im.append(dict(objetivo=label, variable=nm, grupo=g, importancia=float(v)))
im = pd.DataFrame(all_im)
rep.csv(im, "reg_importancia.csv")
for obj, label in OBJ:
    s = im[im["objetivo"] == label]
    out(f"\n{label} - por grupo:")
    out(s.groupby("grupo")["importancia"].sum().sort_values(ascending=False).round(4).to_string())
    out("Top 8 variables:")
    out(s.sort_values("importancia", ascending=False).head(8)[["variable", "grupo", "importancia"]].round(4).to_string(index=False))

rep.done()
spark.stop()
