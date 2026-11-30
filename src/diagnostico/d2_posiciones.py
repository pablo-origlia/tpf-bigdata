"""Diagnóstico d2 - Puntaje efectivo por posición (1 a 20)

Para cada posición: pares que pasaron, % de coincidencia exacta con Popularity y modificador implícito.
Resultado: la posición 11 recibe el modificador 1,3 (no 1,0), lo que llevó a la hipótesis de bordes corridos.

Uso:    python src/diagnostico/d2_posiciones.py
Requiere: etapa 03.
Salida: results/diagnostico/d2_posiciones.txt
Informe: Anexo (trazabilidad del hallazgo de la etapa 04).
"""
import sys

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from tpf import config
from tpf.final_db import load_final_clean
from tpf.report import Report
from tpf.spark_session import get_spark

FINAL_CSV = sys.argv[1] if len(sys.argv) > 1 else str(config.FINAL_CSV)
rep = Report("diagnostico", "d2_posiciones.txt")
out = rep.out
show = rep.show


spark = get_spark("tpf-posiciones")
charts = spark.read.parquet(str(config.CHARTS_PQ))
pos = F.col("position")
mod = (F.when(pos == 1, 3.0).when(pos == 2, 2.2).when(pos == 3, 1.7).when(pos <= 10, 1.3)
       .when(pos <= 50, 1.0).when(pos <= 100, 0.85).otherwise(0.8))
bands = [("S_21_30", 21, 30), ("S_31_50", 31, 50), ("S_51_75", 51, 75), ("S_76_100", 76, 100),
         ("S_101_150", 101, 150), ("S_151_200", 151, 200)]
P = 20
aggs = [F.sum((201 - pos) * mod).alias("recalc")]
aggs += [F.sum((pos == p).cast("int")).alias(f"n{p}") for p in range(1, P + 1)]
aggs += [F.sum(F.when(pos.between(lo, hi), 201 - pos).otherwise(0)).alias(n) for n, lo, hi in bands]
pairs = charts.groupBy("country", "uri").agg(*aggs)

final, _ = load_final_clean(spark, FINAL_CSV)
final = final.select(F.col("Country").alias("country"), F.col("Uri").alias("uri"), "Popularity")
j = pairs.join(final, ["country", "uri"]).withColumn("exact", (F.abs(F.col("Popularity") - F.col("recalc")) < 0.01)).cache()
pdf = j.toPandas()
out(f"Pares comparados: {len(pdf):,}   exactos: {pdf['exact'].mean():.1%}")

cols = [f"n{p}" for p in range(1, P + 1)] + [b[0] for b in bands]
X, y = pdf[cols].to_numpy(float), pdf["Popularity"].to_numpy(float)
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
coef = dict(zip(cols, beta))


def exp_mod(p):
    return 3.0 if p == 1 else 2.2 if p == 2 else 1.7 if p == 3 else 1.3 if p <= 10 else 1.0


rows = []
for p in range(1, P + 1):
    sub = pdf[pdf[f"n{p}"] > 0]
    rows.append(dict(posicion=p, pares_que_pasaron=len(sub), pct_exactos=round(100 * sub["exact"].mean(), 1),
                     puntaje_estimado=round(coef[f"n{p}"], 1), puntaje_esperado=round((201 - p) * exp_mod(p), 1),
                     modificador_implicito=round(coef[f"n{p}"] / (201 - p), 3), modificador_publicado=exp_mod(p)))
out("\nPOR POSICIÓN")
out(pd.DataFrame(rows).to_string(index=False))

never = pdf[(pdf[["n9", "n10", "n11", "n12"]].sum(axis=1) == 0)]
out(f"\nPares que NUNCA estuvieron en posiciones 9-12: {len(never):,}  -> % exactos: {100 * never['exact'].mean():.1f}%")
for p in (9, 10, 11, 12):
    only = pdf[(pdf[[f"n{q}" for q in (9, 10, 11, 12) if q != p]].sum(axis=1) == 0) & (pdf[f"n{p}"] > 0)]
    out(f"  Pares cuya única visita 9-12 fue la posición {p}: {len(only):,} -> % exactos: {100 * only['exact'].mean():.1f}%")
rep.done()
spark.stop()
