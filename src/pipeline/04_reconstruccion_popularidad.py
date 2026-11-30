"""Etapa 04 - Reconstrucción del puntaje de popularidad y validación de los bordes de los tramos

Fórmula de los autores: puntaje diario = (201 - posición) * modificador, sumado por (país, canción).
Se prueban las 8 combinaciones de bordes (fin del tramo 1.3 en {10, 11}, del 1.0 en {50, 51}, del 0.85 en {100, 101})
y se compara cada una con la columna Popularity de la Final database.

Hallazgo: la variante (11, 51, 101) reproduce Popularity en el 100 % de los pares; la descripción
pública del dataset (10, 50, 100) está corrida una posición en cada borde.

Uso:    python src/pipeline/04_reconstruccion_popularidad.py [ruta_final_database.csv]
Requiere: etapa 03.
Salida: results/04_reconstruccion_popularidad/reporte.txt
        data/processed/popularity_recalc.parquet  (puntaje, días en ranking y mejor posición de 183.894 pares)
Informe: Desarrollo (reconstrucción del puntaje) y Discusión (discrepancia con la descripción del dataset).
"""
import itertools
import sys

import pandas as pd
from pyspark.sql import functions as F

from tpf import config
from tpf.final_db import load_final_clean
from tpf.report import Report
from tpf.spark_session import get_spark

FINAL_CSV = sys.argv[1] if len(sys.argv) > 1 else str(config.FINAL_CSV)
rep = Report("04_reconstruccion_popularidad", "reporte.txt")
out = rep.out
show = rep.show


spark = get_spark("tpf-bordes")
charts = spark.read.parquet(str(config.CHARTS_PQ))
pos = F.col("position")


def score(b1, b2, b3):
    mod = (F.when(pos == 1, 3.0).when(pos == 2, 2.2).when(pos == 3, 1.7).when(pos <= b1, 1.3)
           .when(pos <= b2, 1.0).when(pos <= b3, 0.85).otherwise(0.8))
    return (201 - pos) * mod


variants = list(itertools.product((10, 11), (50, 51), (100, 101)))
names = {v: f"v_{v[0]}_{v[1]}_{v[2]}" for v in variants}

pairs = charts.groupBy("country", "uri").agg(
    *[F.sum(score(*v)).alias(names[v]) for v in variants],
    F.count("*").alias("dias_en_chart"), F.min("position").alias("mejor_posicion"),
)

final, _ = load_final_clean(spark, FINAL_CSV)
final = final.select(F.col("Country").alias("country"), F.col("Uri").alias("uri"), "Popularity")
j = pairs.join(final, ["country", "uri"]).cache()
n = j.count()
out(f"Pares comparados: {n:,}")

rows = []
for v in variants:
    d = F.abs(F.col("Popularity") - F.col(names[v]))
    r = j.agg(
        F.round(100 * F.avg((d < 0.01).cast("int")), 2).alias("pct_exactos"),
        F.round(100 * F.avg((d < 1).cast("int")), 2).alias("pct_dif_menor_1"),
        F.round(F.avg(d), 4).alias("error_abs_medio"),
        F.round(F.max(d), 2).alias("error_abs_max"),
    ).collect()[0].asDict()
    rows.append({"b1(1.3 hasta)": v[0], "b2(1.0 hasta)": v[1], "b3(0.85 hasta)": v[2], **r})
res = pd.DataFrame(rows).sort_values("pct_exactos", ascending=False)
out("\nCOMPARACIÓN DE VARIANTES (ordenadas por % exactos)")
out(res.to_string(index=False))

best = res.iloc[0]
bv = (int(best["b1(1.3 hasta)"]), int(best["b2(1.0 hasta)"]), int(best["b3(0.85 hasta)"]))
bcol = names[bv]
out(f"\nGanadora: bordes {bv}  ->  {best['pct_exactos']}% exactos")

d = j.withColumn("diff", F.col("Popularity") - F.col(bcol))
mism = d.filter(F.abs("diff") >= 0.01)
n_m = mism.count()
out(f"Pares que aún no coinciden: {n_m:,} ({100 * n_m / n:.2f}%)")
if n_m:
    sg = mism.agg(F.sum((F.col("diff") > 0).cast("int")).alias("Popularity>recalc"),
                  F.sum((F.col("diff") < 0).cast("int")).alias("Popularity<recalc"),
                  F.round(F.avg(F.abs("diff")), 3).alias("error_medio")).toPandas()
    out("\nSigno y magnitud de las discrepancias restantes:")
    out(sg.to_string(index=False))
    out("\nPor país (top 8 por cantidad):")
    out(mism.groupBy("country").count().orderBy(F.desc("count")).limit(8).toPandas().to_string(index=False))
    out("\nMuestra de discrepancias restantes:")
    out(mism.select("country", "uri", "Popularity", F.round(bcol, 2).alias("recalc"), F.round("diff", 2).alias("diff"),
                    "dias_en_chart", "mejor_posicion").orderBy(F.desc(F.abs("diff"))).limit(8).toPandas().to_string(index=False))

# Guardar el puntaje recalculado con los bordes ganadores para TODOS los pares
final_pairs = pairs.select("country", "uri", F.col(bcol).alias("popularity_recalc"), "dias_en_chart", "mejor_posicion")
final_pairs.write.mode("overwrite").parquet(str(config.POPULARITY_PQ))
tot = spark.read.parquet(str(config.POPULARITY_PQ)).count()
out(f"\nGuardado: {config.POPULARITY_PQ} ({tot:,} pares)")
rep.done()
spark.stop()
