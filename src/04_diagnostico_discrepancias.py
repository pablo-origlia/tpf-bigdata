"""
Script 4 - Diagnóstico de las discrepancias entre el puntaje recalculado y 'Popularity'

Hipótesis a contrastar:
  H1. Faltan días en el archivo publicado para varios países (no todos tienen 1401 días),
      mientras que los autores calcularon sobre el calendario completo.
  H2. Las 13.611 filas con 'uri inválida' que descartamos eran registros reales.
  H3. Los modificadores usados por los autores difieren de los publicados
      (se estima por mínimos cuadrados el puntaje efectivo por posición/tramo).

Requiere haber ejecutado antes el script 03 (usa data/processed/charts.parquet).

Uso:
    python src/04_diagnostico_discrepancias.py

Genera: outputs/resultados_04_diagnostico.txt
"""
import sys

import numpy as np
from pyspark.sql import functions as F

from common.final_db import load_final_clean
from common.spark_session import get_spark

CHARTS_CSV = sys.argv[1] if len(sys.argv) > 1 else "/data/raw/Database to calculate popularity.csv"
FINAL_CSV = sys.argv[2] if len(sys.argv) > 2 else "/data/raw/Final database.csv"
CHARTS_PQ = "/data/processed/charts.parquet"
REPORT = "/app/outputs/resultados_04_diagnostico.txt"
_f = open(REPORT, "w", encoding="utf-8")


def out(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    _f.write(s + "\n")
    _f.flush()


def show(pdf):
    out(pdf.to_string(index=False))


spark = get_spark("tpf-diagnostico")
charts = spark.read.parquet(CHARTS_PQ)

# ------------------------------------------------------------------ H2: URIs descartadas
out("=" * 70)
out("H2) FILAS CON 'URI INVÁLIDA' DESCARTADAS EN EL SCRIPT 03")
raw = (
    spark.read.option("header", True).option("quote", '"').option("escape", '"').csv(CHARTS_CSV)
    .select("country", F.to_date("date", "dd/MM/yyyy").alias("date"),
            F.col("position").cast("double").cast("int").alias("position"), "uri", "title", "artist")
)
bad = raw.filter(F.col("uri").isNotNull() & ~F.col("uri").startswith("https://open.spotify.com/track/"))
out(f"Filas con uri no estándar: {bad.count():,}")
out("\nPatrones (primeros 28 caracteres de la uri):")
show(bad.groupBy(F.regexp_extract("uri", r"^(.{0,28})", 1).alias("patron")).count().orderBy(F.desc("count")).limit(8).toPandas())
out("\nMuestra:")
show(bad.select("country", "date", "position", F.substring("uri", 1, 45).alias("uri"), "title").limit(10).toPandas())
out("\nPor país (top 8) y posición promedio:")
show(bad.groupBy("country").agg(F.count("*").alias("filas"), F.round(F.avg("position"), 1).alias("pos_media"))
     .orderBy(F.desc("filas")).limit(8).toPandas())

# ------------------------------------------------------------------ H1: calendario
out("\n" + "=" * 70)
out("H1) DÍAS FALTANTES POR PAÍS (calendario completo = días distintos del archivo)")
dates = charts.select("date").distinct()
countries = charts.select("country").distinct()
present = charts.select("country", "date").distinct()
missing = countries.crossJoin(dates).join(present, ["country", "date"], "left_anti").cache()
n_dates = dates.count()
out(f"Días en el calendario: {n_dates}")
show(missing.groupBy("country").agg(
    F.count("*").alias("dias_faltantes"),
    F.concat_ws(", ", F.slice(F.sort_array(F.collect_list(F.date_format("date", "yyyy-MM-dd"))), 1, 5)).alias("primeras_faltantes"),
).orderBy(F.desc("dias_faltantes")).toPandas())
out("\nFechas que faltan en más países:")
show(missing.groupBy(F.date_format("date", "yyyy-MM-dd").alias("fecha")).count().orderBy(F.desc("count")).limit(8).toPandas())

# ------------------------------------------------------------------ Exactitud por país
out("\n" + "=" * 70)
out("EXACTITUD DEL PUNTAJE RECALCULADO POR PAÍS")
mod = (F.when(F.col("position") == 1, 3.0).when(F.col("position") == 2, 2.2).when(F.col("position") == 3, 1.7)
       .when(F.col("position") <= 10, 1.3).when(F.col("position") <= 50, 1.0)
       .when(F.col("position") <= 100, 0.85).otherwise(0.8))
pos = F.col("position")
bands = [("S_11_20", 11, 20), ("S_21_30", 21, 30), ("S_31_50", 31, 50), ("S_51_75", 51, 75),
         ("S_76_100", 76, 100), ("S_101_150", 101, 150), ("S_151_200", 151, 200)]
aggs = [F.sum((201 - pos) * mod).alias("recalc"), F.count("*").alias("dias_en_chart")]
aggs += [F.sum((pos == p).cast("int")).alias(f"n{p}") for p in range(1, 11)]
aggs += [F.sum(F.when(pos.between(lo, hi), 201 - pos).otherwise(0)).alias(name) for name, lo, hi in bands]
pairs = charts.groupBy("country", "uri").agg(*aggs)

final, _ = load_final_clean(spark, FINAL_CSV)
final = final.select(F.col("Country").alias("country"), F.col("Uri").alias("uri"), "Popularity")
j = pairs.join(final, ["country", "uri"], "inner").withColumn("diff", F.col("Popularity") - F.col("recalc")).cache()
days_pc = charts.groupBy("country").agg(F.countDistinct("date").alias("dias_en_archivo"))
by_c = (j.groupBy("country").agg(F.count("*").alias("pares"),
                                 F.round(100 * F.avg((F.abs("diff") < 0.01).cast("int")), 1).alias("%_exactos"),
                                 F.round(F.avg(F.abs("diff")), 1).alias("error_medio"))
        .join(days_pc, "country").orderBy("dias_en_archivo", "%_exactos"))
show(by_c.toPandas())
sg = j.filter(F.abs("diff") >= 0.01).agg(F.sum((F.col("diff") > 0).cast("int")).alias("Popularity>recalc"),
                                          F.sum((F.col("diff") < 0).cast("int")).alias("Popularity<recalc")).toPandas()
out("\nSigno de las discrepancias:")
show(sg)
pdf_c = by_c.toPandas()
out(f"\nCorrelación (días en archivo vs % exactos): {np.corrcoef(pdf_c['dias_en_archivo'], pdf_c['%_exactos'])[0, 1]:.3f}")

# ------------------------------------------------------------------ H3: regresión
out("\n" + "=" * 70)
out("H3) PUNTAJE EFECTIVO ESTIMADO (mínimos cuadrados: Popularity ~ conteos por posición / tramo)")
max_days = int(pdf_c["dias_en_archivo"].max())
complete = [c for c in pdf_c.loc[pdf_c["dias_en_archivo"] == max_days, "country"]]
cols = [f"n{p}" for p in range(1, 11)] + [b[0] for b in bands]
expected = {f"n{p}": (201 - p) * (3.0 if p == 1 else 2.2 if p == 2 else 1.7 if p == 3 else 1.3) for p in range(1, 11)}
expected.update({"S_11_20": 1.0, "S_21_30": 1.0, "S_31_50": 1.0, "S_51_75": 0.85, "S_76_100": 0.85,
                 "S_101_150": 0.8, "S_151_200": 0.8})


def fit(df, label):
    pdf = df.select(*cols, "Popularity").toPandas()
    X, y = pdf[cols].to_numpy(dtype=float), pdf["Popularity"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    out(f"\n{label}: {len(pdf):,} pares | R² = {1 - resid.var() / y.var():.6f}")
    out(f"  {'variable':<10} {'estimado':>10} {'esperado':>10}")
    for c, b in zip(cols, beta):
        out(f"  {c:<10} {b:>10.3f} {expected[c]:>10.3f}")


fit(j, "Todos los países")
fit(j.filter(F.col("country").isin(complete)), f"Solo países con calendario completo ({max_days} días; n={len(complete)})")
out("\nListo. Reporte guardado en:", REPORT)
spark.stop()
