"""
Script 3 - Procesamiento de los ~9.8M de registros diarios y reconstrucción
del puntaje de popularidad (validación contra la columna Popularity).

Uso:
    python src/03_reconstruir_popularidad.py \
        "/data/raw/Database to calculate popularity.csv" "/data/raw/Final database.csv"

Genera:
    outputs/resultados_03_popularidad.txt
    data/processed/charts.parquet               (registros diarios tipados)
    data/processed/popularity_recalc.parquet    (puntaje recalculado por país y canción)

Fórmula de los autores: puntaje diario = (201 - posición) * modificador, donde
  #1 -> 3 | #2 -> 2.2 | #3 -> 1.7 | #4-10 -> 1.3 | #11-50 -> 1 | #51-100 -> 0.85 | #101-200 -> 0.8
y se suma por (país, canción) durante todo el período.
"""
import sys
import time

from pyspark.sql import functions as F

from common.final_db import load_final_clean
from common.spark_session import get_spark

CHARTS_CSV = sys.argv[1] if len(sys.argv) > 1 else "/data/raw/Database to calculate popularity.csv"
FINAL_CSV = sys.argv[2] if len(sys.argv) > 2 else "/data/raw/Final database.csv"
CHARTS_PQ = "/data/processed/charts.parquet"
RECALC_PQ = "/data/processed/popularity_recalc.parquet"
REPORT = "/app/outputs/resultados_03_popularidad.txt"
_f = open(REPORT, "w", encoding="utf-8")


def out(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    _f.write(s + "\n")
    _f.flush()


def show(pdf):
    out(pdf.to_string(index=False))


def timed(label, fn):
    t0 = time.time()
    r = fn()
    out(f"   {label:<45} {time.time() - t0:7.1f} s")
    return r


spark = get_spark("tpf-popularidad")

# ------------------------------------------------------------ 1. Lectura y limpieza
out("=" * 70)
out("1) LECTURA Y VALIDACIÓN DE LOS REGISTROS DIARIOS")
raw = (
    spark.read.option("header", True).option("quote", '"').option("escape", '"')
    .csv(CHARTS_CSV)
    .select(
        F.col("country").alias("country_raw"),
        F.to_date("date", "dd/MM/yyyy").alias("date"),
        F.col("position").cast("double").cast("int").alias("position"),
        F.col("uri"), F.trim(F.col("title")).alias("title"), F.trim(F.col("artist")).alias("artist"),
    )
)
n_raw = raw.count()
bad = {
    "country nulo": F.col("country_raw").isNull(),
    "fecha inválida": F.col("date").isNull(),
    "posición fuera de 1-200": ~F.coalesce(F.col("position").between(1, 200), F.lit(False)),
    "uri inválida": ~F.coalesce(F.col("uri").startswith("https://open.spotify.com/track/"), F.lit(False)),
}
flags = raw.agg(*[F.sum(c.cast("int")).alias(k) for k, c in bad.items()]).collect()[0].asDict()
out(f"Filas leídas: {n_raw:,}")
for k, v in flags.items():
    out(f"  {k:<30} {int(v or 0):>10,}")
ok = F.lit(True)
for c in bad.values():
    ok = ok & ~c
charts = raw.filter(ok).withColumn("country", F.trim("country_raw")).drop("country_raw")
n_ok = charts.count()
out(f"Filas válidas: {n_ok:,}  (descartadas: {n_raw - n_ok:,})")

dates = charts.agg(F.min("date").alias("min"), F.max("date").alias("max"),
                   F.countDistinct("date").alias("dias")).collect()[0]
out(f"Rango de fechas real: {dates['min']} -> {dates['max']}  |  días distintos: {dates['dias']}")
out(f"Países en registros diarios: {charts.select('country').distinct().count()}")
show(charts.groupBy("country").agg(F.count("*").alias("filas"), F.countDistinct("date").alias("dias"),
                                   F.countDistinct("uri").alias("canciones"))
     .orderBy(F.desc("filas")).toPandas())

per_day = charts.groupBy("country", "date").count()
out("\nRegistros por (país, día) - debería ser <= 200:")
show(per_day.select(F.min("count").alias("min"), F.expr("percentile_approx(count, 0.5)").alias("mediana"),
                    F.max("count").alias("max")).toPandas())
dups = charts.groupBy("country", "date", "uri").count().filter("count > 1").count()
out(f"Duplicados (país, día, uri): {dups:,}")

# ------------------------------------------------------------ 2. CSV vs Parquet
out("\n" + "=" * 70)
out("2) FORMATO: CSV vs PARQUET (misma agregación: filas por país)")
timed("Escribir Parquet (9.8M filas)", lambda: charts.write.mode("overwrite").parquet(CHARTS_PQ))
csv_time_df = lambda: (spark.read.option("header", True).option("quote", '"').option("escape", '"')
                       .csv(CHARTS_CSV).groupBy("country").count().collect())
pq_time_df = lambda: spark.read.parquet(CHARTS_PQ).groupBy("country").count().collect()
timed("Agregación leyendo CSV", csv_time_df)
timed("Agregación leyendo Parquet", pq_time_df)

# ------------------------------------------------------------ 3. Reconstrucción
out("\n" + "=" * 70)
out("3) RECONSTRUCCIÓN DEL PUNTAJE DE POPULARIDAD")
charts = spark.read.parquet(CHARTS_PQ)
modifier = (
    F.when(F.col("position") == 1, 3.0)
    .when(F.col("position") == 2, 2.2)
    .when(F.col("position") == 3, 1.7)
    .when(F.col("position") <= 10, 1.3)
    .when(F.col("position") <= 50, 1.0)
    .when(F.col("position") <= 100, 0.85)
    .otherwise(0.8)
)
recalc = (
    charts.withColumn("daily_score", (201 - F.col("position")) * modifier)
    .groupBy("country", "uri")
    .agg(F.sum("daily_score").alias("popularity_recalc"),
         F.count("*").alias("dias_en_chart"),
         F.min("position").alias("mejor_posicion"))
)
n_recalc = timed("Cálculo y escritura de popularity_recalc",
                 lambda: (recalc.write.mode("overwrite").parquet(RECALC_PQ), spark.read.parquet(RECALC_PQ).count())[1])
out(f"Pares (país, canción) recalculados: {n_recalc:,}")
recalc = spark.read.parquet(RECALC_PQ)

# ------------------------------------------------------------ 4. Validación
out("\n" + "=" * 70)
out("4) VALIDACIÓN CONTRA 'Final database' (columna Popularity)")
final, _ = load_final_clean(spark, FINAL_CSV)
final = final.select(F.col("Country").alias("country_final"), F.col("Uri").alias("uri"),
                     "Popularity", "Popu_max", "Top50_dummy")

c_charts = {r[0] for r in recalc.select("country").distinct().collect()}
c_final = {r[0] for r in final.select("country_final").distinct().collect()}
out("Países solo en registros diarios:", sorted(c_charts - c_final))
out("Países solo en Final database:   ", sorted(c_final - c_charts))

ALIASES = {"Great Britain": "UK", "United Kingdom": "UK", "United States": "USA", "United States of America": "USA"}
alias_map = F.create_map(*[x for kv in ALIASES.items() for x in (F.lit(kv[0]), F.lit(kv[1]))])
recalc = recalc.withColumn("country", F.coalesce(alias_map[F.col("country")], F.col("country")))

joined = recalc.join(final, (recalc.uri == final.uri) & (recalc.country == final.country_final), "full_outer") \
    .select(F.coalesce(recalc.country, final.country_final).alias("country"),
            F.coalesce(recalc.uri, final.uri).alias("uri"),
            "popularity_recalc", "Popularity", "mejor_posicion", "Popu_max", "Top50_dummy").cache()
both = joined.filter("popularity_recalc IS NOT NULL AND Popularity IS NOT NULL")
only_recalc = joined.filter("Popularity IS NULL").count()
only_final = joined.filter("popularity_recalc IS NULL").count()
n_both = both.count()
out(f"Coinciden (país, canción):       {n_both:,}")
out(f"Solo en recalculado:             {only_recalc:,}")
out(f"Solo en Final database:          {only_final:,}")

d = both.withColumn("diff", F.abs(F.col("popularity_recalc") - F.col("Popularity")))
stats = d.agg(
    F.round(F.corr("popularity_recalc", "Popularity"), 6).alias("correlacion"),
    F.round(F.avg("diff"), 4).alias("error_abs_medio"),
    F.round(F.max("diff"), 2).alias("error_abs_max"),
    F.round(100 * F.avg((F.col("diff") < 0.01).cast("int")), 2).alias("%_exactos(<0.01)"),
    F.round(100 * F.avg((F.col("diff") < 1).cast("int")), 2).alias("%_dif<1"),
    F.round(100 * F.avg((F.col("diff") / F.col("Popularity") < 0.01).cast("int")), 2).alias("%_error_rel<1%"),
).toPandas()
out("\nResumen de la comparación:")
show(stats)
out("\nMayores discrepancias:")
show(d.orderBy(F.desc("diff")).select("country", "uri", "Popularity", "popularity_recalc", "diff").limit(8).toPandas())
out("\nConsistencia de Popu_max con la mejor posición recalculada:")
show(both.agg(F.round(100 * F.avg((F.col("Popu_max") == F.col("mejor_posicion")).cast("int")), 2).alias("%_coincide")).toPandas())

out("\nListo. Reporte guardado en:", REPORT)
spark.stop()
