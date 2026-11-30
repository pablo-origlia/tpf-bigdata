"""Etapa 03 - Registros diarios (~9,8 millones de filas): lectura, validación y Parquet

- Valida país, fecha (dd/MM/yyyy), posición (1-200) y URI; informa filas descartadas por regla.
- Verifica calendario (días y países), registros por país-día y duplicados.
- Guarda data/processed/charts.parquet.
- Compara una misma agregación sobre CSV y sobre Parquet (benchmark de formato).

Uso:    python src/pipeline/03_registros_diarios.py [ruta_registros_diarios.csv]
Salida: results/03_registros_diarios/reporte.txt
        data/processed/charts.parquet        (insumo de las etapas 04 y diagnostico)
Informe: Metodología (infraestructura) y Desarrollo (procesamiento de datos masivos).
"""
import sys
import time

from pyspark.sql import functions as F

from tpf import config
from tpf.report import Report
from tpf.spark_session import get_spark

CHARTS_CSV = sys.argv[1] if len(sys.argv) > 1 else str(config.CHARTS_CSV)
CHARTS_PQ = str(config.CHARTS_PQ)
rep = Report("03_registros_diarios", "reporte.txt")
out = rep.out
show = rep.show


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

rep.done()
spark.stop()
