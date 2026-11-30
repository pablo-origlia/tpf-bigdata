"""Etapa 02 - Limpieza y análisis exploratorio de la "Final database"

Lee con el parser correcto, valida rangos (informa filas descartadas por regla) y describe:
unicidad, variable objetivo (Top50_dummy) por país, cobertura de letras, audio Top50 vs resto y géneros.

Uso:    python src/pipeline/02_eda_final_database.py [ruta_final_database.csv]
Salida: results/02_eda_final_database/reporte.txt
        data/processed/final_clean.parquet   (insumo de las etapas 05 y 06)
Informe: Metodología (limpieza) y Desarrollo (calidad y descripción de los datos).
"""
import sys
import time

from pyspark.sql import functions as F

from tpf import config
from tpf.final_db import AUDIO, load_final_clean
from tpf.report import Report
from tpf.spark_session import get_spark

PATH = sys.argv[1] if len(sys.argv) > 1 else str(config.FINAL_CSV)
rep = Report("02_eda_final_database", "reporte.txt")
out = rep.out
show = rep.show


spark = get_spark("tpf-final-db")

# ------------------------------------------------------------------ 0. Limpieza
out("=" * 70)
out(f"Archivo: {PATH}")
out("0) LIMPIEZA Y VALIDACIÓN")
t0 = time.time()
df, report = load_final_clean(spark, PATH)
for name, v in report:
    out(f"  {name:<55} {v:>10,}")
df = df.cache()
n = df.count()
out(f"  (limpieza: {time.time() - t0:.1f} s)")
df.write.mode("overwrite").parquet(str(config.FINAL_CLEAN_PQ))
out("  Guardado:", config.FINAL_CLEAN_PQ)

# ---------------------------------------------------------------- 1. Unicidad
out("\n" + "=" * 70)
out("1) UNICIDAD")
out(f"Filas: {n:,}")
out(f"Canciones únicas (Uri):        {df.select('Uri').distinct().count():,}")
out(f"Pares (Uri, País) únicos:      {df.select('Uri', 'Country').distinct().count():,}")
out(f"Artistas únicos:               {df.select('Artist').distinct().count():,}")
out(f"Países (valores de Country):   {df.select('Country').distinct().count()}")
out(f"Filas duplicadas (Uri, País):  {n - df.dropDuplicates(['Uri', 'Country']).count():,}")

# ---------------------------------------------------------------- 2. Objetivo
out("\n" + "=" * 70)
out("2) VARIABLE OBJETIVO (Top50_dummy)")
show(df.groupBy("Top50_dummy").count().orderBy("Top50_dummy").toPandas())
out("\nPor país:")
show(
    df.groupBy("Country")
    .agg(F.count("*").alias("filas"), F.sum("Top50_dummy").cast("int").alias("top50"),
         F.round(F.avg("Top50_dummy"), 3).alias("tasa_top50"),
         F.round(100 * F.avg(F.col("syuzhet_norm").isNotNull().cast("int")), 1).alias("%con_letra"))
    .orderBy(F.desc("filas"))
    .toPandas()
)
out("\nPopularity - estadísticos:")
show(df.select("Popularity").describe().toPandas())

# ---------------------------------------------------------------- 3. Letras
out("\n" + "=" * 70)
lyr = df.filter(F.col("syuzhet_norm").isNotNull())
n_l = lyr.count()
out("3) SUBCONJUNTO CON LETRAS")
out(f"Filas con letra: {n_l:,} ({100 * n_l / n:.1f}%)   Canciones: {lyr.select('Uri').distinct().count():,}")
show(lyr.groupBy("Top50_dummy").count().orderBy("Top50_dummy").toPandas())
out("\nTópicos LDA:")
show(lyr.groupBy("LDA_Topic").agg(F.count("*").alias("filas"), F.round(F.avg("Top50_dummy"), 3).alias("tasa_top50"))
     .orderBy(F.desc("filas")).toPandas())

# ----------------------------------------------------------- 4. Audio y género
out("\n" + "=" * 70)
out("4) AUDIO PROMEDIO: Top50 (1) vs resto (0)")
show(df.groupBy("Top50_dummy").agg(*[F.round(F.avg(c), 3).alias(c) for c in AUDIO]).orderBy("Top50_dummy").toPandas().T.reset_index(),
     header=False)
out("\nGéneros (Genre_new):")
show(df.groupBy("Genre_new").agg(F.count("*").alias("filas"), F.round(F.avg("Top50_dummy"), 3).alias("tasa_top50"))
     .orderBy(F.desc("filas")).toPandas())

rep.done()
spark.stop()
