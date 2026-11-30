"""Etapa 01 - Exploración general de los archivos CSV (PySpark)

Para cada CSV: tamaño, primeras líneas crudas, filas, esquema, nulos, valores distintos y rango de fechas.

Uso:    python src/pipeline/01_exploracion.py [carpeta_con_csv]
Salida: results/01_exploracion/reporte.txt
Informe: Metodología (fuentes de datos) y Desarrollo (descripción del dataset).
"""
import glob
import os
import sys
import time

from pyspark.sql import functions as F

from tpf import config
from tpf.report import Report
from tpf.spark_session import get_spark

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else str(config.DATA_RAW)
rep = Report("01_exploracion", "reporte.txt")
out = rep.out
show = rep.show


spark = get_spark("tpf-explorar")

out("=" * 70)
out("ENTORNO")
out("Spark version:", spark.version)
out("Master:", spark.sparkContext.master)
out("Paralelismo por defecto:", spark.sparkContext.defaultParallelism)
out("Carpeta de datos:", os.path.abspath(DATA_DIR))

files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True))
out("Archivos CSV encontrados:", len(files))
if not files:
    out("No se encontraron CSV. Revisá la ruta.")
    sys.exit(1)

for path in files:
    out("\n" + "=" * 70)
    out("ARCHIVO:", path)
    out("Tamaño (MB):", round(os.path.getsize(path) / 1024 / 1024, 2))

    # Primeras líneas crudas (para detectar separador / encoding)
    out("--- Primeras 3 líneas crudas ---")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for _ in range(3):
            out(fh.readline().rstrip()[:300])

    t0 = time.time()
    df = spark.read.csv(path, header=True, inferSchema=True)
    n_rows = df.count()
    t_read = time.time() - t0
    out(f"\nFilas: {n_rows:,}   |   Columnas: {len(df.columns)}")
    out(f"Tiempo de lectura + conteo: {t_read:.1f} s")

    out("\n--- Esquema ---")
    for name, dtype in df.dtypes:
        out(f"  {name:<28} {dtype}")

    out("\n--- Muestra (5 filas) ---")
    sample = df.limit(5).toPandas()
    out(sample.to_string(max_colwidth=25))

    # Nulos y cardinalidad aproximada en una sola pasada
    t0 = time.time()
    aggs = []
    for c in df.columns:
        aggs.append(F.sum(F.col(f"`{c}`").isNull().cast("int")).alias(f"{c}__nulls"))
        aggs.append(F.approx_count_distinct(F.col(f"`{c}`")).alias(f"{c}__distinct"))
    row = df.agg(*aggs).collect()[0].asDict()
    out(f"\n--- Nulos y valores distintos (aprox.)  [{time.time() - t0:.1f} s] ---")
    out(f"  {'columna':<28} {'nulos':>12} {'% nulos':>9} {'distintos':>12}")
    for c in df.columns:
        nulls = row[f"{c}__nulls"] or 0
        out(f"  {c:<28} {nulls:>12,} {100 * nulls / n_rows:>8.1f}% {row[f'{c}__distinct']:>12,}")

    # Rango de fechas si hay una columna que parezca fecha
    for c in df.columns:
        if "date" in c.lower():
            r = df.agg(F.min(F.col(f"`{c}`")).alias("min"), F.max(F.col(f"`{c}`")).alias("max")).collect()[0]
            out(f"\nRango de '{c}': {r['min']}  ->  {r['max']}")

rep.done()
spark.stop()
