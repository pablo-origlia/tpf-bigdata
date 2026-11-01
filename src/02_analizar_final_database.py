"""
Script 2 (v2) - Calidad y viabilidad de la "Final database" + baselines de ML

Uso (dentro del contenedor):
    python src/02_analizar_final_database.py "/data/raw/Final database.csv"

Genera:
    outputs/resultados_02_final_db.txt   (reporte para pegar en el chat)
    outputs/resultados_modelos.csv       (tabla de modelos)
    data/processed/final_clean.parquet   (dataset limpio para las próximas fases)

Experimentos (split por canción/URI, no por fila):
    A1  audio                                   (todas las filas)
    A2  audio + metadatos + género              (todas las filas)
    A3  A2 + Artist_followers (posible fuga)    (todas las filas)
    A2* A2 sobre el subconjunto con letras
    B   A2 + variables de letra                 (subconjunto con letras)
"""
import sys
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from common.final_db import AUDIO, LYRIC_NUM, METADATA_NUM, load_final_clean
from common.spark_session import get_spark

PATH = sys.argv[1] if len(sys.argv) > 1 else "/data/raw/Final database.csv"
REPORT = "/app/outputs/resultados_02_final_db.txt"
_f = open(REPORT, "w", encoding="utf-8")


def out(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    _f.write(s + "\n")
    _f.flush()


def show(pdf, **kw):
    out(pdf.to_string(index=False, **kw))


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
df.write.mode("overwrite").parquet("/data/processed/final_clean.parquet")
out("  Guardado: /data/processed/final_clean.parquet")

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

# ----------------------------------------------------------- 5. Modelos
out("\n" + "=" * 70)
out("5) EXPERIMENTOS DE ML (split por canción: 80% / 20%)")

bucket = F.abs(F.hash(F.col("Uri"))) % 10
auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
aupr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
CAT = ["Genre_new"]


def pipeline(num_cols, cat_cols, algo):
    stages = [Imputer(inputCols=num_cols, outputCols=[f"{c}_imp" for c in num_cols], strategy="median")]
    inputs = [f"{c}_imp" for c in num_cols]
    for c in cat_cols:
        stages += [
            StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep"),
            OneHotEncoder(inputCols=[f"{c}_idx"], outputCols=[f"{c}_oh"], handleInvalid="keep"),
        ]
        inputs.append(f"{c}_oh")
    stages += [
        VectorAssembler(inputCols=inputs, outputCol="raw", handleInvalid="keep"),
        StandardScaler(inputCol="raw", outputCol="features", withMean=False, withStd=True),
        algo,
    ]
    return Pipeline(stages=stages)


def algos():
    return {
        "LogReg": LogisticRegression(featuresCol="features", labelCol="label", weightCol="w", maxIter=50),
        "RandomForest": RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="w",
                                               numTrees=50, maxDepth=8, seed=42),
        "GBT": GBTClassifier(featuresCol="features", labelCol="label", weightCol="w", maxIter=30, maxDepth=5, seed=42),
    }


experiments = [
    ("A1 audio", df, AUDIO, []),
    ("A2 audio+metadatos+género", df, AUDIO + METADATA_NUM, CAT),
    ("A3 A2+Artist_followers (¡fuga?)", df, AUDIO + METADATA_NUM + ["Artist_followers"], CAT),
    ("A2* (subset con letras)", lyr, AUDIO + METADATA_NUM, CAT),
    ("B  A2+letras (subset con letras)", lyr, AUDIO + METADATA_NUM + LYRIC_NUM, CAT),
]

rows = []
for exp_name, data, num, cat in experiments:
    data = data.withColumn("label", F.col("Top50_dummy"))
    train = data.filter(bucket < 8)
    test = data.filter(bucket >= 8).withColumn("w", F.lit(1.0))
    pos = train.filter("label = 1").count()
    neg = train.filter("label = 0").count()
    ratio = neg / max(pos, 1)
    train = train.withColumn("w", F.when(F.col("label") == 1, F.lit(ratio)).otherwise(F.lit(1.0)))
    n_tr, n_te = pos + neg, test.count()
    out(f"\n--- {exp_name} | train={n_tr:,} test={n_te:,} | pos(train)={pos / n_tr:.1%} | variables={len(num) + len(cat)}")
    for mname, algo in algos().items():
        t0 = time.time()
        pred = pipeline(num, cat, algo).fit(train).transform(test)
        r = dict(experimento=exp_name, modelo=mname, AUC=round(auc.evaluate(pred), 4),
                 AUC_PR=round(aupr.evaluate(pred), 4), F1=round(f1.evaluate(pred), 4),
                 segundos=round(time.time() - t0, 1))
        rows.append(r)
        out(f"   {mname:<13} AUC={r['AUC']:.3f}  AUC-PR={r['AUC_PR']:.3f}  F1={r['F1']:.3f}  ({r['segundos']} s)")

res = pd.DataFrame(rows)
res.to_csv("/app/outputs/resultados_modelos.csv", index=False)
out("\n" + "=" * 70)
out("RESUMEN (AUC)")
out(res.pivot(index="experimento", columns="modelo", values="AUC").to_string())
out("\nReferencia: AUC 0.5 = azar.")
out("Listo. Reporte guardado en:", REPORT)
spark.stop()
