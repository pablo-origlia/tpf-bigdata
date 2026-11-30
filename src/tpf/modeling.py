"""Lógica de modelado compartida por las etapas 05, 06 y 07.

- Grupos de variables (audio, género, metadatos, tiempo, país, followers, letras).
- Armado del pipeline de MLlib (imputación, one-hot, estandarización, algoritmo).
- Pesos de clase y clasificador GBT de referencia.
"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from tpf.final_db import AUDIO, LYRIC_NUM

META = ["Explicit_true", "is_album", "compilation", "single", "Track_number", "Tracks_in_album"]
TIME = ["Released_after_2017", "Days_since_release"]

# grupo -> (variables numéricas, variables categóricas)
GROUPS = {
    "audio": (AUDIO, []),
    "genero": ([], ["Genre_new"]),
    "meta": (META, []),
    "tiempo": (TIME, []),
    "pais": ([], ["Country"]),
    "followers": (["Artist_followers"], []),   # posible fuga: medido el 5/11/2020
    "letras": (LYRIC_NUM, []),
}

# Modelo de referencia sin variables sospechosas de fuga (E5 en las etapas 05 y 06)
FULL_GROUPS = ["audio", "genero", "meta", "tiempo", "pais"]


def spec(groups):
    """Devuelve (variables numéricas, variables categóricas) de una lista de grupos."""
    num, cat = [], []
    for g in groups:
        num += GROUPS[g][0]
        cat += GROUPS[g][1]
    return num, cat


def pipeline(num, cat, algo):
    stages, inputs = [], []
    if num:
        stages.append(Imputer(inputCols=num, outputCols=[f"{c}_imp" for c in num], strategy="median"))
        inputs += [f"{c}_imp" for c in num]
    for c in cat:
        stages += [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep"),
                   OneHotEncoder(inputCols=[f"{c}_idx"], outputCols=[f"{c}_oh"], handleInvalid="keep")]
        inputs.append(f"{c}_oh")
    stages += [VectorAssembler(inputCols=inputs, outputCol="raw", handleInvalid="keep"),
               StandardScaler(inputCol="raw", outputCol="features", withMean=False, withStd=True), algo]
    return Pipeline(stages=stages)


def class_weights(train, label="label"):
    """Agrega la columna 'w' = cociente negativos/positivos para los positivos y 1 para los negativos."""
    pos = train.filter(F.col(label) == 1).count()
    neg = train.filter(F.col(label) == 0).count()
    ratio = neg / max(pos, 1)
    return train.withColumn("w", F.when(F.col(label) == 1, F.lit(ratio)).otherwise(F.lit(1.0)))


def gbt_classifier():
    return GBTClassifier(featuresCol="features", labelCol="label", weightCol="w", maxIter=30, maxDepth=5, seed=42)
