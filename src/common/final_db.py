"""Lectura y limpieza de la 'Final database.csv'.

Problemas detectados en la exploración (script 01):
  - Spark infería como string casi todas las columnas numéricas y 'Release_date'
    contenía fragmentos de texto => hay filas corruptas / desalineadas
    (comillas dobles escapadas con "" y saltos de línea dentro de campos).
  - Valores imposibles (p. ej. time_signature promedio = 97).
  - Nombres de columna con sufijos raros (Country0, Album9, album31, country36).

Estrategia: leer TODO como texto con el parser correcto (multiLine + escape '"'),
castear a número y descartar filas con valores fuera de rango, informando cuántas
se descartan por cada regla.
"""
from pyspark.sql import DataFrame, SparkSession, functions as F

RENAMES = {
    "Country0": "Country",
    "Album9": "Album",
    "album31": "is_album",
    "country36": "is_country_genre",
    "acoustics": "acousticness",
    "liveliness": "liveness",
}

STRING_COLS = {
    "Country", "Uri", "Title", "Artist", "Album/Single", "Genre", "Album",
    "Release_date", "Genre_new", "Cluster", "LDA_Topic", "Explicit",
}

AUDIO = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "duration_ms", "time_signature",
]

# (columna, mínimo, máximo) válidos
RANGES = [
    ("danceability", 0, 1), ("energy", 0, 1), ("speechiness", 0, 1),
    ("acousticness", 0, 1), ("instrumentalness", 0, 1), ("liveness", 0, 1),
    ("valence", 0, 1), ("loudness", -60, 5), ("tempo", 20, 300),
    ("duration_ms", 10_000, 3_600_000), ("key", -1, 11), ("mode", 0, 1),
    ("time_signature", 0, 7), ("Top50_dummy", 0, 1), ("Popularity", 0.0001, 1e9),
]

METADATA_NUM = [
    "Explicit_true", "is_album", "compilation", "single", "Track_number",
    "Tracks_in_album", "Released_after_2017", "Days_since_release",
]

LYRIC_NUM = [
    "syuzhet_norm", "bing_norm", "afinn_norm", "nrc_norm", "n_words",
    "anger_norm2", "anticipation_norm2", "disgust_norm2", "fear_norm2",
    "joy_norm2", "sadness_norm2", "surprise_norm2", "trust_norm2",
    "negative_norm2", "positive_norm2", "Bayes",
    "Celebrate", "Desire", "Explore", "Fun", "Hope", "Love", "Nostalgia", "Thug",
]


def read_final_raw(spark: SparkSession, path: str) -> DataFrame:
    """Todo como texto, con el parser CSV correcto para campos con comillas/saltos."""
    return (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(path)
    )


def clean_final(df: DataFrame):
    """Devuelve (df_limpio, informe) donde informe es una lista de (regla, filas_invalidas)."""
    for old, new in RENAMES.items():
        if old in df.columns:
            df = df.withColumnRenamed(old, new)

    df = df.select(
        *[
            (F.col(f"`{c}`") if c in STRING_COLS else F.col(f"`{c}`").cast("double")).alias(c)
            for c in df.columns
        ]
    )

    invalid = {}
    for c, lo, hi in RANGES:
        invalid[f"{c} fuera de rango [{lo}, {hi}]"] = ~F.coalesce(F.col(c).between(lo, hi), F.lit(False))
    invalid["Country nulo"] = F.col("Country").isNull()
    invalid["Uri inválida"] = ~F.coalesce(F.col("Uri").startswith("https://open.spotify.com/track/"), F.lit(False))

    total = df.count()
    flags = df.agg(*[F.sum(cond.cast("int")).alias(name) for name, cond in invalid.items()]).collect()[0].asDict()
    report = [("Filas totales leídas", total)]
    report += [(name, int(v or 0)) for name, v in flags.items()]

    valid = F.lit(True)
    for cond in invalid.values():
        valid = valid & ~cond
    clean = df.filter(valid)
    kept = clean.count()
    report.append(("Filas válidas conservadas", kept))
    report.append(("Filas descartadas (cualquier regla)", total - kept))

    clean = clean.withColumn("Release_date", F.to_date("Release_date", "yyyy-MM-dd"))
    return clean, report


def load_final_clean(spark: SparkSession, path: str):
    return clean_final(read_final_raw(spark, path))
