"""Creación centralizada de la SparkSession.

- Si SPARK_MASTER no está definida (o es local[*]) trabaja en modo local.
- Dentro de Docker se conecta al clúster standalone (spark://spark-master:7077).
Todo se configura desde el archivo .env, sin tocar el código.
"""
import os

from pyspark.sql import SparkSession


def get_spark(app_name: str = "tpf-bigdata", conf: dict | None = None, master: str | None = None) -> SparkSession:
    """conf: configuraciones extra de Spark; master: reemplaza a SPARK_MASTER (por ejemplo para pruebas locales)."""
    master = master or os.getenv("SPARK_MASTER", "local[*]")
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "16"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.session.timeZone", "UTC")
    )
    if not master.startswith("local"):
        builder = (
            builder.config("spark.executor.memory", os.getenv("SPARK_EXECUTOR_MEMORY", "1536m"))
            # El driver (Jupyter) debe ser alcanzable por los executors dentro de la red Docker
            .config("spark.driver.host", os.getenv("SPARK_DRIVER_HOST", "jupyter"))
            .config("spark.driver.bindAddress", "0.0.0.0")
            .config("spark.driver.port", "7078")
            .config("spark.blockManager.port", "7079")
        )
    for k, v in (conf or {}).items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
