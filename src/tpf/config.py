"""Rutas y constantes del proyecto (única fuente de verdad).

Todas las rutas pueden sobreescribirse con variables de entorno (ver .env).
Dentro de Docker: /data (volumen ./data) y /app/results (volumen ./results).
"""
import os
from pathlib import Path

DATA_RAW = Path(os.getenv("DATA_RAW", "/data/raw"))
DATA_PROCESSED = Path(os.getenv("DATA_PROCESSED", "/data/processed"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "/app/results"))
BACKUPS_DIR = Path(os.getenv("BACKUPS_DIR", str(DATA_PROCESSED.parent / "backups")))   # respaldos de results/ antes de limpiar
FIGURAS_DIR = Path(os.getenv("FIGURAS_DIR", "/app/docs/informe/figuras"))   # figuras del informe (sin leyenda: la numeración la define el informe)

# Archivos originales (Kaggle)
FINAL_CSV = DATA_RAW / "Final database.csv"
CHARTS_CSV = DATA_RAW / "Database to calculate popularity.csv"

# Datos intermedios (Parquet)
CHARTS_PQ = DATA_PROCESSED / "charts.parquet"                 # registros diarios tipados y validados
FINAL_CLEAN_PQ = DATA_PROCESSED / "final_clean.parquet"       # Final database limpia
POPULARITY_PQ = DATA_PROCESSED / "popularity_recalc.parquet"  # puntaje reconstruido por (país, canción)

# Protocolo de modelado
K_FOLDS = 5
T975 = {3: 4.303, 5: 2.776}   # t de Student (0.975, K-1 g.l.) para IC 95 %

# Etapas -> carpeta de resultados (cada etapa alimenta una sección del informe)
STAGES = {
    "01": "01_exploracion",
    "02": "02_eda_final_database",
    "03": "03_registros_diarios",
    "04": "04_reconstruccion_popularidad",
    "05": "05_clasificacion",
    "06": "06_regresion",
    "07": "07_analisis_por_pais",
    "08": "08_hiperparametros",
    "09": "09_escalabilidad",
    "diag": "diagnostico",
}
