# TPF Big Data I – Predicción del éxito de canciones en Spotify con PySpark

Trabajo final **individual** de la cátedra *Big Data I* (Maestría en Ciencias de Datos, UCASAL).
Analiza el conjunto [*Spotify HUGE database – daily charts over 3 years*](https://www.kaggle.com/datasets/pepepython/spotify-huge-database-daily-charts-over-3-years)
(rankings diarios Top 200 de 34 países y del ranking global, 2017–2020; más de 9,8 millones de registros) con un pipeline reproducible en PySpark sobre un clúster Spark en Docker.

## Resultados principales

- El **puntaje de popularidad** de los autores se reproduce al **100 %** (170.611 pares) una vez corregidos los bordes de los tramos de modificadores (11, 51 y 101 en lugar de 10, 50 y 100).
- **Clasificación** (¿llega al Top 50?): AUC de **0,644** con variables sin fuga (GBT, validación cruzada por canción), **0,666** con hiperparámetros ajustados (validación cruzada anidada) y 0,686 con `Artist_followers`, que es una variable posterior al éxito.
- **Regresión**: R² de **0,095** (`log(Popularity)`) y **0,130** (`log(días en el ranking)`).
- El **audio** aporta poco y las **letras** no aportan. El **país** importa: el AUC del modelo global va de 0,579 a 0,705 según el mercado (Argentina: 0,677) y los modelos locales superan al global en 7 de 11 mercados (5 de 11 con el GBT ajustado; H3 respaldada).
- **Parquet** reduce unas 10 veces el tiempo de una misma agregación respecto del CSV.
- **Escalabilidad**: con 3 workers, Spark acelera entre 1,07 y 1,93 veces según la carga (solo la lectura de CSV supera 1,8); scikit-learn entrena el GBT 7 a 11 veces más rápido que Spark en 170 mil filas; pandas iguala a Spark con 39 M de filas y deja de entrar en el límite de memoria (5 GB) con 78 M.

## Estructura

```
tpf/
├── docker-compose.yml      # clúster Spark (master + workers) + JupyterLab
├── Dockerfile              # una sola imagen para todos los roles
├── Makefile                # atajos: make up | 01 ... 06 | diag 
├── .env                    # recursos del clúster y rutas
├── requirements.txt
│
├── data/
│   ├── raw/                # CSV originales de Kaggle (no se versionan)
│   └── processed/          # Parquet generados por el pipeline
│
├── src/
│   ├── tpf/                # paquete reutilizable
│   │   ├── config.py       # rutas y constantes (única fuente de verdad)
│   │   ├── spark_session.py
│   │   ├── final_db.py     # lectura y limpieza de la Final database
│   │   ├── modeling.py     # grupos de variables, pipeline MLlib, pesos de clase
│   │   └── report.py       # reporte por etapa
│   ├── pipeline/           # etapas numeradas del análisis
│   └── herramientas/       # ejecutar_pipeline.py (secuencial) y limpiar_proyecto.py
│
├── results/<etapa>/        # reportes y tablas CSV de cada etapa
│
├── notebooks/              # exploración interactiva
└── scripts/                # ejecutar_todo.sh, limpiar.sh, etc.
```

## Pipeline

| Etapa | Script | Qué hace |
|---|---|---|
| 01 | `pipeline/01_exploracion.py` | Exploración de los CSV |
| 02 | `pipeline/02_eda_final_database.py` | Limpieza y descripción de la *Final database* → `final_clean.parquet`|
| 03 | `pipeline/03_registros_diarios.py` | Validación de 9,8 M de registros → `charts.parquet`; CSV vs Parquet |
| 04 | `pipeline/04_reconstruccion_popularidad.py` | Reconstrucción del puntaje y validación de bordes → `popularity_recalc.parquet` |
| 05 | `pipeline/05_clasificacion_cv.py` | Clasificación, validación cruzada, ablación, importancia |
| 06 | `pipeline/06_regresion_cv.py` | Regresión (dos objetivos), mismo diseño |
| 07 | `pipeline/07_analisis_por_pais.py` | AUC por país, perfil sonoro del éxito, modelo local vs global, Argentina en detalle; genera figuras en `docs/informe/figuras/` |
| 08 | `pipeline/08_hiperparametros.py` | Ajuste de hiperparámetros con validación cruzada anidada y agrupada por canción; local vs global con el modelo ajustado; figuras `f08_*.png` |
| 09 | `pipeline/09_escalabilidad.py` | Benchmark de escalabilidad: Spark con 1, 2 y 3 workers frente a pandas y scikit-learn, con datos replicados sintéticos (x4, x8). |
| d1, d2 | `diagnostico/` | Trazabilidad del hallazgo sobre el puntaje |

Cada etapa lee de `data/` y de las etapas previas, y escribe `results/<etapa>/reporte.txt` (más CSV cuando corresponde).

## Puesta en marcha

1. Instalar Docker Desktop.
2. Copiar los CSV de Kaggle en `data/raw/` (`Final database.csv` y `Database to calculate popularity.csv`).
3. Levantar el clúster y correr las etapas:

```bash
make up                  # docker compose up -d --build
make 01 02 03 04         # etapas rápidas
make 05 06               # modelos con validación cruzada (en segundo plano)
make 07                  # análisis por país (en segundo plano)
make 09                  # benchmark de escalabilidad; después: make workers2
make 08                  # ajuste de hiperparámetros (en segundo plano)
make diag                # opcional: diagnósticos
```

Sin `make`: `docker compose exec jupyter python src/pipeline/<script>.py`.

Interfaces: JupyterLab <http://localhost:8888> (token en `.env`), Spark Master <http://localhost:8080>, Spark UI <http://localhost:4040>.

**Etapa 09 (benchmark).** Pide más recursos que el resto: 3 workers de 2 núcleos, por lo que conviene asignar a Docker al menos 8 CPU y 12 GB de memoria (Docker Desktop > Settings > Resources), cerrar otras aplicaciones y no ejecutar otra etapa a la vez; no forma parte de `make todo`.

**Recursos.** Con la configuración por defecto (2 workers de 2 GB y driver de 2 GB) se necesitan unos 8 GB de RAM libres para Docker. Si hace falta, ajustar `WORKERS`, `SPARK_WORKER_MEMORY`, `SPARK_EXECUTOR_MEMORY` y `SPARK_DRIVER_MEMORY` en `.env`. Cerrar otras aplicaciones pesadas antes de correr las etapas 05 y 06.

## Ejecutar todo el pipeline y empezar de cero

```bash
make todo                # levanta el clúster y ejecuta las etapas 01 a 08 en orden
make todo-fondo          # lo mismo en segundo plano: tail -f results/ejecucion_pipeline.log
bash scripts/ejecutar_todo.sh --desde 05        # retomar desde una etapa
bash scripts/ejecutar_todo.sh --solo 05,06      # solo algunas etapas
bash scripts/ejecutar_todo.sh --rapido          # prueba rápida de 05 a 08
bash scripts/ejecutar_todo.sh --simular         # muestra el plan sin ejecutar

make limpiar             # borra datos procesados, resultados generados
bash scripts/limpiar.sh --simular               # muestra qué se borraría
bash scripts/limpiar.sh --conservar-resultados  # borra solo los Parquet y cachés
make limpiar-todo        # además elimina contenedores e imagen Docker
```

- La ejecución verifica los CSV y el clúster, comprueba las entradas de cada etapa y guarda un log por etapa en `results/logs/` y un resumen con tiempos en `results/ejecucion_pipeline.txt`.
- La limpieza **no toca** `data/raw/`, el código ni la configuración. Antes de borrar `results/` y las figuras crea un respaldo en `data/backups/`.
- Sin `make` ni bash (por ejemplo, en Windows): `docker compose exec jupyter python src/herramientas/ejecutar_pipeline.py` y `docker compose run --rm --no-deps jupyter python src/herramientas/limpiar_proyecto.py`.
- Secuencia para reproducir el trabajo desde cero: `make limpiar` y luego `make todo-fondo`.


## Convenciones

- Una etapa = un script en `src/pipeline/` + una carpeta en `results/`.
- Las rutas se definen **solo** en `src/tpf/config.py` (o por variables de entorno en `.env`).
- Los reportes se escriben con `tpf.report.Report`; los CSV con `rep.csv(df, "nombre.csv")`.
- Los datos y los Parquet no se versionan; los reportes de `results/` sí.
