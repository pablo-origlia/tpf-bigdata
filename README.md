# TPF Big Data I – Entorno Docker

Proyecto individual: **predicción del éxito de canciones en Spotify con ML y PySpark**
(dataset: *Spotify HUGE database – daily charts over 3 years*, Kaggle).

## Arquitectura

```
┌────────────────────────── red Docker ────────────────────────────┐
│                                                                  │
│  jupyter (driver)  ──►  spark-master  ──►  spark-worker × N      │
│  JupyterLab :8888       UI :8080           (2 cores / 2 GB c/u)  │
│  Spark UI   :4040       RPC :7077                                │
│                                                                  │
│  Volumen compartido  ./data  ⇄  /data   (todos los contenedores) │
└──────────────────────────────────────────────────────────────────┘
```

- **Una sola imagen** (Python 3.11 + Java 17 + PySpark 3.5.3) para todos los roles.
- **Clúster Spark standalone** con escalabilidad horizontal (*scale-out*): el número de workers se cambia en `.env` (`WORKERS`) o con `--scale`.
- **Volumen compartido** `./data` en lugar de HDFS: cada worker lee el CSV desde la misma ruta `/data`. HDFS puede agregarse en una fase posterior.

## Estructura

| Carpeta | Contenido |
|---|---|
| `data/raw/` | CSV originales de Kaggle (no se versionan) |
| `data/processed/` | Parquet generados por el pipeline |
| `notebooks/` | Notebooks de exploración y modelado |
| `src/` | Scripts reutilizables (`common/spark_session.py` crea la sesión) |
| `outputs/` | Reportes `.txt`, gráficos y tablas para el informe |
| `docs/` | Esquema e informe del TPF en Markdown |

## Puesta en marcha

1. Instalar [Docker Desktop](https://www.docker.com/products/docker-desktop/) (con `docker compose`).
2. Copiar los CSV de Kaggle en `data/raw/`.
3. Construir y levantar:

```bash
docker compose up -d --build
```

4. Abrir:
   - JupyterLab: <http://localhost:8888> (token: `bigdata`, editable en `.env`)
   - Spark Master UI: <http://localhost:8080> (deben aparecer 2 workers)
   - Spark UI de la app: <http://localhost:4040> (solo mientras hay una sesión activa)

## Ejecutar los scripts de prueba

```bash
docker compose exec jupyter python src/01_explorar_archivos.py /data/raw
docker compose exec jupyter python src/02_analizar_final_database.py /data/raw/<archivo_final>.csv
```

Los reportes quedan en `outputs/`.

## Experimento de escalabilidad (para el informe)

```bash
docker compose up -d --scale spark-worker=1   # 1 worker
docker compose up -d --scale spark-worker=2   # 2 workers
docker compose up -d --scale spark-worker=3   # 3 workers (si la RAM alcanza)
```

Medir el mismo trabajo en cada configuración y comparar tiempos en una tabla.

## Comandos útiles

```bash
docker compose ps                     # estado de los servicios
docker compose logs -f spark-master   # logs del master
docker compose down                   # detener todo (los datos se conservan)
docker compose build --no-cache       # reconstruir la imagen
```

## Ajustar recursos

Si el equipo tiene poca RAM, editar `.env`: `WORKERS=1`, `SPARK_WORKER_MEMORY=1g`, `SPARK_EXECUTOR_MEMORY=768m`, `SPARK_DRIVER_MEMORY=1g`.
Con la configuración por defecto se necesitan unos 8 GB de RAM libres para Docker.

## Hoja de ruta

| Fase | Contenido | Sección del TPF |
|---|---|---|
| 0 | Infraestructura Docker + clúster Spark | C. Metodología |
| 1 | Exploración de los dos CSV | C / D |
| 2 | Reconstrucción del puntaje de popularidad (8M+ filas) | D. Desarrollo |
| 3 | Modelos A (audio) y B (audio + letras) con MLlib | D. Desarrollo |
| 4 | Benchmark Pandas vs PySpark y escalabilidad 1/2/3 workers | D / E |
| 5 (opcional) | Prototipo Lambda con Kafka | B / E |
| 6 | Redacción del informe y conversión a Word/PDF | A–H |
