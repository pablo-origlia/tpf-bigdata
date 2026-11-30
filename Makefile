# Atajos del proyecto. En Windows sin make, copiar los comandos de docker compose.
EXEC = docker compose exec jupyter python
STAGE_ARGS ?=

.PHONY: up down build ps logs 01 02 03 04 05 06 07 08 09 09-rapido workers2 diag informe todo todo-fondo limpiar limpiar-todo

up:      ## Levanta el clúster (master + workers + Jupyter)
	docker compose up -d --build
down:    ## Detiene todo (los datos se conservan)
	docker compose down
build:
	docker compose build --no-cache
ps:
	docker compose ps
logs:
	docker compose logs -f spark-master

01:      ## Exploración de los CSV
	$(EXEC) src/pipeline/01_exploracion.py
02:      ## Limpieza y EDA de la Final database
	$(EXEC) src/pipeline/02_eda_final_database.py
03:      ## Registros diarios -> Parquet
	$(EXEC) src/pipeline/03_registros_diarios.py
04:      ## Reconstrucción del puntaje de popularidad
	$(EXEC) src/pipeline/04_reconstruccion_popularidad.py
05:      ## Clasificación con validación cruzada (en segundo plano; ~30 min)
	docker compose exec -d jupyter sh -c "python src/pipeline/05_clasificacion_cv.py > results/05_clasificacion.log 2>&1"
06:      ## Regresión con validación cruzada (en segundo plano; ~30 min)
	docker compose exec -d jupyter sh -c "python src/pipeline/06_regresion_cv.py > results/06_regresion.log 2>&1"
07:      ## Análisis por país (en segundo plano; ~10-15 min)
	docker compose exec -d jupyter sh -c "python src/pipeline/07_analisis_por_pais.py > results/07_analisis_por_pais.log 2>&1"
08:      ## Ajuste de hiperparámetros (en segundo plano; ~60-100 min con los 3 algoritmos)
	docker compose exec -d jupyter sh -c "python src/pipeline/08_hiperparametros.py > results/08_hiperparametros.log 2>&1"
08-gbt:  ## Ajuste solo de GBT (más rápido, ~25-40 min)
	docker compose exec -d jupyter sh -c "python src/pipeline/08_hiperparametros.py --algoritmos gbt > results/08_hiperparametros.log 2>&1"
09:      ## Benchmark de escalabilidad: levanta 3 workers y mide (en segundo plano; ~60 min). Equipo en reposo y sin otra etapa en paralelo
	WORKERS=3 docker compose up -d
	sleep 10
	docker compose exec -d jupyter sh -c "python src/pipeline/09_escalabilidad.py > results/09_escalabilidad.log 2>&1"
09-rapido: ## Prueba corta del benchmark (1 repetición, volúmenes x1 y x2)
	WORKERS=3 docker compose up -d
	sleep 10
	docker compose exec -d jupyter sh -c "python src/pipeline/09_escalabilidad.py --rapido > results/09_escalabilidad.log 2>&1"
workers2: ## Vuelve a 2 workers (configuración habitual) después del benchmark
	WORKERS=2 docker compose up -d
diag:    ## Diagnósticos que documentan el hallazgo de la etapa 04
	$(EXEC) src/diagnostico/d1_discrepancias_registros.py
	$(EXEC) src/diagnostico/d2_posiciones.py

todo:    ## Ejecuta TODO el pipeline (01 a 08) en orden, en primer plano
	bash scripts/ejecutar_todo.sh
todo-fondo: ## Ejecuta todo el pipeline en segundo plano (seguimiento: tail -f results/ejecucion_pipeline.log)
	bash scripts/ejecutar_todo.sh --fondo
limpiar: ## Borra datos procesados, resultados y figuras generados (con respaldo y confirmación). No toca data/raw ni el código
	bash scripts/limpiar.sh
limpiar-todo: ## Igual que limpiar, y además elimina contenedores e imagen Docker
	bash scripts/limpiar.sh --imagen

informe: ## Compila el informe en LaTeX -> docs/informe/build/main.pdf (usa Docker)
	docker compose --profile docs run --rm latex
