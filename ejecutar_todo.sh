#!/usr/bin/env bash
# Levanta el clúster (si hace falta) y ejecuta el pipeline completo de forma secuencial.
#
# Uso:  bash scripts/ejecutar_todo.sh [--fondo] [opciones del pipeline]
#   --fondo            lanza el pipeline en segundo plano (no se corta si cerrás la terminal)
#   --desde 05         retoma desde una etapa      --hasta 04   corta en una etapa
#   --solo 05,06       solo esas etapas            --saltar 05  omite etapas
#   --rapido           modo de prueba (menos pliegues en 05, 06 y 07)
#   --diagnosticos     incluye los diagnósticos d1 y d2
#   --simular          muestra el plan sin ejecutar
set -euo pipefail
cd "$(dirname "$0")/.."

FONDO=0; ARGS=()
for a in "$@"; do
  if [ "$a" = "--fondo" ]; then FONDO=1; else ARGS+=("$a"); fi
done

docker compose up -d --build
sleep 5   # tiempo para que los workers se registren en el master

if [ "$FONDO" = 1 ]; then
  docker compose exec -d jupyter sh -c "python src/herramientas/ejecutar_pipeline.py ${ARGS[*]-} > results/ejecucion_pipeline.log 2>&1"
  echo "Pipeline lanzado en segundo plano."
  echo "  Seguimiento:  tail -f results/ejecucion_pipeline.log"
  echo "  Resumen final: results/ejecucion_pipeline.txt"
else
  docker compose exec -T jupyter python src/herramientas/ejecutar_pipeline.py ${ARGS[@]+"${ARGS[@]}"}
fi
