#!/usr/bin/env bash
# Limpia el proyecto para empezar de cero. NO borra data/raw, el código ni los capítulos del informe.
#
# Uso:  bash scripts/limpiar.sh [opciones]
#   --simular               muestra qué se borraría, sin borrar
#   --si                    no pide confirmación
#   --conservar-resultados  borra solo los Parquet y cachés; conserva results/ y las figuras
#   --sin-respaldo          no crea el .zip de respaldo de results/ y figuras (data/backups/)
#   --docker                además detiene y elimina los contenedores
#   --imagen                además elimina la imagen Docker (implica --docker; la próxima vez se reconstruye)
set -euo pipefail
cd "$(dirname "$0")/.."

DOCKER=0; IMAGEN=0; SIMULAR=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --docker) DOCKER=1 ;;
    --imagen) DOCKER=1; IMAGEN=1 ;;
    --simular) SIMULAR=1; ARGS+=("$a") ;;
    *) ARGS+=("$a") ;;
  esac
done

# Contenedor temporal con los mismos volúmenes (no requiere el clúster encendido)
docker compose run --rm --no-deps jupyter python src/herramientas/limpiar_proyecto.py ${ARGS[@]+"${ARGS[@]}"}

if [ "$DOCKER" = 1 ] && [ "$SIMULAR" = 0 ]; then
  docker compose down --remove-orphans
  if [ "$IMAGEN" = 1 ]; then docker image rm tpf-bigdata:latest 2>/dev/null || true; fi
  echo "Contenedores detenidos$([ "$IMAGEN" = 1 ] && echo ' e imagen eliminada')."
fi
