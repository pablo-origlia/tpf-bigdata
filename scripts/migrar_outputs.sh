#!/usr/bin/env bash
# Mueve los resultados y datos de la estructura anterior a la nueva.
# Uso (desde la raíz del proyecto nuevo):  bash scripts/migrar_outputs.sh /ruta/al/proyecto/anterior
set -euo pipefail
OLD="${1:?Indicá la ruta del proyecto anterior (la que contiene outputs/ y data/)}"
mv_if() { [ -e "$1" ] && { mkdir -p "$(dirname "$2")"; cp -v "$1" "$2"; } || echo "(no existe) $1"; }

O="$OLD/outputs"
mv_if "$O/resultados_01_exploracion.txt"   results/01_exploracion/reporte.txt
mv_if "$O/resultados_02_final_db.txt"      results/02_eda_final_database/reporte_historico_con_modelos_base.txt
mv_if "$O/resultados_modelos.csv"          results/02_eda_final_database/resultados_modelos_base.csv
mv_if "$O/resultados_03_popularidad.txt"   results/03_registros_diarios/reporte_historico.txt
mv_if "$O/resultados_06_bordes.txt"        results/04_reconstruccion_popularidad/reporte.txt
mv_if "$O/resultados_04_diagnostico.txt"   results/diagnostico/d1_discrepancias_registros.txt
mv_if "$O/resultados_05_posiciones.txt"    results/diagnostico/d2_posiciones.txt
mv_if "$O/resultados_07_modelos_v2.txt"    results/05_clasificacion/reporte.txt
for f in cv_por_pliegue cv_resumen cv_diferencias_pareadas importancia_variables; do
  mv_if "$O/$f.csv" "results/05_clasificacion/$f.csv"; done
mv_if "$O/resultados_08_regresion.txt"     results/06_regresion/reporte.txt
for f in reg_por_pliegue reg_resumen reg_diferencias_pareadas reg_importancia; do
  mv_if "$O/$f.csv" "results/06_regresion/$f.csv"; done
mkdir -p results/logs
for f in "$O"/log_*.txt; do [ -e "$f" ] && cp -v "$f" results/logs/; done || true

# Datos: se reutilizan los Parquet ya generados (evita reprocesar)
for d in charts.parquet final_clean.parquet; do
  [ -e "$OLD/data/processed/$d" ] && cp -rv "$OLD/data/processed/$d" data/processed/ || echo "(no existe) $d"
done
[ -e "$OLD/data/processed/popularity_recalc_v2.parquet" ] && cp -rv "$OLD/data/processed/popularity_recalc_v2.parquet" data/processed/popularity_recalc.parquet || true
[ -d "$OLD/data/raw" ] && cp -nv "$OLD"/data/raw/*.csv data/raw/ 2>/dev/null || true
echo "Migración terminada. Revisá results/ y data/."
