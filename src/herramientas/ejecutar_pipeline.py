"""
Ejecuta el pipeline completo (o una parte) de forma secuencial.

Qué hace:
  - Verifica que existan los CSV originales y que el clúster Spark responda.
  - Ejecuta las etapas en orden (01 -> 08), deteniéndose ante el primer error.
  - Comprueba que cada etapa deje sus salidas y que las entradas necesarias existan antes de empezar.
  - Guarda el log de cada etapa en results/logs/ y un resumen con tiempos en results/ejecucion_pipeline.txt.

Uso (dentro del contenedor):
    python src/herramientas/ejecutar_pipeline.py                  # etapas 01 a 08
    python src/herramientas/ejecutar_pipeline.py --simular        # muestra el plan sin ejecutar
    python src/herramientas/ejecutar_pipeline.py --desde 05       # retoma desde la etapa 05
    python src/herramientas/ejecutar_pipeline.py --hasta 04       # solo hasta la etapa 04
    python src/herramientas/ejecutar_pipeline.py --solo 05,06     # solo esas etapas
    python src/herramientas/ejecutar_pipeline.py --saltar 05,06   # todo menos esas etapas
    python src/herramientas/ejecutar_pipeline.py --rapido         # 05 a 08 en modo de prueba (menos pliegues)
    python src/herramientas/ejecutar_pipeline.py --diagnosticos   # incluye d1 y d2 (después de la etapa 04)

Desde el host:  bash scripts/ejecutar_todo.sh   (o:  make todo)
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from tpf import config  # noqa: E402

R = config.RESULTS_DIR
ETAPAS = [
    dict(id="01", nombre="Exploración de los CSV", script="pipeline/01_exploracion.py", dur="1-3 min",
         requiere=[config.FINAL_CSV, config.CHARTS_CSV], salidas=[R / "01_exploracion/reporte.txt"]),
    dict(id="02", nombre="Limpieza y EDA de la Final database", script="pipeline/02_eda_final_database.py", dur="1-3 min",
         requiere=[config.FINAL_CSV], salidas=[config.FINAL_CLEAN_PQ]),
    dict(id="03", nombre="Registros diarios -> Parquet", script="pipeline/03_registros_diarios.py", dur="2-5 min",
         requiere=[config.CHARTS_CSV], salidas=[config.CHARTS_PQ]),
    dict(id="04", nombre="Reconstrucción del puntaje de popularidad", script="pipeline/04_reconstruccion_popularidad.py", dur="2-5 min",
         requiere=[config.CHARTS_PQ, config.FINAL_CSV], salidas=[config.POPULARITY_PQ]),
    dict(id="d1", nombre="Diagnóstico d1 (discrepancias)", script="diagnostico/d1_discrepancias_registros.py", dur="2-5 min", opcional=True,
         requiere=[config.CHARTS_PQ, config.CHARTS_CSV, config.FINAL_CSV], salidas=[R / "diagnostico/d1_discrepancias_registros.txt"]),
    dict(id="d2", nombre="Diagnóstico d2 (posiciones)", script="diagnostico/d2_posiciones.py", dur="1-3 min", opcional=True,
         requiere=[config.CHARTS_PQ, config.FINAL_CSV], salidas=[R / "diagnostico/d2_posiciones.txt"]),
    dict(id="05", nombre="Clasificación con validación cruzada", script="pipeline/05_clasificacion_cv.py", dur="20-40 min", rapido=True,
         requiere=[config.FINAL_CLEAN_PQ], salidas=[R / "05_clasificacion/cv_resumen.csv"]),
    dict(id="06", nombre="Regresión con validación cruzada", script="pipeline/06_regresion_cv.py", dur="20-40 min", rapido=True,
         requiere=[config.FINAL_CLEAN_PQ, config.POPULARITY_PQ], salidas=[R / "06_regresion/reg_resumen.csv"]),
    dict(id="07", nombre="Análisis por país", script="pipeline/07_analisis_por_pais.py", dur="10-20 min", rapido=True,
         requiere=[config.FINAL_CLEAN_PQ], salidas=[R / "07_analisis_por_pais/auc_por_pais.csv"]),
    dict(id="08", nombre="Ajuste de hiperparámetros", script="pipeline/08_hiperparametros.py", dur="60-100 min", rapido=True,
         requiere=[config.FINAL_CLEAN_PQ], salidas=[R / "08_hiperparametros/resumen_ajuste.csv"]),
    # La 09 NO forma parte del plan por defecto (exige 3 workers, equipo en reposo y no correr otra etapa a la vez):
    # se ejecuta con `make 09`, o aquí con --solo 09 / --hasta 09.
    dict(id="09", nombre="Benchmark de escalabilidad (3 workers)", script="pipeline/09_escalabilidad.py", dur="50-70 min", rapido=True,
         requiere=[config.FINAL_CLEAN_PQ, config.CHARTS_PQ, config.CHARTS_CSV], salidas=[R / "09_escalabilidad/resumen_speedup.csv"]),
]
IDS = [e["id"] for e in ETAPAS]
RUIDO = ("WARN ", "Setting default log level", "To adjust logging level", "WARNING: An illegal reflective")


def lista(valor):
    ids = [x.strip().lower() for x in valor.split(",") if x.strip()]
    malos = [x for x in ids if x not in IDS]
    if malos:
        raise argparse.ArgumentTypeError(f"etapas inválidas: {malos}. Válidas: {IDS}")
    return ids


def fmt(seg):
    seg = int(seg)
    return f"{seg // 3600}h {seg % 3600 // 60:02d}m {seg % 60:02d}s" if seg >= 3600 else f"{seg // 60}m {seg % 60:02d}s"


def seleccionar(a):
    if a.solo:
        sel = [e for e in ETAPAS if e["id"] in a.solo]
    else:
        num = [e for e in ETAPAS if not e.get("opcional")]
        ids_num = [e["id"] for e in num]
        for nombre, v in (("--desde", a.desde), ("--hasta", a.hasta)):
            if v not in ids_num:
                sys.exit(f"{nombre} debe ser una etapa numérica: {ids_num}")
        i0, i1 = ids_num.index(a.desde), ids_num.index(a.hasta)
        if i0 > i1:
            sys.exit("--desde no puede ser posterior a --hasta")
        validas = set(ids_num[i0:i1 + 1])
        sel = [e for e in ETAPAS if (e["id"] in validas) or (a.diagnosticos and e.get("opcional") and a.desde <= "04" <= a.hasta)]
    return [e for e in sel if e["id"] not in (a.saltar or [])]


def clúster_responde():
    master = os.getenv("SPARK_MASTER", "local[*]")
    if not master.startswith("spark://"):
        return True, f"modo local ({master})"
    u = urlparse(master)
    try:
        socket.create_connection((u.hostname, u.port or 7077), timeout=4).close()
        return True, master
    except OSError as e:
        return False, f"{master} ({e})"


def main():
    ap = argparse.ArgumentParser(description="Ejecuta el pipeline del TPF de forma secuencial.")
    ap.add_argument("--desde", default="01")
    ap.add_argument("--hasta", default="08")
    ap.add_argument("--solo", type=lista, help="lista de etapas separadas por coma (ej.: 05,06)")
    ap.add_argument("--saltar", type=lista, help="etapas a omitir (ej.: 05,06)")
    ap.add_argument("--rapido", action="store_true", help="modo de prueba en 05, 06, 07 y 08 (menos pliegues)")
    ap.add_argument("--diagnosticos", action="store_true", help="incluye los diagnósticos d1 y d2")
    ap.add_argument("--simular", action="store_true", help="muestra el plan sin ejecutar nada")
    ap.add_argument("--seguir-si-falla", action="store_true", help="no detenerse ante el primer error")
    a = ap.parse_args()

    sel = seleccionar(a)
    if not sel:
        sys.exit("No hay etapas para ejecutar con esos parámetros.")

    print("=" * 70)
    print(f"PIPELINE TPF BIG DATA I | {datetime.now():%Y-%m-%d %H:%M:%S}{' | MODO RÁPIDO' if a.rapido else ''}")
    print("=" * 70)
    print("Plan de ejecución:")
    for e in sel:
        print(f"  {e['id']}  {e['nombre']:<44} ~{e['dur']}{'  (modo rápido)' if a.rapido and e.get('rapido') else ''}")

    # --- comprobaciones previas: entradas disponibles o producidas por una etapa anterior del plan
    producido, problemas = set(), []
    for e in sel:
        for req in e["requiere"]:
            if Path(req) not in producido and not Path(req).exists():
                problemas.append(f"  etapa {e['id']}: falta {req}")
        producido.update(Path(s) for s in e["salidas"])
    if problemas:
        print("\nNo se puede ejecutar el plan:")
        print("\n".join(problemas))
        print("Copiá los CSV de Kaggle a data/raw/ o ejecutá antes las etapas que generan esas entradas.")
        sys.exit(2)
    ok, det = clúster_responde()
    print(f"\nClúster Spark: {'OK' if ok else 'NO RESPONDE'} - {det}")
    if not ok and not a.simular:
        print("Levantalo con:  docker compose up -d")
        sys.exit(2)
    if a.simular:
        print("\n(simulación: no se ejecutó nada)")
        return

    (R / "logs").mkdir(parents=True, exist_ok=True)
    resumen, t_total, fallo = [], time.time(), False
    for e in sel:
        cmd = [sys.executable, str(SRC / e["script"])] + (["--rapido"] if a.rapido and e.get("rapido") else [])
        log = R / "logs" / f"{e['id']}_{Path(e['script']).stem}.log"
        print("\n" + "-" * 70)
        print(f"[{e['id']}] {e['nombre']}  ->  log: {log}")
        print("-" * 70)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(SRC.parent))
            for linea in p.stdout:
                lf.write(linea)
                if not any(r in linea for r in RUIDO):
                    sys.stdout.write(linea)
                    sys.stdout.flush()
            rc = p.wait()
        dur = time.time() - t0
        faltan = [str(s) for s in e["salidas"] if not Path(s).exists()]
        estado = "OK" if rc == 0 and not faltan else "FALLÓ"
        if faltan and rc == 0:
            print(f"   la etapa terminó pero no dejó sus salidas: {faltan}")
        resumen.append((e["id"], e["nombre"], estado, dur))
        print(f"[{e['id']}] {estado} en {fmt(dur)}")
        if estado != "OK":
            fallo = True
            if not a.seguir_si_falla:
                print(f"\nDetenido en la etapa {e['id']}. Revisá el log: {log}")
                break

    total = time.time() - t_total
    lineas = ["=" * 70, f"RESUMEN DE LA EJECUCIÓN | {datetime.now():%Y-%m-%d %H:%M:%S}", "=" * 70,
              f"{'Etapa':<6}{'Descripción':<48}{'Estado':<9}{'Duración':>10}"]
    lineas += [f"{i:<6}{n:<48}{s:<9}{fmt(d):>10}" for i, n, s, d in resumen]
    lineas += ["-" * 70, f"{'Total':<63}{fmt(total):>10}",
               "Resultado: " + ("CON ERRORES" if fallo else "PIPELINE COMPLETO" if len(resumen) == len(sel) else "INCOMPLETO")]
    print("\n" + "\n".join(lineas))
    (R / "ejecucion_pipeline.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    sys.exit(1 if fallo else 0)


if __name__ == "__main__":
    main()
