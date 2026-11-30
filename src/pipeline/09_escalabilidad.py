"""
Etapa 09 - Escalabilidad del procesamiento: Spark con 1, 2 y 3 workers frente a pandas / scikit-learn

Preguntas:
  1. ¿Cuánto se acelera el procesamiento al sumar workers (escalabilidad horizontal)?
  2. ¿A partir de qué volumen conviene Spark frente a una herramienta de un solo nodo?

Cargas de trabajo (datos reales del proyecto):
  W1  Agregación del puntaje por (país, canción) sobre los registros diarios (9,8 M de filas, Parquet)
  W2  Lectura y validación del CSV de registros diarios (1,4 GB), con agregación por país
  W3  Preprocesamiento + entrenamiento de un GBT (modelo E5) sobre la Final database (170 mil filas)
  W4  W1 sobre datos REPLICADOS x4 y x8 (39 M y 78 M de filas). Los datos replicados son SINTÉTICOS: se
      generan copiando los registros y sufijando la URI con el número de copia (la cantidad de canciones
      crece con el volumen); sirven solo para medir escalabilidad, no para análisis.

Configuraciones: 1, 2 y 3 workers de 2 núcleos (2, 4 y 6 núcleos). Los 3 workers están siempre encendidos y
cada corrida limita los núcleos con spark.cores.max (una sesión Spark nueva por configuración).
Mediciones: 1 corrida de calentamiento (descartada) + repeticiones; se informa la mediana y el rango.
AQE desactivada y particiones de shuffle fijas, para que las configuraciones sean comparables.
Métricas: aceleración S = T(1 worker) / T(p workers) y eficiencia E = S / p.

Criterios fijados ANTES de ver los resultados:
  K1. Una carga "escala bien" si con 3 workers la aceleración es >= 1,8 (eficiencia >= 0,6).
  K2. Existe un volumen de cruce: para el mayor volumen medido, Spark (mejor configuración) es más rápido que
      pandas, o pandas no entra en el límite de memoria.

Orden de ejecución: (A) generación de los datos replicados; (B) pandas y scikit-learn en subprocesos con límite
de memoria (se detienen y se registran como "no entra" si lo superan); (C) Spark por configuración.

Requisitos: etapas 02 y 03 ejecutadas; 3 workers encendidos (en .env: WORKERS=3 y `docker compose up -d`;
`make 09` lo hace). Equipo en reposo y SIN correr otras etapas a la vez.

Uso:    python src/pipeline/09_escalabilidad.py [--rapido] [--limite-memoria-gb 5] [--conservar-datos]
        --rapido            1 repetición, volúmenes x1 y x2 (prueba del script)
        --conservar-datos   no borra los Parquet replicados al terminar
Salida: results/09_escalabilidad/{reporte.txt, corridas.csv, resumen_speedup.csv, comparacion_herramientas.csv}
        docs/informe/figuras/f09_*.png   (figuras SIN leyenda; la numeración la define el informe)
Informe: Metodología (evaluación de escalabilidad) y Desarrollo (escalabilidad).
"""
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from tpf import config
from tpf.report import Report

RAPIDO = "--rapido" in sys.argv
CONSERVAR = "--conservar-datos" in sys.argv
LIMITE_GB = float(sys.argv[sys.argv.index("--limite-memoria-gb") + 1]) if "--limite-memoria-gb" in sys.argv else 5.0
TIMEOUT_S = 25 * 60
WORKERS_CFG = [1, 2, 3]
CORES_PER_WORKER = 2
VOLUMENES = [1, 2] if RAPIDO else [1, 4, 8]
REPS = {"w1": 1 if RAPIDO else 3, "w2": 1 if RAPIDO else 2, "w3": 1 if RAPIDO else 3, "w4": 1 if RAPIDO else 2}
BENCH_DIR = config.DATA_PROCESSED / "bench"
FIG_DIR = config.FIGURAS_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

rep = Report("09_escalabilidad")
out, show = rep.out, rep.show
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORES = {"W1": "#1f4e79", "W2": "#c0392b", "W3": "#27ae60", "W4 x4": "#8e44ad", "W4 x8": "#e67e22"}


def savefig(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    out(f"   figura guardada: {p}")


def ruta_volumen(v):
    return str(config.CHARTS_PQ) if v == 1 else str(BENCH_DIR / f"charts_x{v}.parquet")


rows = []   # una fila por corrida medida


def registrar(carga, herramienta, volumen, nucleos, rep_i, segundos, estado="ok", pico_mb=None):
    rows.append(dict(carga=carga, herramienta=herramienta, volumen=volumen, nucleos=nucleos, repeticion=rep_i,
                     segundos=segundos, estado=estado, pico_memoria_mb=pico_mb))


# =========================================================================================
# Entorno
# =========================================================================================
def meminfo_gb():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal"):
                return int(l.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("nan")


def master_ui_json():
    master = os.getenv("SPARK_MASTER", "local[*]")
    if not master.startswith("spark://"):
        return None
    u = urlparse(master)
    try:
        with urllib.request.urlopen(f"http://{u.hostname}:8080/json/", timeout=5) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        sys.exit(f"No se pudo consultar el master de Spark ({e}). ¿Está encendido el clúster? (docker compose up -d)")


out("=" * 70)
out("ENTORNO DE MEDICIÓN")
out(f"Fecha: {time.strftime('%Y-%m-%d %H:%M:%S')} | Sistema: {platform.platform()} | Python {platform.python_version()}")
out(f"CPU visibles por el contenedor: {os.cpu_count()} | Memoria visible: {meminfo_gb():.1f} GB")
ui = master_ui_json()
LOCAL = ui is None
if LOCAL:
    out(f"Modo LOCAL (SPARK_MASTER={os.getenv('SPARK_MASTER', 'local[*]')}): los workers se simulan con hilos (solo para pruebas del script).")
else:
    vivos = [w for w in ui.get("workers", []) if w.get("state") == "ALIVE"]
    out(f"Workers vivos en el master: {len(vivos)} | núcleos por worker: {[w['cores'] for w in vivos]} | memoria por worker (MB): {[w['memory'] for w in vivos]}")
    if len(vivos) < max(WORKERS_CFG):
        sys.exit(f"Se necesitan {max(WORKERS_CFG)} workers encendidos y hay {len(vivos)}. Poné WORKERS=3 en .env y ejecutá `docker compose up -d` (o usá `make 09`).")
    if (os.cpu_count() or 0) < CORES_PER_WORKER * max(WORKERS_CFG) + 1:
        out(f"AVISO: el contenedor ve {os.cpu_count()} CPU y la configuración de 3 workers usa {CORES_PER_WORKER * 3} núcleos más el driver: "
            "la aceleración puede saturarse por falta de hardware y no por el algoritmo. Aumentá las CPU de Docker (Settings > Resources).")
out(f"Límite de memoria para pandas/scikit-learn: {LIMITE_GB:.1f} GB (se detienen y se registran como 'no entra' si lo superan)")
out(f"Repeticiones medidas (más 1 de calentamiento): {REPS} | volúmenes: {VOLUMENES} | modo: {'RÁPIDO' if RAPIDO else 'COMPLETO'}")
for f in (config.CHARTS_PQ, config.FINAL_CLEAN_PQ, config.CHARTS_CSV):
    if not Path(f).exists():
        sys.exit(f"Falta {f}: ejecutá antes las etapas 02 y 03.")

from tpf.spark_session import get_spark  # noqa: E402


def sesion(workers, nombre):
    conf = {"spark.sql.adaptive.enabled": "false", "spark.sql.shuffle.partitions": "24", "spark.default.parallelism": "24",
            "spark.executor.cores": str(CORES_PER_WORKER)}
    nucleos = CORES_PER_WORKER * workers
    if LOCAL:
        spark = get_spark(nombre, conf=conf, master=f"local[{nucleos}]")
    else:
        conf["spark.cores.max"] = str(nucleos)
        spark = get_spark(nombre, conf=conf)
    spark.range(1000).count()   # fuerza el arranque de los executors
    n_exec = 1 if LOCAL else max(spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size() - 1, 0)
    return spark, nucleos, n_exec


# =========================================================================================
# A) Datos replicados (sintéticos) para W4
# =========================================================================================
out("\n" + "=" * 70)
out("A) GENERACIÓN DE DATOS REPLICADOS (SINTÉTICOS; solo para medir escalabilidad)")
BENCH_DIR.mkdir(parents=True, exist_ok=True)
spark, _, _ = sesion(3, "tpf-bench-replicas")
from pyspark.sql import functions as F  # noqa: E402

base = spark.read.parquet(str(config.CHARTS_PQ)).select("country", "uri", "position")
n_base = base.count()
out(f"Registros base (x1): {n_base:,}")
for v in [x for x in VOLUMENES if x > 1]:
    t0 = time.perf_counter()
    rep_df = (base.crossJoin(spark.range(v).withColumnRenamed("id", "copia"))
              .withColumn("uri", F.concat(F.col("uri"), F.lit("_"), F.col("copia").cast("string")))
              .drop("copia").repartition(max(8, 8 * v)))
    rep_df.write.mode("overwrite").parquet(ruta_volumen(v))
    out(f"   x{v}: {n_base * v:,} filas -> {ruta_volumen(v)} ({time.perf_counter() - t0:.0f} s)")
spark.stop()
time.sleep(3)


# =========================================================================================
# B) pandas y scikit-learn en subprocesos con límite de memoria
# =========================================================================================
def rss_mb(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def tarea_externa(tarea, ruta, hilos=1):
    env = {**os.environ, "OMP_NUM_THREADS": str(hilos), "OPENBLAS_NUM_THREADS": str(hilos), "MKL_NUM_THREADS": str(hilos)}
    p = subprocess.Popen([sys.executable, "-m", "tpf.bench_tasks", tarea, ruta], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    pico, t0, estado = 0.0, time.time(), "ok"
    while p.poll() is None:
        pico = max(pico, rss_mb(p.pid))
        if pico > LIMITE_GB * 1024:
            p.kill()
            estado = "no_entra_memoria"
            break
        if time.time() - t0 > TIMEOUT_S:
            p.kill()
            estado = "tiempo_excedido"
            break
        time.sleep(0.2)
    salida = p.communicate()[0] or ""
    if estado == "ok":
        linea = next((l for l in salida.splitlines() if l.startswith("RESULTADO_JSON ")), None)
        if linea is None:
            return "error", None, pico, salida[-300:]
        return "ok", json.loads(linea[len("RESULTADO_JSON "):])["segundos"], pico, ""
    return estado, None, pico, ""


out("\n" + "=" * 70)
out("B) PANDAS (W1 y W4) Y SCIKIT-LEARN (W3) EN UN SOLO NODO")
for v in VOLUMENES:
    ruta = ruta_volumen(v)
    carga = "W1" if v == 1 else f"W4 x{v}"
    n_rep = (REPS["w1"] if v == 1 else REPS["w4"]) + 1
    for i in range(n_rep):
        estado, seg, pico, err = tarea_externa("pandas_w1", ruta)
        if i > 0 or estado != "ok":
            registrar(carga, "pandas", v, 1, i, seg, estado, pico)
        out(f"   pandas {carga:<6} rep {i} {'(calentamiento)' if i == 0 else ''}: {estado} {'' if seg is None else f'{seg:.1f} s'} | pico {pico:.0f} MB {err}")
        if estado != "ok":
            break
for hilos in [CORES_PER_WORKER * w for w in WORKERS_CFG]:
    for i in range(REPS["w3"] + 1):
        estado, seg, pico, err = tarea_externa("sklearn_w3", str(config.FINAL_CLEAN_PQ), hilos)
        if i > 0 or estado != "ok":
            registrar("W3", "scikit-learn", 1, hilos, i, seg, estado, pico)
        out(f"   scikit-learn W3 con {hilos} hilos rep {i} {'(calentamiento)' if i == 0 else ''}: {estado} {'' if seg is None else f'{seg:.1f} s'} | pico {pico:.0f} MB {err}")
        if estado != "ok":
            break

# =========================================================================================
# C) Spark con 1, 2 y 3 workers
# =========================================================================================
out("\n" + "=" * 70)
out("C) SPARK CON 1, 2 Y 3 WORKERS")


def medir(fn, carga, volumen, nucleos, n_rep):
    for i in range(n_rep + 1):
        t0 = time.perf_counter()
        fn()
        seg = time.perf_counter() - t0
        if i > 0:
            registrar(carga, "spark", volumen, nucleos, i, seg)
        out(f"   {carga:<6} spark {nucleos} núcleos rep {i} {'(calentamiento)' if i == 0 else ''}: {seg:.1f} s")


for w in WORKERS_CFG:
    spark, nucleos, n_exec = sesion(w, f"tpf-bench-{w}w")
    out(f"\n--- {w} worker(s): {nucleos} núcleos | executors activos: {n_exec}{'' if (LOCAL or n_exec == w) else '  <-- AVISO: no coincide con lo esperado'} ---")
    from pyspark.sql import functions as F  # noqa: E402,F811
    from tpf.modeling import FULL_GROUPS, class_weights, gbt_classifier, pipeline, spec  # noqa: E402

    pos = F.col("position")
    mod = (F.when(pos == 1, 3.0).when(pos == 2, 2.2).when(pos == 3, 1.7).when(pos <= 11, 1.3)
           .when(pos <= 51, 1.0).when(pos <= 101, 0.85).otherwise(0.8))

    def w1(path):
        (spark.read.parquet(path).select("country", "uri", "position").withColumn("s", (201 - pos) * mod)
         .groupBy("country", "uri").agg(F.sum("s").alias("puntaje"), F.count("*").alias("dias"), F.min("position").alias("mejor"))
         .write.format("noop").mode("overwrite").save())

    def w2():
        raw = (spark.read.option("header", True).option("quote", '"').option("escape", '"').csv(str(config.CHARTS_CSV))
               .select(F.col("country"), F.to_date("date", "dd/MM/yyyy").alias("date"),
                       F.col("position").cast("double").cast("int").alias("position"), F.col("uri")))
        ok = (F.col("country").isNotNull() & F.col("date").isNotNull() & F.col("position").between(1, 200)
              & F.col("uri").startswith("https://open.spotify.com/track/"))
        (raw.filter(ok).groupBy("country").agg(F.count("*").alias("filas"), F.countDistinct("date").alias("dias"))
         .write.format("noop").mode("overwrite").save())

    for v in VOLUMENES:
        medir(lambda v=v: w1(ruta_volumen(v)), "W1" if v == 1 else f"W4 x{v}", v, nucleos, REPS["w1"] if v == 1 else REPS["w4"])
    medir(w2, "W2", 1, nucleos, REPS["w2"])

    num, cat = spec(FULL_GROUPS)
    d3 = class_weights(spark.read.parquet(str(config.FINAL_CLEAN_PQ)).withColumn("label", F.col("Top50_dummy"))).cache()
    d3.count()
    medir(lambda: pipeline(num, cat, gbt_classifier()).fit(d3), "W3", 1, nucleos, REPS["w3"])
    d3.unpersist()
    spark.stop()
    time.sleep(3)

# =========================================================================================
# Análisis
# =========================================================================================
runs = pd.DataFrame(rows)
rep.csv(runs.round(4), "corridas.csv")
ok = runs[runs["estado"] == "ok"]
med = (ok.groupby(["carga", "herramienta", "volumen", "nucleos"])["segundos"]
       .agg(mediana="median", minimo="min", maximo="max", n="count").reset_index())

out("\n" + "=" * 70)
out("RESUMEN: ACELERACIÓN Y EFICIENCIA DE SPARK (mediana de las corridas medidas)")
sp = med[med["herramienta"] == "spark"].copy()
filas = []
for carga, g in sp.groupby("carga"):
    base_t = g[g["nucleos"] == CORES_PER_WORKER]["mediana"].iloc[0]
    for _, r in g.sort_values("nucleos").iterrows():
        p = r["nucleos"] // CORES_PER_WORKER
        s = base_t / r["mediana"]
        filas.append(dict(carga=carga, workers=p, nucleos=int(r["nucleos"]), segundos=round(r["mediana"], 2),
                          minimo=round(r["minimo"], 2), maximo=round(r["maximo"], 2), aceleracion=round(s, 2), eficiencia=round(s / p, 2)))
speed = pd.DataFrame(filas)
rep.csv(speed, "resumen_speedup.csv")
show(speed)

out("\nK1) Cargas que escalan bien con 3 workers (aceleración >= 1,8):")
k1 = {}
for carga, g in speed.groupby("carga"):
    r = g[g["workers"] == 3].iloc[0]
    k1[carga] = bool(r["aceleracion"] >= 1.8)
    out(f"   {carga:<7} aceleración {r['aceleracion']:.2f}  eficiencia {r['eficiencia']:.2f}  -> {'SÍ' if k1[carga] else 'NO'}")

out("\n" + "=" * 70)
out("COMPARACIÓN CON UN SOLO NODO (pandas / scikit-learn)")
comp = []
for (carga, vol), g in runs[runs["herramienta"].isin(["pandas", "scikit-learn"])].groupby(["carga", "volumen"]):
    herr = g["herramienta"].iloc[0]
    for nuc, gg in g.groupby("nucleos"):
        okg = gg[gg["estado"] == "ok"]
        estado = "ok" if len(okg) else gg["estado"].iloc[0]
        comp.append(dict(carga=carga, volumen=vol, herramienta=herr, nucleos=nuc, estado=estado,
                         segundos=round(okg["segundos"].median(), 2) if len(okg) else None,
                         pico_memoria_mb=round(gg["pico_memoria_mb"].max(), 0)))
comp = pd.DataFrame(comp)
spark_mejor = sp.sort_values("mediana").groupby(["carga", "volumen"]).first().reset_index()[["carga", "volumen", "mediana", "nucleos"]]
spark_mejor = spark_mejor.rename(columns={"mediana": "spark_mejor_s", "nucleos": "spark_nucleos"})
comp = comp.merge(spark_mejor, on=["carga", "volumen"], how="left")
rep.csv(comp, "comparacion_herramientas.csv")
show(comp)

vmax = max(VOLUMENES)
carga_max = "W1" if vmax == 1 else f"W4 x{vmax}"
fila = comp[(comp["carga"] == carga_max) & (comp["herramienta"] == "pandas")]
k2 = False
if len(fila):
    r = fila.iloc[0]
    k2 = r["estado"] != "ok" or (r["segundos"] is not None and r["spark_mejor_s"] < r["segundos"])
    txt_pandas = "no entra en el límite de memoria" if r["estado"] != "ok" else "%.1f s" % r["segundos"]
    out(f"\nK2) Volumen mayor ({carga_max}): pandas {txt_pandas}; "
        f"Spark (mejor configuración) {r['spark_mejor_s']:.1f} s -> {'SE CUMPLE' if k2 else 'NO SE CUMPLE'}")
w3 = comp[comp["carga"] == "W3"]
for _, r in w3.iterrows():
    sp3 = speed[(speed["carga"] == "W3") & (speed["nucleos"] == r["nucleos"])]
    if len(sp3) and r["segundos"]:
        out(f"    W3 con {int(r['nucleos'])} núcleos: scikit-learn {r['segundos']:.1f} s frente a Spark {sp3['segundos'].iloc[0]:.1f} s "
            f"({sp3['segundos'].iloc[0] / r['segundos']:.1f} veces más lento Spark)")

out("\n" + "=" * 70)
out("VEREDICTO (criterios fijados de antemano)")
out(f"  K1 escalan bien con 3 workers: {[c for c, v in k1.items() if v] or 'ninguna'}; no escalan bien: {[c for c, v in k1.items() if not v] or 'ninguna'}")
out(f"  K2 existe un volumen de cruce a favor de Spark en {carga_max}: {'SÍ' if k2 else 'NO'}")

# ---- Figura: aceleración ----------------------------------------------------------------------
# DESCRIPCIÓN PARA EL INFORME: aceleración de Spark (tiempo con 1 worker dividido por el tiempo con p workers,
# mediana de las corridas) en cada carga de trabajo: agregación del puntaje (W1), lectura y validación del CSV
# (W2), entrenamiento de un GBT (W3) y agregación sobre datos replicados x4 y x8 (W4). La línea punteada es la
# aceleración ideal (lineal). Lectura: cuanto más cerca de la línea ideal, mejor escala la carga al sumar
# workers; las curvas planas indican que el costo de coordinación domina (datos chicos) o que el hardware
# disponible se saturó. Cada worker aporta 2 núcleos.
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for carga, g in speed.groupby("carga"):
    g = g.sort_values("workers")
    ax.plot(g["workers"], g["aceleracion"], marker="o", lw=1.8, color=COLORES.get(carga, "#555"), label=carga)
ax.plot([1, 3], [1, 3], ls="--", color="#7f8c8d", lw=1, label="Ideal")
ax.set_xticks(WORKERS_CFG)
ax.set_xlabel("Número de workers (2 núcleos cada uno)")
ax.set_ylabel("Aceleración (T con 1 worker / T con p workers)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
savefig(fig, "f09_aceleracion.png")

# ---- Figura: tiempos por herramienta -----------------------------------------------------------
# DESCRIPCIÓN PARA EL INFORME: izquierda, tiempo de la agregación del puntaje (W1) según el volumen de datos
# (x1 es el conjunto real; x4 y x8 son réplicas sintéticas) con pandas (un solo núcleo) y con Spark usando 1 y
# 3 workers; el aspa indica que pandas no entró en el límite de memoria. Derecha, tiempo de preprocesamiento y
# entrenamiento de un GBT (W3) con scikit-learn y con Spark para el mismo número de núcleos. Escala logarítmica.
# Lectura: para volúmenes chicos un solo nodo gana, y Spark se vuelve conveniente cuando el volumen crece o
# deja de entrar en memoria.
fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.2), constrained_layout=True)
fmt_s = FuncFormatter(lambda v, _: f"{v:g}")
ax = axs[0]
xs = list(range(len(VOLUMENES)))
for nuc, col, lab in ((CORES_PER_WORKER, "#85b6e0", "Spark, 1 worker"), (CORES_PER_WORKER * 3, "#1f4e79", "Spark, 3 workers")):
    ys = []
    for v in VOLUMENES:
        c = "W1" if v == 1 else f"W4 x{v}"
        r = sp[(sp["carga"] == c) & (sp["nucleos"] == nuc)]
        ys.append(r["mediana"].iloc[0] if len(r) else np.nan)
    ax.plot(xs, ys, marker="o", color=col, label=lab, lw=1.8)
yp = []
for v in VOLUMENES:
    c = "W1" if v == 1 else f"W4 x{v}"
    r = comp[(comp["carga"] == c) & (comp["herramienta"] == "pandas")]
    yp.append(r["segundos"].iloc[0] if len(r) and r["estado"].iloc[0] == "ok" else np.nan)
ax.plot(xs, yp, marker="s", color="#c0392b", label="pandas (1 núcleo)", lw=1.8)
tope = np.nanmax([np.nanmax(yp) if np.isfinite(yp).any() else 0, np.nanmax(sp["mediana"])]) * 1.3
for x, y, v in zip(xs, yp, VOLUMENES):
    if not np.isfinite(y):
        ax.scatter([x], [tope], marker="x", color="#c0392b", s=60, zorder=4, label="pandas: no entra en memoria")
h, l = ax.get_legend_handles_labels()
ux = dict(zip(l, h))
ax.set_xticks(xs, [f"x{v}" for v in VOLUMENES])
ax.set_yscale("log")
ax.yaxis.set_major_formatter(fmt_s)
ax.set_xlabel("Volumen de datos (x1: 9,8 M de filas)")
ax.set_ylabel("Tiempo (s)")
ax.legend(ux.values(), ux.keys(), frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax = axs[1]
cores = [CORES_PER_WORKER * w for w in WORKERS_CFG]
for herr, col, mk in (("spark", "#1f4e79", "o"), ("scikit-learn", "#27ae60", "s")):
    g = med[(med["carga"] == "W3") & (med["herramienta"] == herr)].sort_values("nucleos")
    ax.plot(g["nucleos"], g["mediana"], marker=mk, color=col, lw=1.8, label="Spark" if herr == "spark" else "scikit-learn")
ax.set_xticks(cores)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(fmt_s)
ax.yaxis.set_minor_formatter(fmt_s)
ax.set_xlabel("Núcleos")
ax.set_ylabel("Tiempo (s)")
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
savefig(fig, "f09_tiempos_herramientas.png")

if not CONSERVAR:
    shutil.rmtree(BENCH_DIR, ignore_errors=True)
    out(f"\nDatos replicados eliminados ({BENCH_DIR}); usar --conservar-datos para mantenerlos.")
rep.done()
