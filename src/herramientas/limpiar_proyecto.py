"""
Limpia el proyecto para empezar de cero.

Qué BORRA (solo lo que el pipeline genera):
  - data/processed/*                      datos intermedios en Parquet
  - results/*                             reportes, tablas CSV y logs
  - docs/informe/figuras/f<NN>_*.png      figuras generadas por el pipeline
  - docs/informe/build/*                  PDF y archivos auxiliares de LaTeX generados
  - cachés: __pycache__, .ipynb_checkpoints, spark-warehouse, metastore_db, derby.log

Qué NO TOCA nunca:
  - data/raw/ (CSV originales de Kaggle), el código (src/), los fuentes del informe (docs/informe/*.tex y capitulos/),
    la bibliografía, la bitácora, la consigna y la configuración (.env, docker-compose.yml).

Antes de borrar results/ y las figuras crea un respaldo .zip en data/backups/ (desactivable con --sin-respaldo).
Pide confirmación escrita; se puede omitir con --si.

Uso (dentro del contenedor):
    python src/herramientas/limpiar_proyecto.py --simular              # muestra qué se borraría
    python src/herramientas/limpiar_proyecto.py                        # pide confirmación
    python src/herramientas/limpiar_proyecto.py --si                   # sin preguntar
    python src/herramientas/limpiar_proyecto.py --conservar-resultados # borra solo Parquet y cachés
    python src/herramientas/limpiar_proyecto.py --sin-respaldo

Desde el host:  bash scripts/limpiar.sh   (o:  make limpiar)
"""
import argparse
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from tpf import config  # noqa: E402

PROYECTO = SRC.parent
CONSERVAR = {".gitkeep"}


def tamano(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def humano(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}" if u != "B" else f"{int(n)} B"
        n /= 1024


def hijos(d: Path):
    return [p for p in sorted(d.iterdir()) if p.name not in CONSERVAR] if d.exists() else []


def reunir(conservar_resultados: bool):
    items = {"Datos procesados (Parquet)": hijos(config.DATA_PROCESSED)}
    if not conservar_resultados:
        items["Resultados (reportes, CSV y logs)"] = hijos(config.RESULTS_DIR)
        items["Figuras generadas"] = sorted(config.FIGURAS_DIR.glob("f[0-9][0-9]_*.png")) if config.FIGURAS_DIR.exists() else []
        items["Informe compilado (PDF y auxiliares en build/)"] = hijos(config.FIGURAS_DIR.parent / "build")
    caches = []
    for raiz in (SRC, PROYECTO / "notebooks"):
        if raiz.exists():
            caches += [p for p in raiz.rglob("__pycache__")] + [p for p in raiz.rglob(".ipynb_checkpoints")]
    for base in {Path.cwd(), PROYECTO}:
        caches += [base / n for n in ("spark-warehouse", "metastore_db", "derby.log") if (base / n).exists()]
    items["Cachés y temporales"] = sorted(set(caches))
    return items


def respaldar(items) -> Path | None:
    objetivos = items.get("Resultados (reportes, CSV y logs)", []) + items.get("Figuras generadas", [])
    if not objetivos:
        return None
    config.BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    destino = config.BACKUPS_DIR / f"respaldo_{datetime.now():%Y%m%d_%H%M%S}.zip"
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for base, etiqueta in ((config.RESULTS_DIR, "results"), (config.FIGURAS_DIR, "figuras")):
            for p in objetivos:
                if base in p.parents or p == base:
                    arc = Path(etiqueta) / p.relative_to(base)
                    if p.is_dir():
                        for f in p.rglob("*"):
                            if f.is_file():
                                z.write(f, Path(etiqueta) / f.relative_to(base))
                    else:
                        z.write(p, arc)
    return destino


def main():
    ap = argparse.ArgumentParser(description="Limpia el proyecto para empezar de cero (no toca data/raw ni el código).")
    ap.add_argument("--simular", action="store_true", help="solo muestra qué se borraría")
    ap.add_argument("--si", action="store_true", help="no pedir confirmación")
    ap.add_argument("--conservar-resultados", action="store_true", help="borra solo Parquet y cachés; conserva results/ y figuras")
    ap.add_argument("--sin-respaldo", action="store_true", help="no crear el .zip de respaldo de results/ y figuras")
    a = ap.parse_args()

    items = reunir(a.conservar_resultados)
    total, hay = 0, False
    print("=" * 70)
    print("LIMPIEZA DEL PROYECTO" + (" (simulación)" if a.simular else ""))
    print("=" * 70)
    for cat, ps in items.items():
        if not ps:
            print(f"- {cat}: nada para borrar")
            continue
        hay = True
        sz = sum(tamano(p) for p in ps)
        total += sz
        print(f"- {cat}: {len(ps)} elemento(s), {humano(sz)}")
        for p in ps[:6]:
            print(f"    {p}")
        if len(ps) > 6:
            print(f"    ... y {len(ps) - 6} más")
    print(f"\nProtegidos (no se tocan): {config.DATA_RAW}, src/, capítulos del informe, configuración.")
    if not hay:
        print("\nNo hay nada para limpiar: el proyecto ya está en estado inicial.")
        return
    print(f"Espacio a liberar: {humano(total)}")
    if a.simular:
        return

    if not a.si:
        if not sys.stdin.isatty():
            sys.exit("Sin terminal interactiva: agregá --si para confirmar.")
        if input("\nEscribí SI para continuar: ").strip() != "SI":
            sys.exit("Cancelado: no se borró nada.")

    if not a.sin_respaldo and not a.conservar_resultados:
        z = respaldar(items)
        if z:
            print(f"\nRespaldo creado: {z} ({humano(z.stat().st_size)})")

    borrados = 0
    for ps in items.values():
        for p in ps:
            if not p.exists():
                continue
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
            borrados += 1
    for d in (config.DATA_PROCESSED, config.RESULTS_DIR, config.FIGURAS_DIR, config.FIGURAS_DIR.parent / "build"):
        if d.exists():
            (d / ".gitkeep").touch()
    print(f"\nListo: {borrados} elemento(s) borrados, {humano(total)} liberados.")
    print("Para empezar de cero:  make todo   (o:  bash scripts/ejecutar_todo.sh)")


if __name__ == "__main__":
    main()
