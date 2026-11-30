"""Reporte de cada etapa: imprime en pantalla y guarda en results/<etapa>/.

Uso:
    rep = Report("05_clasificacion")
    rep.out("texto")                  # consola + results/05_clasificacion/reporte.txt
    rep.show(pandas_df)               # tabla
    rep.csv(pandas_df, "resumen.csv") # results/05_clasificacion/resumen.csv
"""
from pathlib import Path

import pandas as pd

from tpf.config import RESULTS_DIR


class Report:
    def __init__(self, stage: str, filename: str = "reporte.txt"):
        self.dir = Path(RESULTS_DIR) / stage
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename
        self._f = open(self.path, "w", encoding="utf-8")

    def out(self, *args):
        s = " ".join(str(a) for a in args)
        print(s)
        self._f.write(s + "\n")
        self._f.flush()

    def show(self, pdf: pd.DataFrame, **kw):
        self.out(pdf.to_string(index=False, **kw))

    def csv(self, pdf: pd.DataFrame, name: str):
        p = self.dir / name
        pdf.to_csv(p, index=False)
        return p

    def done(self):
        self.out("\nListo. Reporte guardado en:", self.path)
