"""Tareas del benchmark de escalabilidad que se ejecutan FUERA de Spark (pandas y scikit-learn).

Se invocan como subproceso desde la etapa 09, para poder medir su memoria máxima y detenerlas si superan el límite:
    python -m tpf.bench_tasks pandas_w1 <ruta_parquet>
    python -m tpf.bench_tasks sklearn_w3 <ruta_final_clean.parquet>      (usa OMP_NUM_THREADS del entorno)
Imprimen una línea JSON con el tiempo en segundos.
"""
import json
import sys
import time


def pandas_w1(path):
    """Agregación del puntaje por (país, canción) con pandas (un solo núcleo)."""
    import numpy as np
    import pandas as pd

    t0 = time.perf_counter()
    df = pd.read_parquet(path, columns=["country", "uri", "position"])
    pos = df["position"].to_numpy()
    mod = np.select([pos == 1, pos == 2, pos == 3, pos <= 11, pos <= 51, pos <= 101], [3.0, 2.2, 1.7, 1.3, 1.0, 0.85], 0.8)
    df["s"] = (201 - pos) * mod
    res = df.groupby(["country", "uri"]).agg(puntaje=("s", "sum"), dias=("s", "size"), mejor=("position", "min"))
    return {"segundos": time.perf_counter() - t0, "filas_entrada": int(len(df)), "filas_salida": int(len(res))}


def sklearn_w3(path):
    """Preprocesamiento + entrenamiento de un GBT (modelo E5) con scikit-learn; excluye la lectura del archivo."""
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder

    from tpf.modeling import FULL_GROUPS, spec

    num, cat = spec(FULL_GROUPS)
    df = pd.read_parquet(path, columns=num + cat + ["Top50_dummy"])
    y = df["Top50_dummy"].to_numpy()
    w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    t0 = time.perf_counter()
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    X = pre.fit_transform(df[num + cat])
    HistGradientBoostingClassifier(max_iter=30, max_depth=5, learning_rate=0.1, random_state=42).fit(X, y, sample_weight=w)
    return {"segundos": time.perf_counter() - t0, "filas_entrada": int(len(df)), "columnas": int(X.shape[1])}


TAREAS = {"pandas_w1": pandas_w1, "sklearn_w3": sklearn_w3}

if __name__ == "__main__":
    print("RESULTADO_JSON " + json.dumps(TAREAS[sys.argv[1]](sys.argv[2])))
