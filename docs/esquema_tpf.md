# Esquema del Trabajo Final – Big Data I

**Título tentativo:** Predicción del éxito de canciones en Spotify con Machine Learning y PySpark: comparación de algoritmos sobre rankings diarios en 35 países (2017–2020)

**Dataset:** [Spotify HUGE database – daily charts over 3 years (Kaggle)](https://www.kaggle.com/datasets/pepepython/spotify-huge-database-daily-charts-over-3-years)

**Eje temático (de los sugeridos en la consigna):** Técnicas de Machine Learning en Big Data: implementación y comparación de algoritmos.

---

## 1. Diagnóstico de viabilidad

| Aspecto | Evaluación |
|---|---|
| Volumen | ✅ La base "Database to Calculate Popularity" tiene **más de 8 millones de registros diarios**, lo que justifica el uso de PySpark. |
| Variedad | ✅ Variables numéricas, categóricas, fechas y texto procesado (tono, emociones y tópicos de letras). |
| Velocidad | ⚠️ Los datos son históricos (1401 días); se argumenta como flujo diario en la Arquitectura Lambda, pero no se procesa en *streaming*. |
| Veracidad | ✅ Tema de discusión: letras faltantes, solo países angloparlantes, ranking dependiente de la plataforma. |
| Valor | ✅ Aplicación en la industria musical: A&R, marketing y recomendación. |
| Herramientas del programa | ✅ PySpark, MLlib, Spark SQL (Unidades II y III). |

### Riesgos y cómo mitigarlos

1. **Originalidad:** los autores del dataset ya lo usaron para una materia de Big Data con una pregunta similar. El trabajo debe diferenciarse con el *pipeline* en PySpark, la comparación de modelos y el análisis de escalabilidad.
2. **Fuga de datos (*data leakage*):** `Popularity`, `Popu_max` y `Top50_dummy` se derivan del ranking, y `Artist_followers` se midió el 5/11/2020 (posterior al éxito). **No deben usarse como predictoras**; se usan solo como variable objetivo o para análisis descriptivo.
3. **Datos faltantes:** las variables de letra (`Syuzhet_norm`, emociones, `LDA_Topic`, `Bayes`) existen solo para países de habla inglesa. Se propone un **modelo A** (solo audio y metadatos, todos los países) y un **modelo B** (audio + letras, países angloparlantes).
4. **Desbalance de clases:** verificar la proporción de `Top50_dummy`; si hay desbalance, usar pesos de clase y métricas robustas (F1, AUC-PR).
5. **Modalidad:** trabajo individual (confirmado). Se omite el número de grupo en la portada.
6. **Nota sobre el diccionario de datos:** la descripción de `Disgust_norm2` dice "fear" (error de redacción del autor); mencionarlo como limitación menor.

---

## 2. Pregunta de investigación e hipótesis

- **Pregunta:** ¿Qué características de audio, de metadatos y de letra permiten predecir que una canción alcance el Top 50 en los rankings de Spotify, y qué algoritmo lo hace mejor en un entorno distribuido?
- **Hipótesis 1:** Las variables de audio por sí solas tienen poder predictivo moderado.
- **Hipótesis 2:** Incorporar variables de letra mejora el desempeño en países angloparlantes.
- **Hipótesis 3:** Existen diferencias significativas entre países (por ejemplo, Argentina frente a USA) en los atributos asociados al éxito.

---

## 3. Estructura del trabajo (según la consigna)

### Portada
Nombre del alumno (trabajo individual), título, fecha y nombre del curso (Big Data I – Maestría en Ciencias de Datos, UCASAL).

### Índice

### A. Introducción
- Problema: el éxito musical en *streaming* como fenómeno de datos masivos.
- Justificación: crecimiento de las plataformas y valor de predecir tendencias.
- **Objetivo general:** comparar algoritmos de ML en PySpark para predecir el éxito de canciones.
- **Objetivos específicos:**
  1. Reconstruir el puntaje de popularidad desde los 8M+ de registros con Spark SQL.
  2. Realizar análisis exploratorio por país y género.
  3. Entrenar y comparar al menos tres algoritmos con MLlib.
  4. Evaluar el impacto de las variables de letra.
  5. Analizar la escalabilidad frente a Pandas.
- Metodología resumida.

### B. Marco Teórico
- Las 5 V del Big Data (Unidad I).
- Infraestructura distribuida, escalabilidad horizontal y vertical, Teorema CAP (Unidad II).
- Arquitectura Lambda y propuesta aplicada al caso: Kafka → capa *batch* con Spark → capa de servicio.
- Ecosistema Hadoop (HDFS, MapReduce, YARN) y Apache Spark (RDD, DataFrame, DAG, evaluación perezosa, MLlib).
- Algoritmos: Regresión Logística, Random Forest, Gradient Boosted Trees; métricas (accuracy, F1, AUC).
- Aplicaciones reales: Spotify, Netflix y finanzas como ejemplos de analítica a gran escala.
- Antecedentes: trabajos sobre predicción de popularidad musical.

### C. Metodología
- **Herramientas:** Python, PySpark, Spark SQL, MLlib, Matplotlib/Seaborn; entorno (Colab, Databricks Community o local).
- **Fuentes de datos:** los dos archivos del dataset.
  - *Database to Calculate Popularity:* más de 8M de registros diarios (posición, fecha, país, canción).
  - *Final Database:* una fila por canción y país, con variables de audio, metadatos, letras y popularidad.
- **Técnicas:** limpieza, tratamiento de nulos, *feature engineering*, codificación de categóricas (`StringIndexer`, `OneHotEncoder`), `VectorAssembler`, validación cruzada.
- **Procedimiento:**
  1. Ingesta en Parquet.
  2. Reconstrucción del puntaje con *window functions* y *joins* (validación contra la columna `Popularity`).
  3. EDA.
  4. Definición de la variable objetivo (`Top50_dummy`).
  5. Partición *train/test*.
  6. Entrenamiento y evaluación.
  7. Medición de tiempos.

### D. Desarrollo y Resultados
- Reconstrucción del puntaje de popularidad y validación.
- EDA: distribución por país y género, evolución temporal, correlaciones entre variables de audio.
- Visualizaciones: *heatmap* de correlaciones, perfil de audio de canciones Top 50 frente al resto, mapa de calor por país.
- Tabla comparativa de modelos (accuracy, F1, AUC, tiempo de entrenamiento).
- Importancia de variables.
- Modelo A frente a modelo B (con letras).
- Comparación Pandas vs PySpark en tiempo de procesamiento.
- Comparación con el trabajo original de los autores del dataset.

### E. Discusión
- Análisis crítico de los resultados.
- Limitaciones: datos 2017–2020, sesgo hacia países angloparlantes en letras, el éxito depende de factores externos (marketing, artista, playlists), tamaño moderado frente a escala industrial.
- Veracidad del dato y calidad de la clasificación de género.
- Futuras líneas: datos actualizados vía API de Spotify, procesamiento en *streaming* con Kafka y Spark Streaming, *deep learning*.
- Implicaciones para la industria musical.

### F. Conclusiones
- Resumen de hallazgos.
- Respuesta a las hipótesis.
- Aporte al campo de Big Data.

### G. Referencias (APA o IEEE)
Incluir la bibliografía obligatoria y ampliatoria del programa, por ejemplo:
- López Murphy, J. J. & Zarza, G. (2017). *La ingeniería del big data: cómo trabajar con datos*. Editorial UOC.
- Zaharia, M. et al. (2012). *Resilient distributed datasets: A fault-tolerant abstraction for in-memory cluster computing*. NSDI.
- Chambers, B. & Zaharia, M. (2018). *Spark: The Definitive Guide*. O'Reilly.
- Rioux, J. (2022). *Data Analysis with Python and PySpark*. O'Reilly.
- Documentación de Apache Spark MLlib y del dataset en Kaggle (con fecha de consulta).

### H. Anexos
- Código PySpark (notebook).
- Diccionario de variables.
- Tablas completas de resultados.

---

## 4. Formato obligatorio

| Requisito | Detalle |
|---|---|
| Extensión | 15–20 páginas, incluyendo portada y anexos |
| Formato | Word o PDF |
| Fuente | Times New Roman 12 |
| Interlineado | 1.5 |
| Citas | APA o IEEE |

---

## 5. Cronograma sugerido

| Etapa | Tareas |
|---|---|
| 1 | Descargar el dataset, verificar tamaño y balance de clases; validar el tema con el docente |
| 2 | Ingesta y reconstrucción del puntaje con Spark SQL |
| 3 | EDA y visualizaciones |
| 4 | Modelado y comparación de algoritmos |
| 5 | Redacción del marco teórico, discusión y conclusiones |
| 6 | Revisión de formato APA/IEEE y entrega |
