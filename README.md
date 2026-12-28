# Reducción de Dimensiones basada en Estructura de Datos: Análisis de los Determinantes del Gasto Per Cápita de los Hogares en la Región Puno mediante ENAHO (INEI 2024)

Proyecto académico del curso **Estructura de Datos Avanzadas** — Escuela Profesional de Ingeniería de Sistemas, Universidad Nacional del Altiplano (Puno, Perú).

## Estructura del Proyecto

- `src/config.py`: Rutas, hiperparámetros (`RANDOM_STATE=42`, `N_BINS=5`) y diccionario de las 62 variables predictoras.
- `src/phase1_data.py`: Carga y cruce de `Sumaria-2024.csv` y `Enaho01-2024-100.csv` (Puno, `UBIGEO` `21*`), limpieza, imputación y particiones de presión (`B2C`, `W2C`, `B4C`, `W4C`).
- `src/phase2_nmi.py`: Discretización por cuantiles (`KBinsDiscretizer`) y cálculo de matrices simétricas de Información Mutua Normalizada (IMN).
- `src/phase3_4_mst.py`: Modelado como grafo completo ponderado ($d(u,v) = 1 - \text{IMN}(u,v)$) y extracción de Árboles de Expansión Mínima (MST) mediante el algoritmo de Kruskal.
- `src/phase5_sensitivity.py`: Métricas topológicas (`degree`, `betweenness_centrality`, `closeness_centrality`), análisis de estabilidad y selección de 14 variables estructurales.
- `src/phase6_ml.py`: Validación mediante `DecisionTreeRegressor` y `MLPRegressor` (80/20 train/test) comparando 14 variables seleccionadas frente a las 62 originales.
- `src/main.py`: Orquestador completo de las Fases 1 a 6.
- `figures/`: Gráficos en PNG a 300 DPI.
- `outputs/`: Tablas CSV y resumen JSON con las métricas reales ejecutadas.
- `report/informe_enaho_puno.tex` y `report/informe_enaho_puno.pdf`: Informe académico formal en LaTeX/PDF.

## Ejecución

```bash
pip install -r requirements.txt
python src/main.py
```

Para compilar el informe LaTeX a PDF:

```bash
cd report
pdflatex -interaction=nonstopmode informe_enaho_puno.tex
pdflatex -interaction=nonstopmode informe_enaho_puno.tex
```
