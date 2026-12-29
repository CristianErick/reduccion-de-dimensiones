# Reducción de dimensiones en el gasto de los hogares de Puno

Proyecto de Estructura de Datos Avanzadas de la Universidad Nacional del Altiplano – Puno.

[Informe en PDF](report/informe_enaho_puno_final.pdf) · [Presentación HTML](presentacion_enaho_puno_dinamica_v2.html) · [Código LaTeX](report/informe_enaho_puno_final.tex)

## Pregunta de investigación

¿Qué información se conserva al reducir 62 predictores a 14 para estimar el gasto mensual por persona? El análisis usa 1,123 hogares de Puno de la ENAHO 2024. Compara dos criterios de selección.

- **Docente.** Ordena las variables por el cambio en sus asociaciones entre los cuartiles extremos del gasto.
- **Estudiante.** Suma las conexiones de cada variable en cuatro árboles de expansión mínima.

Las dos listas coinciden en P101 y P103A. Se comparan las listas por separado, su unión y el conjunto completo mediante un árbol de decisión y una red neuronal.

## Datos y resultados

Los archivos fuente proceden del [portal de Microdatos del INEI](https://proyectos.inei.gob.pe/microdatos/), encuesta ENAHO 2024.

| Módulo | Archivo |
|---|---|
| 01 · Vivienda | [Enaho01-2024-100.csv](966-Modulo01/966-Modulo01/Enaho01-2024-100.csv) |
| 34 · Sumaria | [Sumaria-2024.csv](966-Modulo34/966-Modulo34/Sumaria-2024.csv) |

La carpeta [outputs](outputs/) incluye el [diccionario](outputs/diccionario_variables.csv), las matrices de información mutua, las aristas de los árboles, las selecciones y los [resultados de regresión](outputs/resultados_ml_regresion.csv). Las [17 figuras](figuras/final/) se generan a 300 DPI.

Las listas se seleccionaron con la muestra completa y algunos predictores son proporciones calculadas con el gasto total. Estos límites deben tenerse en cuenta al interpretar las predicciones.

## Ejecución

Desde la raíz del repositorio, con Python 3.13 y un entorno virtual activo, ejecutar

```bash
python -m pip install -r requirements.txt
python src/main.py
```

El programa prepara la base, construye los grafos, selecciona las variables, entrena los modelos y actualiza las figuras. La semilla es 42. Para regenerar únicamente los gráficos desde los CSV incluidos, ejecutar `python src/figuras_final.py`.

## Compilación del informe

El informe se puede compilar directamente con pdfLaTeX y los gráficos incluidos, sin volver a entrenar los modelos.

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error informe_enaho_puno_final.tex
pdflatex -interaction=nonstopmode -halt-on-error informe_enaho_puno_final.tex
cd ..
python src/verificar_final.py
```

La verificación requiere `pdftotext` en el PATH. Comprueba el PDF, las figuras y las cifras de las tablas de regresión, sensibilidad y clasificación. El texto del informe se mantiene en el archivo LaTeX. Para ver la presentación, descargar el HTML y abrirlo en un navegador.
