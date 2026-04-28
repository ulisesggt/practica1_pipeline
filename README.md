# Practica 1 - Pipeline alternativo

Este repositorio contiene la practica de pipeline end-to-end para deteccion de impago.

## Estructura

```text
practica1_pipeline/
├── data/
│   └── variables_withExperts.xlsx
├── src/
│   ├── preprocessing/
│   │   └── practica1_preprocessing.py
│   └── filtering/
│       └── practica1_filtering.py
├── practica1_notebook.ipynb
├── requirements.txt
└── README.md
```

## Archivos que hay que tener en data

Antes de ejecutar el notebook, la carpeta `data` debe tener:

```text
data/df_train_small.csv
data/df_test_small.csv
data/variables_withExperts.xlsx
```

## Ejecucion

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

En Mac/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Abrir `practica1_notebook.ipynb`, ejecutar todas las celdas y guardar el notebook con las salidas visibles.

## Notas

- El preprocesamiento usa `variables_withExperts.xlsx`.
- La imputacion numerica se hace con `KNNImputer`.
- Las categoricas se codifican con `OrdinalEncoder`.
- Las numericas se escalan con `RobustScaler`.
- El filtrado combina `VarianceThreshold`, `SelectKBest` con informacion mutua y `SelectFromModel` con Random Forest.
- Los modelos comparados son Random Forest, SVM RBF y MLP.
