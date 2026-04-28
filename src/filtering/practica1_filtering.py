import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_classif


# Clase de filtrado de variables de la practica
# Mantengo el patron fit/transform para aprender los filtros solo con train
class Practica1Filtering:
    def __init__(self, max_features=60, random_state=42):
        # Numero maximo de variables que dejo pasar en SelectKBest
        self.max_features = max_features

        # Semilla para que el Random Forest sea reproducible
        self.random_state = random_state

    def fit(self, X, y):
        # Preparo X quitando infinitos y nulos
        datos = self._preparar_X(X)

        # Preparo el target en formato binario
        y_bin = self._preparar_y(y)

        # Guardo las columnas originales para mantener el mismo orden en transform
        self.columnas_entrada_ = datos.columns.tolist()

        # Primer filtro: quito variables con muy poca varianza
        # Es distinto al DropConstantFeatures usado en clase
        self.filtro_varianza_ = VarianceThreshold(threshold=0.01)
        matriz_var = self.filtro_varianza_.fit_transform(datos)

        # Guardo las columnas que sobreviven al filtro de varianza
        self.columnas_varianza_ = datos.columns[self.filtro_varianza_.get_support()].tolist()

        # Si no queda ninguna variable, devuelvo el objeto sin seguir filtrando
        if matriz_var.shape[1] == 0:
            self.columnas_salida_ = []
            self.selector_kbest_ = None
            self.selector_modelo_ = None
            return self

        # Segundo filtro: seleccion estadistica con f_classif
        # Me quedo como maximo con max_features variables
        k = min(self.max_features, matriz_var.shape[1])
        self.selector_kbest_ = SelectKBest(score_func=f_classif, k=k)
        matriz_kbest = self.selector_kbest_.fit_transform(matriz_var, y_bin)

        # Guardo las columnas seleccionadas por SelectKBest
        self.columnas_kbest_ = np.array(self.columnas_varianza_)[
            self.selector_kbest_.get_support()
        ].tolist()

        # Tercer filtro: seleccion basada en importancia de un modelo
        # Uso Random Forest porque capta relaciones no lineales y funciona bien con variables mezcladas
        modelo = RandomForestClassifier(
            n_estimators=100,
            max_depth=7,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1
        )

        # SelectFromModel se queda con variables por encima de la importancia mediana
        self.selector_modelo_ = SelectFromModel(modelo, threshold="median")
        self.selector_modelo_.fit(matriz_kbest, y_bin)

        # Guardo las columnas finales
        self.columnas_salida_ = np.array(self.columnas_kbest_)[
            self.selector_modelo_.get_support()
        ].tolist()

        # Si el selector del modelo se queda sin variables, uso las de SelectKBest
        if len(self.columnas_salida_) == 0:
            self.columnas_salida_ = self.columnas_kbest_
            self.selector_modelo_ = None

        return self

    def transform(self, X):
        # Aplico los filtros ya aprendidos sobre nuevos datos
        datos = self._preparar_X(X)

        # Si falta alguna columna, la creo a cero para mantener la misma estructura
        for columna in self.columnas_entrada_:
            if columna not in datos.columns:
                datos[columna] = 0

        # Reordeno columnas igual que en fit
        datos = datos[self.columnas_entrada_]

        # Si no hay columnas seleccionadas, devuelvo un dataframe vacio con el mismo indice
        if len(getattr(self, "columnas_salida_", [])) == 0:
            return pd.DataFrame(index=datos.index)

        # Aplico filtro de varianza
        matriz_var = self.filtro_varianza_.transform(datos)

        # Aplico SelectKBest
        matriz_kbest = self.selector_kbest_.transform(matriz_var)

        # Aplico SelectFromModel si se ha podido ajustar
        if self.selector_modelo_ is not None:
            matriz_final = self.selector_modelo_.transform(matriz_kbest)
        else:
            matriz_final = matriz_kbest

        # Devuelvo un dataframe con los nombres de columnas finales
        return pd.DataFrame(
            matriz_final,
            columns=self.columnas_salida_,
            index=datos.index
        )

    def fit_transform(self, X, y):
        # Metodo comodo para ajustar y transformar seguido
        return self.fit(X, y).transform(X)

    def _preparar_X(self, X):
        # Limpieza sencilla antes de aplicar los filtros
        datos = X.copy()

        # Cambio infinitos por nulos
        datos = datos.replace([np.inf, -np.inf], np.nan)

        # Los filtros de sklearn no aceptan nulos
        datos = datos.fillna(0)

        return datos

    def _preparar_y(self, y):
        # Paso el target a binario si viene como texto
        serie = pd.Series(y).copy()

        # En esta practica 1 significa impago y 0 significa Fully Paid
        if serie.dtype == "object":
            serie = (serie != "Fully Paid").astype(int)

        return serie.astype(int).values