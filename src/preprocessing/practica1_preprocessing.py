import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler


# Clase de preprocesamiento de la practica
# Sigo el patron fit/transform para no meter informacion del test en el train
class Practica1Preprocess:
    def __init__(self, variables_path="data/variables_withExperts.xlsx", target_col="loan_status"):
        # Ruta del Excel con las variables, usando las que incluyen expertos
        self.variables_path = variables_path

        # Nombre de la variable objetivo
        self.target_col = target_col

    def fit(self, X, y=None):
        # Copio los datos para no tocar el dataframe original
        datos = X.copy()

        # Si viene la variable objetivo dentro del dataframe, la quito
        if self.target_col in datos.columns:
            datos = datos.drop(columns=[self.target_col])

        # Leo del Excel las variables que se van a usar
        self.variables_excel_ = self._leer_variables(datos.columns)

        # Me quedo solo con las columnas elegidas
        datos = datos[self.variables_excel_].copy()

        # Limpio algunas columnas que vienen como texto
        datos = self._limpiar_columnas(datos)

        # Creo variables nuevas antes de separar numericas y categoricas
        datos = self._crear_features(datos)

        # Guardo el orden de columnas que se aprende en train
        self.columnas_entrada_ = list(datos.columns)

        # Separo columnas numericas y categoricas
        self.columnas_numericas_ = datos.select_dtypes(include=[np.number]).columns.tolist()
        self.columnas_categoricas_ = [c for c in datos.columns if c not in self.columnas_numericas_]

        # Quito columnas totalmente vacias para evitar errores en los imputadores
        self.columnas_numericas_ = [c for c in self.columnas_numericas_ if datos[c].notna().sum() > 0]
        self.columnas_categoricas_ = [c for c in self.columnas_categoricas_ if datos[c].notna().sum() > 0]

        # En numericas uso imputacion por media y RobustScaler
        # Esto es diferente a la clase base, que usaba mediana y QuantileTransformer
        if self.columnas_numericas_:
            self.imputador_numerico_ = SimpleImputer(strategy="mean")
            matriz_num = self.imputador_numerico_.fit_transform(datos[self.columnas_numericas_])

            self.escalador_ = RobustScaler()
            self.escalador_.fit(matriz_num)
        else:
            self.imputador_numerico_ = None
            self.escalador_ = None

        # En categoricas uso imputacion constante y OrdinalEncoder
        # Esto es diferente a OneHotEncoder
        if self.columnas_categoricas_:
            self.imputador_categorico_ = SimpleImputer(strategy="constant", fill_value="Desconocido")
            matriz_cat = self.imputador_categorico_.fit_transform(datos[self.columnas_categoricas_].astype("object"))

            self.codificador_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.codificador_.fit(matriz_cat)
        else:
            self.imputador_categorico_ = None
            self.codificador_ = None

        # Guardo el orden final de salida
        self.columnas_salida_ = self.columnas_numericas_ + self.columnas_categoricas_

        return self

    def transform(self, X):
        # Copio los datos para no modificar el dataframe original
        datos = X.copy()

        # Si aparece el target, lo quito
        if self.target_col in datos.columns:
            datos = datos.drop(columns=[self.target_col])

        # Si falta alguna columna del Excel en test, la creo vacia
        # Asi train y test mantienen la misma estructura
        for columna in self.variables_excel_:
            if columna not in datos.columns:
                datos[columna] = np.nan

        # Mantengo el mismo orden de columnas que en fit
        datos = datos[self.variables_excel_].copy()

        # Aplico la misma limpieza que en train
        datos = self._limpiar_columnas(datos)

        # Creo las mismas variables nuevas que en train
        datos = self._crear_features(datos)

        # Si falta alguna columna generada en fit, la creo vacia
        for columna in self.columnas_entrada_:
            if columna not in datos.columns:
                datos[columna] = np.nan

        # Reordeno las columnas exactamente igual que en fit
        datos = datos[self.columnas_entrada_].copy()

        # Aqui voy guardando las partes numericas y categoricas ya transformadas
        partes = []

        # Transformacion de variables numericas
        if self.columnas_numericas_:
            matriz_num = self.imputador_numerico_.transform(datos[self.columnas_numericas_])
            matriz_num = self.escalador_.transform(matriz_num)

            partes.append(pd.DataFrame(
                matriz_num,
                columns=self.columnas_numericas_,
                index=datos.index
            ))

        # Transformacion de variables categoricas
        if self.columnas_categoricas_:
            matriz_cat = self.imputador_categorico_.transform(datos[self.columnas_categoricas_].astype("object"))
            matriz_cat = self.codificador_.transform(matriz_cat)

            partes.append(pd.DataFrame(
                matriz_cat,
                columns=self.columnas_categoricas_,
                index=datos.index
            ))

        # Uno todas las columnas procesadas
        salida = pd.concat(partes, axis=1)

        # Quito infinitos y posibles nulos residuales
        salida = salida.replace([np.inf, -np.inf], np.nan).fillna(0)

        # Devuelvo siempre las columnas en el mismo orden
        return salida[self.columnas_salida_]

    def fit_transform(self, X, y=None):
        # Metodo comodo para ajustar y transformar seguido
        return self.fit(X, y).transform(X)

    def _leer_variables(self, columnas_disponibles):
        # Leo el Excel de variables y saco las columnas marcadas como posibles predictoras
        try:
            variables = pd.read_excel(self.variables_path)

            # Uso lower para que no falle si cambia alguna mayuscula
            cols = {c.lower(): c for c in variables.columns}

            # Normalmente la columna se llama variable
            col_variable = cols.get("variable", variables.columns[0])

            # Si existe posible_predictora, la uso para filtrar
            col_predictora = cols.get("posible_predictora")

            if col_predictora is not None:
                mascara = variables[col_predictora].astype(str).str.lower().str.strip().isin(
                    ["si", "sí", "yes", "1", "true"]
                )
                lista = variables.loc[mascara, col_variable].dropna().astype(str).tolist()
            else:
                lista = variables[col_variable].dropna().astype(str).tolist()

        except Exception:
            # Si el Excel falla, uso todas las columnas disponibles
            lista = list(columnas_disponibles)

        # Me quedo solo con variables que existan en el dataframe
        columnas = [c for c in lista if c in columnas_disponibles and c != self.target_col]

        # Si por cualquier cosa no queda ninguna, uso todas menos el target
        if len(columnas) == 0:
            columnas = [c for c in columnas_disponibles if c != self.target_col]

        return columnas

    def _limpiar_columnas(self, datos):
        # Limpieza basica de columnas que pueden venir mal formateadas
        datos = datos.copy()

        # Quito el simbolo de porcentaje en variables como int_rate
        for columna in ["int_rate", "revol_util", "sec_app_revol_util"]:
            if columna in datos.columns:
                datos[columna] = datos[columna].astype(str).str.replace("%", "", regex=False)
                datos[columna] = pd.to_numeric(datos[columna], errors="coerce")

        # Paso el plazo del prestamo a meses
        if "term" in datos.columns:
            datos["term_meses"] = datos["term"].astype(str).str.extract(r"(\d+)").astype(float)

        # Paso la antiguedad laboral a numero aproximado de años
        if "emp_length" in datos.columns:
            emp = datos["emp_length"].astype(str).str.lower()
            emp = emp.str.replace("10+ years", "10", regex=False)
            emp = emp.str.replace("< 1 year", "0", regex=False)
            emp = emp.str.extract(r"(\d+)")
            datos["emp_length_num"] = pd.to_numeric(emp[0], errors="coerce")

        # Saco año y mes de algunas fechas antiguas de credito
        for columna in ["earliest_cr_line", "sec_app_earliest_cr_line"]:
            if columna in datos.columns:
                fecha = pd.to_datetime(datos[columna], format="%b-%Y", errors="coerce")
                datos[columna + "_anio"] = fecha.dt.year
                datos[columna + "_mes"] = fecha.dt.month

        # Algunas columnas vienen como object pero casi todo es numerico
        # Si mas del 90% se puede pasar a numero, la convierto
        for columna in datos.columns:
            if datos[columna].dtype == "object":
                posible_num = pd.to_numeric(datos[columna], errors="coerce")
                if posible_num.notna().mean() > 0.9:
                    datos[columna] = posible_num

        # Quito infinitos que puedan salir de conversiones raras
        datos = datos.replace([np.inf, -np.inf], np.nan)

        return datos

    def _crear_features(self, datos):
        # Creo variables nuevas distintas a PolynomialFeatures
        # Son ratios financieros y algunas agregaciones simples
        datos = datos.copy()

        # Media del rango FICO del solicitante principal
        datos["fico_medio"] = self._media_columnas(datos, "fico_range_low", "fico_range_high")

        # Media del rango FICO del segundo solicitante si existe
        datos["sec_app_fico_medio"] = self._media_columnas(
            datos,
            "sec_app_fico_range_low",
            "sec_app_fico_range_high"
        )

        # Ingreso mensual aproximado
        datos["ingreso_mensual"] = self._dividir(datos, "annual_inc", 12)

        # Cuanto pesa la cuota mensual sobre el ingreso mensual
        datos["cuota_sobre_ingreso_mensual"] = self._ratio(datos, "installment", "ingreso_mensual")

        # Proporcion del prestamo sobre el ingreso anual
        datos["prestamo_sobre_ingreso"] = self._ratio(datos, "loan_amnt", "annual_inc")

        # Uso del saldo revolving respecto al limite disponible
        datos["revol_sobre_limite"] = self._ratio(datos, "revol_bal", "total_rev_hi_lim")

        # Deuda total sin hipoteca sobre ingreso anual
        datos["deuda_total_sobre_ingreso"] = self._ratio(datos, "total_bal_ex_mort", "annual_inc")

        # Credito usado sobre credito total
        datos["credito_usado_sobre_total"] = self._ratio(datos, "total_bal_ex_mort", "tot_hi_cred_lim")

        # Limite de tarjetas bancarias sobre ingreso
        datos["limite_bc_sobre_ingreso"] = self._ratio(datos, "total_bc_limit", "annual_inc")

        # Creo un tramo de ingresos para meter una variable de tipo binning
        if "annual_inc" in datos.columns:
            cortes = [-np.inf, 30000, 60000, 100000, np.inf]
            etiquetas = ["bajo", "medio", "alto", "muy_alto"]

            datos["tramo_ingreso"] = pd.cut(
                pd.to_numeric(datos["annual_inc"], errors="coerce"),
                bins=cortes,
                labels=etiquetas
            ).astype("object")

        # Variable sencilla que mezcla endeudamiento y cuota
        if "dti" in datos.columns and "installment" in datos.columns:
            datos["riesgo_cuota_dti"] = (
                pd.to_numeric(datos["dti"], errors="coerce")
                * pd.to_numeric(datos["installment"], errors="coerce")
            )

        # Quito infinitos que puedan aparecer en ratios
        datos = datos.replace([np.inf, -np.inf], np.nan)

        return datos

    def _ratio(self, datos, numerador, denominador):
        # Calcula un ratio evitando dividir entre cero
        if numerador not in datos.columns or denominador not in datos.columns:
            return np.nan

        num = pd.to_numeric(datos[numerador], errors="coerce")
        den = pd.to_numeric(datos[denominador], errors="coerce").replace(0, np.nan)

        return num / den

    def _dividir(self, datos, columna, divisor):
        # Divide una columna entre un valor fijo
        if columna not in datos.columns:
            return np.nan

        return pd.to_numeric(datos[columna], errors="coerce") / divisor

    def _media_columnas(self, datos, col1, col2):
        # Calcula la media entre dos columnas numericas
        if col1 not in datos.columns or col2 not in datos.columns:
            return np.nan

        valores = pd.concat([
            pd.to_numeric(datos[col1], errors="coerce"),
            pd.to_numeric(datos[col2], errors="coerce")
        ], axis=1)

        return valores.mean(axis=1)