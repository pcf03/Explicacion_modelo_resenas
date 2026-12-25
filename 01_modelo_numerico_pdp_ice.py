# %%
# 0) IMPORTS
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import mean_absolute_error, mean_squared_error

# semilla para que los resultados sean siempre los mismos
SEED = 0
# carpeta donde guardo las gráficas resultantes
os.makedirs("resultados", exist_ok=True)

# %%
# 1) CARGA DE DATOS
# cargamos las columnas que nos interesan
# deshechamos las columnas Average_score porque tiene parte de la respuesta,
# no queremos que nuestro programa "haga trampas", también deshechamos lat/lng
# porque muchas filas están vacias

COLUMNAS = ["Review_Total_Negative_Word_Counts",
            "Review_Total_Positive_Word_Counts",
            "Total_Number_of_Reviews_Reviewer_Has_Given",
            "Total_Number_of_Reviews",
            "Additional_Number_of_Scoring",
            "days_since_review"]

# queremos predecir la nota
OBJETIVO = "Reviewer_Score"

# leemos los datos
df = pd.read_csv("datasets/Hotel_Reviews.csv", usecols=COLUMNAS + [OBJETIVO])

# days_since_review es texto (0 days, 3 days...), sacamos el numero y lo pasamos a int
df["days_since_review"] = df["days_since_review"].str.extract(r"(\d+)")[0].astype(int)

# ponemos nombres cortos para que las gráficas se lean bien
df = df.rename(columns={"Review_Total_Negative_Word_Counts": "palabras_negativas",
                        "Review_Total_Positive_Word_Counts": "palabras_positivas",
                        "Total_Number_of_Reviews_Reviewer_Has_Given": "reseñas_del_cliente",
                        "Total_Number_of_Reviews": "reseñas_del_hotel",
                        "Additional_Number_of_Scoring": "puntuaciones_sin_texto",
                        "days_since_review": "dias_desde_reseña"})

# comprobamos que no haya nulos -> imprime el numero de nulos de cada columna
print(df.isna().sum())

# %%
# 2) MUESTRA, ENTRADAS Y SALIDA
# cogemos 10mil reseñas (para que probarlo no sea eterno)
df = df.sample(n=10000, random_state=SEED)
# definimos la x (variables) y la y (lo que queremos predecir)
X = df.drop(columns=OBJETIVO)
y = df[OBJETIVO]

# %%
# 3) ENTRENAMIENTO (75 %) Y PRUEBA (25 %)
# dividimos lo que es para entrenar y lo que es para el examen
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)
