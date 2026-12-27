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
# desechamos las columnas Average_Score porque tiene parte de la respuesta,
# no queremos que nuestro programa "haga trampas", también desechamos lat/lng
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
# las versiones nuevas de sklearn no dejan hacer PDP con enteros, asi que pasamos todo a decimales
X = X.astype(float)
y = df[OBJETIVO]

# %%
# 3) ENTRENAMIENTO (75 %) Y PRUEBA (25 %)
# dividimos lo que es para entrenar y lo que es para el examen
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# %%
# 4) MODELO BASE Y MODELO DE BOOSTING
# modelo base -> no aprende, calcula la media de las notas de entrenamiento y precdice siempre eso
base = DummyRegressor(strategy="mean").fit(X_train, y_train)
# modelo real -> muchos arboles pequeños donde cada uno corrige lo que esta mal del anterior, aqui es donde aprende
modelo = GradientBoostingRegressor(random_state=SEED).fit(X_train, y_train)  # el modelo real

# evalua un modelo (para no repetir el codigo en todos los modelos)
def evaluar(nombre, m):
    # que las notas vayan del 1 al 10
    pred = np.clip(m.predict(X_test), 1, 10)
    # MAE -> cuantos puntos nos equivocamos de la media
    mae = mean_absolute_error(y_test, pred)
    # RMSE -> otro error, pero este castiga a los errores mas grandes elevandolos al cuadrado
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{nombre}: MAE = {mae:.3f} | RMSE = {rmse:.3f}")

evaluar("Modelo base (media)", base)
evaluar("Gradient Boosting", modelo)

# %%
# 5) PDP DE UNA VARIABLE
# el PDP de una variable es el efecto medio que tiene cada variable sobre la nota predicha
# nos responde a la pregunta "Que pasa si cambio una variable y dejo lo demas como está??"
fig, ejes = plt.subplots(2, 3, figsize=(14, 7))
# calculamos y dibujamos el PDP de cada variable X en su hueco, probamos 30 valores de cada variable
PartialDependenceDisplay.from_estimator(modelo, X_train, features=list(X.columns),
                                        grid_resolution=30, ax=ejes.ravel())
fig.suptitle("PDP: efecto medio de cada variable en la nota predicha")
plt.tight_layout()
plt.savefig("resultados/pdp_una_variable.png", dpi=150)
plt.show()

# %%
# 6) CURVAS ICE
# ICE es lo mismo que PDP pero sin hacer la media, asi vemos si las reseñas se comportan igual.
fig, ax = plt.subplots(figsize=(7, 5))
# solo lo hacemos de 200 reseñas
PartialDependenceDisplay.from_estimator(modelo, X_train, features=["palabras_negativas"],
                                        kind="both", subsample=200, random_state=SEED,
                                        grid_resolution=30, ax=ax)
ax.set_title("ICE y PDP de palabras_negativas")
plt.tight_layout()
plt.savefig("resultados/ice_palabras_negativas.png", dpi=150)
plt.show()

# %%
# 7) PDP DE DOS VARIABLES
#  Combinamos dos variables para ver si se combinan o se afectan entre ellas
fig, ax = plt.subplots(figsize=(7, 5))
# solo 20 puntos porque hay que probar todas las combinaciones
PartialDependenceDisplay.from_estimator(modelo, X_train, features=[("palabras_negativas", "palabras_positivas")],
                                        grid_resolution=20, ax=ax)
ax.set_title("PDP de dos variables: palabras negativas y positivas")
plt.tight_layout()
plt.savefig("resultados/pdp_dos_variables.png", dpi=150)
plt.show()

# %%