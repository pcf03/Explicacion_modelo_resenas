# %%
# ENTREGA 2 - PARTE B: TEXTO Y LIME
# Recuperamos el pipeline TF-IDF + Ridge de la entrega 1 y lo explicamos con LIME
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

nltk.download("stopwords", quiet=True)
SEED = 0
N_MUESTRAS = 5000   # textos perturbados que genera LIME por reseña
N_PALABRAS = 10     # palabras que mostramos en cada explicación
CARPETA = Path("resultados")
CARPETA.mkdir(exist_ok=True)

AZUL, NARANJA = "#2a78d6", "#eb6834"

# %%
# 1) MISMA PREPARACIÓN DE DATOS QUE EN LA ENTREGA 1
df = pd.read_csv("datasets/Hotel_Reviews.csv")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", np.nan).fillna("")
df["Positive_Review"] = df["Positive_Review"].replace("No Positive", np.nan).fillna("")
df["texto"] = df["Negative_Review"] + " " + df["Positive_Review"]
df["texto"] = df["texto"].str.strip().str.lower().replace("", np.nan)
df["rating"] = df["Reviewer_Score"]
df = df.dropna(subset=["texto", "rating"])
df = df.sample(n=10000, random_state=SEED)

X_train, X_test, y_train, y_test = train_test_split(
    df["texto"], df["rating"], test_size=0.25, random_state=SEED
)

# %%
# 2) PIPELINE FINAL DE LA ENTREGA 1: TF-IDF + RIDGE (alpha=1.0)
palabras_vacias = [
    p for p in stopwords.words("english") if p not in {"no", "nor", "not"}
]
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words=palabras_vacias, max_features=1000)),
    ("ridge", Ridge(alpha=1.0, solver="lsqr")),
])
pipeline.fit(X_train, y_train)

pred_test = np.clip(pipeline.predict(X_test), 1, 10)
mse = mean_squared_error(y_test, pred_test)
print("Comprobación con la entrega 1 (test):")
print(f"MAE={mean_absolute_error(y_test, pred_test):.3f}  MSE={mse:.3f}  "
      f"RMSE={np.sqrt(mse):.3f}  R2={r2_score(y_test, pred_test):.3f}")

vectorizador = pipeline.named_steps["tfidf"]
ridge = pipeline.named_steps["ridge"]
vocabulario = vectorizador.get_feature_names_out()
coeficientes = pd.Series(ridge.coef_, index=vocabulario)
nota_media = y_train.mean()
print(f"Término independiente del Ridge: {ridge.intercept_:.3f}  "
      f"| Nota media en train: {nota_media:.3f}")

# %%
# 3) COEFICIENTES DEL RIDGE (explicación GLOBAL del modelo)
ordenados = coeficientes.sort_values()
extremos = pd.concat([ordenados.head(15), ordenados.tail(15)])
print("\n15 coeficientes más negativos:\n", ordenados.head(15).round(2).to_string())
print("\n15 coeficientes más positivos:\n", ordenados.tail(15)[::-1].round(2).to_string())

fig, eje = plt.subplots(figsize=(8, 8))
eje.barh(extremos.index, extremos.values,
         color=np.where(extremos.values > 0, AZUL, NARANJA), height=0.7)
eje.axvline(0, color="#52514e", linewidth=0.8)
eje.set_title("Coeficientes del Ridge: 15 más negativos y 15 más positivos")
eje.set_xlabel("Coeficiente (puntos de nota por unidad de TF-IDF)")
eje.grid(axis="x", alpha=0.25)
eje.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(CARPETA / "coeficientes_ridge.png", dpi=200)
plt.close(fig)

# %%
# 4) ELECCIÓN DE LAS TRES RESEÑAS (del conjunto de test, con una regla fija)
tabla = pd.DataFrame({"texto": X_test, "real": y_test,
                      "pred": pipeline.predict(X_test)})
# Longitud intermedia: se pueden leer enteras y tienen palabras suficientes
tabla = tabla[tabla["texto"].str.split().str.len().between(20, 60)]

# Muy buena: nota real 10 y la predicción más alta sin salirse de la escala
muy_buena = tabla[(tabla["real"] == 10) & (tabla["pred"] <= 10)]["pred"].idxmax()
# Muy mala: nota real <= 4 y la predicción más baja
muy_mala = tabla[tabla["real"] <= 4]["pred"].idxmin()


# Dudosa: predicción intermedia y mucho peso tanto a favor como en contra
def fuerzas_enfrentadas(texto):
    aporte = vectorizador.transform([texto]).toarray()[0] * ridge.coef_
    return min(aporte[aporte > 0].sum(), -aporte[aporte < 0].sum())


candidatas = tabla[tabla["pred"].between(6.5, 7.5)]
dudosa = candidatas["texto"].apply(fuerzas_enfrentadas).idxmax()

elegidas = {"Muy buena": muy_buena, "Muy mala": muy_mala, "Dudosa": dudosa}


# %%
# 5) LIME
# Explicamos la salida del Ridge SIN recortar a [1, 10]: el recorte aplana la
# función en los extremos y no permitiría compararla con los coeficientes
def predecir(textos):
    return pipeline.predict(textos).reshape(-1, 1)


def explicar(texto, semilla=SEED, muestras=N_MUESTRAS):
    """Devuelve los pesos de LIME de todas las palabras y el R2 del modelo local."""
    explicador = LimeTextExplainer(class_names=["nota"], random_state=semilla)
    explicacion = explicador.explain_instance(
        texto, predecir, labels=(0,),
        num_features=len(set(texto.split())) + 50,  # todas las palabras
        num_samples=muestras,
    )
    return pd.Series(dict(explicacion.as_list(label=0))), explicacion.score


def comparar(texto):
    """Junta, para cada palabra de la reseña que el modelo conoce, lo que dicen
    LIME, los coeficientes y lo que pasa de verdad al borrar la palabra."""
    pesos_lime, r2_local = explicar(texto)
    x = vectorizador.transform([texto]).toarray()[0]
    presentes = vocabulario[x > 0]
    nota = pipeline.predict([texto])[0]
    analizador = vectorizador.build_tokenizer()

    filas = []
    for palabra in presentes:
        sin_palabra = " ".join(t for t in analizador(texto) if t != palabra)
        j = vectorizador.vocabulary_[palabra]
        filas.append({
            "palabra": palabra,
            "lime": pesos_lime.get(palabra, 0.0),
            "coeficiente": ridge.coef_[j],
            "tfidf": x[j],
            "aporte": ridge.coef_[j] * x[j],      # coeficiente * TF-IDF
            "borrado": nota - pipeline.predict([sin_palabra])[0],
        })
    filas = pd.DataFrame(filas).set_index("palabra")
    return filas.sort_values("lime", key=np.abs, ascending=False), r2_local, nota


# %%
# 6) EXPLICACIÓN DE LAS TRES RESEÑAS
for nombre, indice in elegidas.items():
    texto = X_test.loc[indice]
    filas, r2_local, nota = comparar(texto)
    top = filas.head(N_PALABRAS)

    print(f"\n{'=' * 70}\nRESEÑA {nombre.upper()} (fila {indice})")
    print(f"Negativo: {df.loc[indice, 'Negative_Review'].strip()}")
    print(f"Positivo: {df.loc[indice, 'Positive_Review'].strip()}")
    print(f"Nota real: {y_test.loc[indice]} | Predicha: {nota:.2f} "
          f"| R2 del modelo local de LIME: {r2_local:.3f}")
    print(top.round(3).to_string())
    print(f"Término independiente + suma de aportes = "
          f"{ridge.intercept_ + filas['aporte'].sum():.2f}")
    filas.to_csv(CARPETA / f"lime_{nombre.lower().replace(' ', '_')}.csv")

    orden = top.iloc[::-1]
    y = np.arange(len(orden))
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for eje, columna, titulo in zip(
        ejes, ["lime", "aporte"],
        ["Peso según LIME", "Aporte en el Ridge (coeficiente × TF-IDF)"]
    ):
        eje.barh(y, orden[columna], height=0.7,
                 color=np.where(orden[columna] > 0, AZUL, NARANJA))
        eje.axvline(0, color="#52514e", linewidth=0.8)
        eje.set_title(titulo, fontsize=11)
        eje.set_xlabel("Puntos de nota")
        eje.grid(axis="x", alpha=0.25)
        eje.spines[["top", "right"]].set_visible(False)
    limite = 1.1 * np.abs(orden[["lime", "aporte"]].to_numpy()).max()
    for eje in ejes:
        eje.set_xlim(-limite, limite)
    ejes[0].set_yticks(y, orden.index)
    fig.suptitle(f"Reseña {nombre.lower()}: nota real {y_test.loc[indice]}, "
                 f"predicha {nota:.2f}  (azul sube la nota, naranja la baja)")
    fig.tight_layout()
    fig.savefig(CARPETA / f"lime_{nombre.lower().replace(' ', '_')}.png", dpi=200)
    plt.close(fig)

# %%
# 7) ¿COINCIDEN LIME Y EL RIDGE? Comprobación en 200 reseñas de test al azar
# (solo reseñas con al menos una palabra del vocabulario)
con_palabras = vectorizador.transform(X_test).getnnz(axis=1) > 0
muestra = X_test[con_palabras].sample(n=200, random_state=SEED)
todas = []
r2_locales = []
for texto in muestra:
    filas, r2_local, _ = comparar(texto)
    todas.append(filas)
    r2_locales.append(r2_local)
todas = pd.concat(todas)

print(f"\n{'=' * 70}\nLIME frente al Ridge en 200 reseñas ({len(todas)} palabras)")
for columna in ["coeficiente", "aporte", "borrado"]:
    r = np.corrcoef(todas["lime"], todas[columna])[0, 1]
    signo = (np.sign(todas["lime"]) == np.sign(todas[columna])).mean()
    print(f"LIME vs {columna:12s} correlación={r:.3f}  mismo signo={signo:.1%}")
grandes = todas[todas["aporte"].abs() > 0.2]
print(f"Mismo signo en palabras con |aporte| > 0.2: "
      f"{(np.sign(grandes['lime']) == np.sign(grandes['aporte'])).mean():.1%}")
print(f"R2 local de LIME: mediana={np.median(r2_locales):.3f}  "
      f"min={np.min(r2_locales):.3f}  max={np.max(r2_locales):.3f}")

fig, ejes = plt.subplots(1, 3, figsize=(13, 4.3))
for eje, columna, titulo in zip(
    ejes, ["coeficiente", "aporte", "borrado"],
    ["Coeficiente del Ridge", "Coeficiente × TF-IDF",
     "Cambio real al borrar la palabra"]
):
    eje.scatter(todas[columna], todas["lime"], s=10, alpha=0.35,
                color=AZUL, edgecolors="none")
    r = np.corrcoef(todas["lime"], todas[columna])[0, 1]
    eje.set_title(f"{titulo}\ncorrelación = {r:.2f}", fontsize=11)
    eje.set_xlabel(titulo)
    eje.axhline(0, color="#52514e", linewidth=0.6)
    eje.axvline(0, color="#52514e", linewidth=0.6)
    eje.grid(alpha=0.25)
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Peso de LIME")
fig.tight_layout()
fig.savefig(CARPETA / "lime_vs_ridge.png", dpi=200)
plt.close(fig)

# %%
# 8) LIMITACIÓN: ESTABILIDAD (LIME usa perturbaciones aleatorias)
print(f"\n{'=' * 70}\nEstabilidad con 10 semillas distintas")
for nombre, indice in elegidas.items():
    texto = X_test.loc[indice]
    conocidas = comparar(texto)[0].index
    for muestras in [100, 500, 5000]:
        pesos = pd.DataFrame([
            explicar(texto, semilla, muestras)[0].reindex(conocidas).fillna(0)
            for semilla in range(10)
        ])
        tops = [set(f.abs().nlargest(5).index) for _, f in pesos.iterrows()]
        fijas = set.intersection(*tops)
        print(f"{nombre:10s} muestras={muestras:5d}  desviación media="
              f"{pesos.std().mean():.3f}  máxima={pesos.std().max():.3f}  "
              f"palabras fijas en el top 5: {len(fijas)}/5")

# %%
# 9) LIMITACIÓN: LIME mira palabras sueltas y no entiende la negación
print(f"\n{'=' * 70}\nPrueba de negación")
for frase in ["good", "not good", "bad", "not bad",
              "nothing to complain about", "nothing"]:
    print(f"{frase!r:30s} -> {pipeline.predict([frase])[0]:.2f}")
print(coeficientes.reindex(["not", "no", "nothing", "good", "bad"]).round(2))
