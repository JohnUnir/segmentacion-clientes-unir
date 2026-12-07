"""Actividad 1 - Segmentación de clientes (k-means + PCA).

Uso:  python segmentacion_clientes.py
      (con marketing_campaign.csv en la misma carpeta)

Genera gráficos en ./imagenes y tablas en ./resultados.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

os.chdir(os.path.dirname(os.path.abspath(__file__)))
RUTA_CSV = os.environ.get("RUTA_CSV", "marketing_campaign.csv")
SEMILLA = 42          # semilla fija: los resultados se pueden reproducir
K = 4                 # justificación: ver resultados/metricas_k.csv y README
EDAD_MAX = 90         # supuesto: por encima se trata como poco plausible
INGRESO_ERROR = 600000  # supuesto: por encima (p. ej. 666666) se trata como probable error
AZUL, CLARO, GRIS, ROJO = "#0097CD", "#E6F4F8", "#333333", "#C0392B"
VARIABLES = ["Age", "Income_model", "Children", "Total_Spent", "Total_Purchases",
             "NumDealsPurchases", "NumWebVisitsMonth", "Recency", "Tenure_Days",
             "Campaigns_Accepted"]
os.makedirs("imagenes", exist_ok=True)
os.makedirs("resultados", exist_ok=True)
log = {}

# 1. CARGA Y REVISIÓN ---------------------------------------------------------
df = pd.read_csv(RUTA_CSV, sep="\t")
log["clientes"] = len(df)

# 2. DUPLICADOS ----------------------------------------------------------------
# Criterio adoptado: duplicado = mismo ID registrado dos veces.
# Filas iguales salvo el ID no permiten demostrarlo: se conservan.
log["ids_repetidos"] = int(df.ID.duplicated().sum())
log["filas_iguales_salvo_id"] = int(df.drop(columns="ID").duplicated().sum())
df = df.drop_duplicates(subset="ID")
df = df.drop(columns=["Z_CostContact", "Z_Revenue"])   # columnas constantes
df["Marital_Status"] = df.Marital_Status.replace(
    {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"})

# 3. VARIABLES NUEVAS ----------------------------------------------------------
df["Dt_Customer"] = pd.to_datetime(df.Dt_Customer, format="%d-%m-%Y")
df["Age"] = (2014 - df.Year_Birth).astype(float)        # los datos llegan a 2014
df["Children"] = df.Kidhome + df.Teenhome
df["Total_Spent"] = df[[c for c in df if c.startswith("Mnt")]].sum(axis=1)
df["Total_Purchases"] = df[["NumWebPurchases", "NumCatalogPurchases",
                            "NumStorePurchases"]].sum(axis=1)
df["Tenure_Days"] = (df.Dt_Customer.max() - df.Dt_Customer).dt.days
df["Campaigns_Accepted"] = df[[f"AcceptedCmp{i}" for i in range(1, 6)]].sum(axis=1)

# 4. NULOS Y ATÍPICOS (no se elimina ningún cliente) ---------------------------
q1, q3 = df.Income.quantile([.25, .75])
limite = q3 + 1.5 * (q3 - q1)
log["ingresos_nulos"] = int(df.Income.isna().sum())
log["ingresos_poco_plausibles"] = int((df.Income > INGRESO_ERROR).sum())
log["edades_poco_plausibles"] = int((df.Age > EDAD_MAX).sum())
log["limite_iqr_ingreso"] = round(float(limite))
log["ingresos_altos_conservados"] = int(((df.Income > limite) & (df.Income < INGRESO_ERROR)).sum())

# Gráfico de atípicos, con el límite que se usa en cada variable
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
for a, serie, lim, titulo in [
        (ax[0], df.Income / 1000, limite / 1000, "Ingreso anual (miles)"),
        (ax[1], df.Age, EDAD_MAX, "Edad (años)")]:
    a.boxplot(serie.dropna(), orientation="horizontal", patch_artist=True,
              boxprops=dict(facecolor=CLARO, color=AZUL), medianprops=dict(color=GRIS),
              flierprops=dict(markeredgecolor=AZUL, markersize=4))
    a.axvline(lim, color=ROJO, linestyle="--", linewidth=1.2)
    a.set_title(f"{titulo}\nlímite = {lim:.0f}", fontsize=10, color=GRIS)
    a.set_yticks([])
    a.tick_params(labelsize=8)
plt.tight_layout()
plt.savefig("imagenes/atipicos.png", dpi=200)
plt.close()

# Valores poco plausibles (supuesto) -> se tratan como nulos y se imputan
df.loc[df.Income > INGRESO_ERROR, "Income"] = np.nan
df.loc[df.Age > EDAD_MAX, "Age"] = np.nan
df["Income"] = df.Income.fillna(df.groupby("Education").Income.transform("median"))
df["Age"] = df.Age.fillna(df.Age.median())
# Los ingresos altos se consideran plausibles: se conservan, pero para calcular
# distancias se recortan al límite IQR para reducir su peso en los centroides.
df["Income_model"] = df.Income.clip(upper=limite)


# 5. ESTANDARIZACIÓN -----------------------------------------------------------
def preparar(datos):
    X = datos[VARIABLES].copy()
    X["Total_Spent"] = np.log1p(X.Total_Spent)          # cola larga
    return StandardScaler().fit_transform(X)            # media 0, desviación 1


def kmeans(X, k, semilla=SEMILLA):
    return KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(X)


Xs = preparar(df)

# 6. ELECCIÓN DE K -------------------------------------------------------------
filas = []
for k in range(2, 9):
    m = kmeans(Xs, k)
    tam = sorted(np.bincount(m.labels_), reverse=True)
    filas.append({"k": k, "inercia": round(m.inertia_),
                  "silueta": round(silhouette_score(Xs, m.labels_), 3),
                  "davies_bouldin": round(davies_bouldin_score(Xs, m.labels_), 2),
                  "tamanos": " / ".join(str(t) for t in tam)})
metricas = pd.DataFrame(filas)
metricas.to_csv("resultados/metricas_k.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(9, 2.5))
for a, col, titulo in [(ax[0], "inercia", "Inercia (codo)"),
                       (ax[1], "silueta", "Silueta (mayor es mejor)"),
                       (ax[2], "davies_bouldin", "Davies-Bouldin (menor es mejor)")]:
    a.plot(metricas.k, metricas[col], "o-", color=AZUL)
    a.axvline(K, color=ROJO, linestyle="--", linewidth=1)
    a.set_title(titulo, fontsize=9, color=GRIS)
    a.set_xlabel("k", fontsize=8)
    a.tick_params(labelsize=7)
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig("imagenes/eleccion_k.png", dpi=200)
plt.close()

# 7. MODELO FINAL (segmentos ordenados de mayor a menor gasto medio) -----------
etiquetas = kmeans(Xs, K).labels_
orden = df.Total_Spent.groupby(etiquetas).mean().sort_values(ascending=False).index
df["Segmento"] = pd.Series(etiquetas, index=df.index).map(
    {viejo: nuevo for nuevo, viejo in enumerate(orden, start=1)})
log["k"] = K

# 8. ESTABILIDAD: ¿cambian los segmentos con otras decisiones? -----------------
# Índice de Rand ajustado: 1 = misma agrupación.
base = df.Segmento.values
pruebas = []
for s in (0, 7, 123):
    pruebas.append({"prueba": f"semilla {s}",
                    "rand_ajustado": adjusted_rand_score(base, kmeans(Xs, K, s).labels_)})
sin_dup = df[~df.drop(columns=["ID", "Segmento"]).duplicated()]
pruebas.append({"prueba": "sin registros con atributos iguales salvo el ID",
                "rand_ajustado": adjusted_rand_score(
                    sin_dup.Segmento, kmeans(preparar(sin_dup), K).labels_)})
pd.DataFrame(pruebas).round(3).to_csv("resultados/estabilidad.csv", index=False)

# 9. PCA -----------------------------------------------------------------------
pca = PCA(n_components=2, random_state=SEMILLA)
Z = pca.fit_transform(Xs)
log["varianza_pca"] = [round(float(v), 3) for v in pca.explained_variance_ratio_]
pd.DataFrame(pca.components_.T, index=VARIABLES, columns=["PC1", "PC2"]).round(2).to_csv(
    "resultados/cargas_pca.csv")
colores = [AZUL, "#59A14F", "#F28E2B", "#B07AA1", "#E15759", "#76B7B2"]
fig, ax = plt.subplots(figsize=(4.8, 3.5))
for i, seg in enumerate(range(1, K + 1)):
    m = df.Segmento.values == seg
    ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=.6, color=colores[i], label=f"Segmento {seg}")
v1, v2 = pca.explained_variance_ratio_
ax.set_xlabel(f"PC1 ({v1:.0%})", fontsize=9)
ax.set_ylabel(f"PC2 ({v2:.0%})", fontsize=9)
ax.legend(fontsize=7, markerscale=2)
ax.tick_params(labelsize=8)
ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig("imagenes/pca_segmentos.png", dpi=200)
plt.close()

# 10. PERFILES -----------------------------------------------------------------
perfil = df.groupby("Segmento").agg(
    Clientes=("ID", "count"), Edad=("Age", "mean"), Ingreso=("Income", "mean"),
    Hijos=("Children", "mean"), Gasto=("Total_Spent", "mean"),
    Compras=("Total_Purchases", "mean"), Compras_oferta=("NumDealsPurchases", "mean"),
    Web=("NumWebPurchases", "mean"), Catalogo=("NumCatalogPurchases", "mean"),
    Tienda=("NumStorePurchases", "mean"), Visitas_web=("NumWebVisitsMonth", "mean"),
    Recencia=("Recency", "mean"), Antiguedad_dias=("Tenure_Days", "mean"),
    Campanas_aceptadas=("Campaigns_Accepted", "mean"),
    Respuesta_ultima=("Response", "mean"), Vino=("MntWines", "mean"),
    Carne=("MntMeatProducts", "mean")).round(2)
perfil["Pct_clientes"] = (perfil.Clientes / len(df) * 100).round(1)
perfil["Pct_gasto"] = (df.groupby("Segmento").Total_Spent.sum()
                       / df.Total_Spent.sum() * 100).round(1)
perfil.to_csv("resultados/perfil_segmentos.csv")
df.drop(columns="Income_model").to_csv("resultados/clientes_segmentados.csv", index=False)
with open("resultados/log.json", "w", encoding="utf-8") as f:
    json.dump(log, f, indent=1)

# 11. COMPARACIÓN CON K=2 -------------------------------------------------------
# Mismos indicadores con dos grupos (A = mayor gasto) y a qué grupo va cada
# segmento de k=4.
dos = kmeans(Xs, 2).labels_
mayor = df.Total_Spent.groupby(dos).mean().idxmax()
df2 = df.assign(Grupo_k2=np.where(dos == mayor, "A", "B"))
comp = df2.groupby("Grupo_k2").agg(
    Clientes=("ID", "count"), Ingreso=("Income", "mean"), Gasto=("Total_Spent", "mean"),
    Compras=("Total_Purchases", "mean"), Compras_oferta=("NumDealsPurchases", "mean"),
    Visitas_web=("NumWebVisitsMonth", "mean"), Respuesta_ultima=("Response", "mean")).round(2)
cruce = pd.crosstab(df2.Grupo_k2, df2.Segmento).add_prefix("de_segmento_")
comp = comp.join(cruce)
comp.to_csv("resultados/comparacion_k2.csv")

print(json.dumps(log, indent=1))
print(metricas.to_string(index=False))
print(pd.DataFrame(pruebas).round(3).to_string(index=False))
print(perfil.T.to_string())
print(comp.T.to_string())
