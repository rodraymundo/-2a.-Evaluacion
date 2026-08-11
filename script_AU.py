import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. Regresión (beisbol.csv)
# ==========================================
print("Ejecutando 1: Regresión...")
df_b = pd.read_csv('beisbol.csv')
X_b = df_b['bateos'].values.reshape(-1, 1)
y_b = df_b['runs'].values.reshape(-1, 1)
X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X_b, y_b, test_size=0.2, random_state=42)

modelo_ridge = Ridge(alpha=1.0).fit(X_train_b, y_train_b)

plt.figure(figsize=(8, 5))
plt.scatter(X_test_b, y_test_b, color='gray')
plt.plot(X_test_b, modelo_ridge.predict(X_test_b), color='red', linewidth=2)
plt.title('AU - 1. Regresión Ridge (beisbol.csv)')
plt.xlabel('Bateos')
plt.ylabel('Runs')
plt.show() # <-- Cierra la ventana para continuar con el siguiente

# ==========================================
# 2. Clasificación (breast-cancer.csv)
# ==========================================
print("Ejecutando 2: Clasificación...")
df_c = pd.read_csv('breast-cancer.csv')
X_c = df_c.drop(['id', 'diagnosis'], axis=1)
y_c = df_c['diagnosis'].map({'M': 1, 'B': 0})
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_c, y_c, test_size=0.2, random_state=42)

arbol = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train_c, y_train_c)

plt.figure(figsize=(12, 6))
plot_tree(arbol, feature_names=X_c.columns, class_names=['Benigno', 'Maligno'], filled=True)
plt.title("AU - 2. Árbol de Decisión (breast-cancer.csv)")
plt.show() # <-- Cierra la ventana para continuar con el siguiente

# ==========================================
# 3. Agrupación (samsung.csv)
# ==========================================
print("Ejecutando 3: Agrupación (K-Means)...")
df_s = pd.read_csv('samsung.csv')
X_s = df_s[['Close', 'Volume']]
X_scaled_s = StandardScaler().fit_transform(X_s)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_scaled_s)

plt.figure(figsize=(8, 5))
plt.scatter(df_s['Close'], df_s['Volume'], c=kmeans.labels_, cmap='viridis')
plt.title('AU - 3. K-Means Clustering (samsung.csv)')
plt.xlabel('Precio Close')
plt.ylabel('Volume')
plt.show() # <-- Cierra la ventana para continuar con el siguiente

# ==========================================
# 4. Reducción de Dimensionalidad (comprar_alquilar.csv)
# ==========================================
print("Ejecutando 4: PCA...")
df_pca = pd.read_csv('comprar_alquilar.csv')
X_pca = df_pca.drop('comprar', axis=1)

X_scaled_pca = StandardScaler().fit_transform(X_pca)
pca = PCA(n_components=2)
X_reducido = pca.fit_transform(X_scaled_pca)

plt.figure(figsize=(8, 5))
plt.scatter(X_reducido[:, 0], X_reducido[:, 1], color='purple', alpha=0.7)
plt.title('AU - 4. Reducción de Dimensionalidad PCA escalado')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.show() # <-- Fin de la ejecución
print("Ejecución del script AU finalizada con éxito.")