import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

# 1. Создание синтетического датасета клиентских характеристик
#    (например, две характеристики: возраст и доход)
X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=1.5,
                       random_state=42, n_features=2)

# 2. Масштабирование признаков (важно для K‑Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Кластеризация методом K‑Means, k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
clusters = kmeans.fit_predict(X_scaled)

# 4. Расчёт коэффициента силуэта
sil_score = silhouette_score(X_scaled, clusters)
print(f'Коэффициент силуэта (Silhouette Score): {sil_score:.4f}')

# (Опционально) Визуализация результата
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', alpha=0.7)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=200, marker='X', c='red', edgecolors='black', label='Центроиды')
plt.title('K-Means кластеризация (k=3)')
plt.legend()
plt.show()