# Segmentación de Clientes de E-Commerce (Aprendizaje No Supervisado)

**Universidad:** Escuela Superior Politécnica de Chimborazo (ESPOCH)  
**Carrera:** Ingeniería de Software — 7mo Semestre  
**Materia:** Base de Conocimiento  
**Estudiante:** Jaime Morales (7498)  
**Fecha:** 18/12/2026  

## Descripción
Proyecto correspondiente a la Tarea Complementaria de Aprendizaje No Supervisado. Se construye y analiza un dataset sintético de comportamiento de clientes de comercio electrónico (`515` registros, `9` variables numéricas y `cliente_id` excluido del modelado) para descubrir segmentos naturales mediante **K-Means** y detectar anomalías con **DBSCAN**, apoyados en reducción de dimensionalidad con **PCA**.

## Estructura del repositorio
```text
├── segmentacion_clientes_ecommerce.ipynb   # Notebook completo ejecutable en Colab/Jupyter
├── clientes_ecommerce.csv                  # Dataset (515 clientes, sin nulos ni duplicados)
├── Imagenes_Resultados
    └── 01_pairplot.png                         # Matriz de dispersión (EDA)
    └── 02_codo_y_silhouette.png                # Curva del codo y Silhouette Score (k=2..12)
    └── 03_heatmap_centroides.png               # Heatmap de centroides en escala original (k=4)
    └── 04_kmeans_pca.png                       # Clusters K-Means proyectados en PCA 2D
    └── 05_dbscan_pca.png                       # Clusters y anomalías DBSCAN en PCA 2D
├── requirements.txt                        # Dependencias del proyecto
└── README.md
```
**Link del Video:** https://drive.google.com/drive/folders/1SZDqNr0m-hOiNfAMO20Y2wxNfUSQzMCo?usp=sharing
