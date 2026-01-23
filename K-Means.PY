import pandas as pd
# pour quetion 1.5 
import matplotlib.pyplot as plt
# pour question 1.11
from sklearn.preprocessing import StandardScaler
# pour question 1.2
from sklearn.model_selection import train_test_split
<<<<<<< HEAD
# pour question 3.2
from sklearn.cluster import KMeans
=======
# pour question 2.3
from sklearn.cluster import KMeans
# pour question 3.1
from sklearn.metrics import silhouette_score, davies_bouldin_score

>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159



############################ PARTIE 1:  Data Exploration #############################
##### 1
<<<<<<< HEAD
df = pd.read_csv(r"D:\PROJET_IA\heart.csv")
=======
df = pd.read_csv("heart.csv")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
print("Dataset chargé avec succès !")
## Dataset chargé avec succès !
##### 2
print("\n--- Premieres lignes ---")
print(df.head())

#--- Premieres lignes ---
#   age  sex  cp  trestbps  chol  fbs  ...  exang  oldpeak  slope  ca  thal  target
# 0   52    1   0       125   212    0  ...      0      1.0      2   2     3       0  
# 1   53    1   0       140   203    1  ...      1      3.1      0   0     3       0  
# 2   70    1   0       145   174    0  ...      1      2.6      0   0     3       0  
# 3   61    1   0       148   203    0  ...      0      0.0      2   1     3       0  
# 4   62    0   0       138   294    1  ...      0      1.9      1   3     2       0  

#[5 rows x 14 columns] 

print("\n --- forme du dataset ---")
print(f"nombre de lignes : {df.shape[0]}, nombre de colonnes : {df.shape[1]}")

#--- forme du dataset ---
#nombre de lignes : 1025, nombre de colonnes : 14

print("\n ---- colonne et types ---")
print(df.dtypes)

# ---- colonne et types ---
#age           int64
#sex           int64
#cp            int64
#trestbps      int64
#chol          int64
#fbs           int64
#restecg       int64
#thalach       int64
#exang         int64
#oldpeak     float64
#slope         int64
#ca            int64
#thal          int64
#target        int64
#dtype: object

##### 3
df = df.drop(columns=["target"])
<<<<<<< HEAD
print("\n --- colonne target suprimee ---")
=======
print("\n --- colonne target suprimee ")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
#  --- colonne target suprimee ---
#### 4
print("\n ---Statistiques de base --- ")
print(df.describe())

# ---Statistiques de base ---
#               age          sex           cp  ...        slope           ca         
#thal
#count  1025.000000  1025.000000  1025.000000  ...  1025.000000  1025.000000  1025.000000
#mean     54.434146     0.695610     0.942439  ...     1.385366     0.754146     2.323902
#std       9.072290     0.460373     1.029641  ...     0.617755     1.030798     0.620660
#min      29.000000     0.000000     0.000000  ...     0.000000     0.000000     0.000000
#25%      48.000000     0.000000     0.000000  ...     1.000000     0.000000     2.000000
#50%      56.000000     1.000000     1.000000  ...     1.000000     0.000000     2.000000
#75%      61.000000     1.000000     2.000000  ...     2.000000     1.000000     3.000000
#max      77.000000     1.000000     3.000000  ...     2.000000     4.000000     3.000000

#[8 rows x 13 columns]

##### 5
# Histogrammes pour toutes les colonnes numériques
df.hist(figsize=(15,10))
plt.suptitle("Histogrammes des variables", fontsize=16, y=0.97)
plt.tight_layout(pad=2.0, h_pad=2.0, w_pad=2.0)
plt.show()

# Boxplots 
df.plot(kind='box', subplots=True, layout=(5, 3), figsize=(15, 10))
plt.suptitle("boxplots des variables",fontsize=16, y=0.97)
plt.tight_layout(pad=2.0, h_pad=2.0, w_pad=2.0)
plt.show()

#Scatter plot
plt.scatter(df["age"], df["chol"])
plt.xlabel("age")
plt.ylabel("cholesterol")
plt.title("Scatter Plot entre Age et Cholesterol")
plt.show()


##### 6
<<<<<<< HEAD
print("\n --- Valeurs manquantes ---")
=======
print("\n--- Valeurs manquantes ---")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
print(df.isnull().sum())

# --- Valeurs manquantes ---
#age         0
#sex         0
#cp          0
#trestbps    0
#chol        0
#fbs         0
#restecg     0
#thalach     0
#exang       0
#oldpeak     0
#slope       0
#ca          0
#thal        0
#dtype: int64
#supprimer les lignes avec valeurs manquantes 
df = df.dropna()
<<<<<<< HEAD
print("Valeurs manquantes supprimees.")
#Valeurs manquantes supprimees.

# 7 : 
=======
print("\n--- Valeurs manquantes supprimees ")
#Valeurs manquantes supprimees.

# 7 : 
print("\n")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
print(df.columns)
#Index(['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach',
#       'exang', 'oldpeak', 'slope', 'ca', 'thal'],
#      dtype='object')

if "id" in df.columns:
    df = df.drop(columns=["id"])
<<<<<<< HEAD
    print("Colonne ID supprimée.")

# 8 : 
print(f"\n Nombre de doublons : {df.duplicated().sum()}")
# Nombre de doublons : 723
df = df.drop_duplicates()
print("Doublons supprimes.")
=======
    print("\n--- Colonne ID supprimée ")

# 8 : 
print(f"\n--- Nombre de doublons : {df.duplicated().sum()}")
# Nombre de doublons : 723
df = df.drop_duplicates()
print("\n--- Doublons supprimes ")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
# Doublons supprimes.

# 9: Encode categorical variables 
categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

<<<<<<< HEAD
print("Encodage One-Hot terminé.")
=======
print("\n--- Encodage One-Hot terminé ")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
#Encodage One-Hot terminé.

# 10:
X = df.copy()
print(f"\n--- Features sélectionnées pour clustering ---")
print(X.columns.tolist())

#--- Features sélectionnées pour clustering ---
#['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca', 'sex_1', 'cp_1', 'cp_2', 'cp_3', 'fbs_1', 'restecg_1', 'restecg_2', 'exang_1', 'slope_1', 'slope_2', 'thal_1', 'thal_2', 'thal_3']

# 11: Normalize or standardize numerical features 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
<<<<<<< HEAD
print("Données standardisées.")
=======
print("\n--- Données standardisées ")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
#Données standardisées.

########################## partie 2: Model Training ######################
# 1 : Split the dataset into a training set (80%) and a test set(20%)
# X_scaled = données standardisées prêtes pour K-Means
X_train, X_test = train_test_split(X_scaled, test_size=0.2, random_state=42)

<<<<<<< HEAD
print(f"Taille du training set : {X_train.shape}")
print(f"Taille du test set     : {X_test.shape}")
=======
print(f"\n--- Taille du training set : {X_train.shape}")
print(f"--- Taille du test set : {X_test.shape}")
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159
#Taille du training set : (241, 19)
#Taille du test set     : (61, 19)

# 2 : Apply the Elbow Method and choose an appropriate number of clusters k
## Liste pour stocker l'inertie
inertia_values = []

## Tester k de 1 a 10
k_range = range(1, 11 )

for k in k_range:
    Kmeans = KMeans(n_clusters=k, random_state=42)
    Kmeans.fit(X_train)
    inertia_values.append(Kmeans.inertia_)

plt.plot(k_range ,inertia_values, marker='o')
plt.xlabel("Nombre de clusters k")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()


#3 : 
k_optimal = 3
<<<<<<< HEAD
Kmeans = KMeans(n_clusters=k , random_state=42)
Kmeans.fit(X_train)
print(f" Modèle K-Means entraîné avec k={k_optimal}")


=======
Kmeans = KMeans(n_clusters=k_optimal , random_state=42)
Kmeans.fit(X_train)
print(f"\n--- Modèle K-Means entraîné avec k={k_optimal} ")

#4 : Obtenir les labels des clusters pour train et test
train_labels = Kmeans.predict(X_train)
test_labels = Kmeans.predict(X_test)

print("\n--- Labels des clusters (train) :", train_labels[:10])
print("\n--- Labels des clusters (test) :", test_labels[:10])

#5 : Affichage des centres des clusters
cluster_centers = Kmeans.cluster_centers_

print("\n--- Centres des clusters ---")
print(cluster_centers)

#1 : Évaluation du clustering

# Inertia
inertia = Kmeans.inertia_

# Silhouette Score
silhouette = silhouette_score(X_train, train_labels)

# Davies–Bouldin Index
db_index = davies_bouldin_score(X_train, train_labels)

print("\n--- Métriques d'évaluation ---")
print(f"Inertia              : {inertia:.2f}")
print(f"Silhouette Score     : {silhouette:.3f}")
print(f"Davies-Bouldin Index : {db_index:.3f}")

#2 : Comparaison des métriques pour différents k
k_values = range(2, 7)

inertia_list = []
silhouette_list = []
db_list = []

for k in k_values:
    kmeans_temp = KMeans(n_clusters=k, random_state=42)
    labels_temp = kmeans_temp.fit_predict(X_train)

    inertia_list.append(kmeans_temp.inertia_)
    silhouette_list.append(silhouette_score(X_train, labels_temp))
    db_list.append(davies_bouldin_score(X_train, labels_temp))


for i, k in enumerate(k_values):
    print(f"k={k} | Inertia={inertia_list[i]:.2f} | "
          f"Silhouette={silhouette_list[i]:.3f} | "
          f"Davies-Bouldin={db_list[i]:.3f}")


# 5 :
# Visualisation des résultats du clustering

plt.figure(figsize=(8, 6))

# Points de données colorés selon le cluster
plt.scatter(
    X_train[:, 0],      # Age (standardisé)
    X_train[:, 2],      # Cholesterol (standardisé)
    c=train_labels
)

# Centres des clusters
plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 2],
    marker='X',
    s=200
)

plt.xlabel("Age (standardisé)")
plt.ylabel("Cholesterol (standardisé)")
plt.title("Visualisation des clusters K-Means (Age vs Cholesterol)")
plt.show()
>>>>>>> 8578d16dd7a1cf561eb2ae382713ebe09bb04159

