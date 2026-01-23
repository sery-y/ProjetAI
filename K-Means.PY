import pandas as pd
# pour quetion 1.5 
import matplotlib.pyplot as plt
# pour question 1.11
from sklearn.preprocessing import StandardScaler
# pour question 1.2
from sklearn.model_selection import train_test_split
# pour question 2.3
from sklearn.cluster import KMeans
# pour question 3.1
from sklearn.metrics import silhouette_score, davies_bouldin_score




#################################################################### PARTIE 1:  Data Exploration ##########################################################################
# 1:  load dataset into my code using Pandas
df = pd.read_csv("heart.csv")
print("Dataset chargé avec succès !")


# 2: Display : 
print("\n--- Premieres lignes ---")
print(df.head())

print("\n --- forme du dataset ---")
print(f"nombre de lignes : {df.shape[0]}, nombre de colonnes : {df.shape[1]}")

print("\n ---- colonne et types ---")
print(df.dtypes)


# 3: Remove the target column
df = df.drop(columns=["target"])
print("\n --- colonne target suprimee ")


# 4: Compute basic statistics
print("\n ---Statistiques de base --- ")
print(df.describe())


# 5: Analyze feature distributions and visualize them using: 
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


# 6: Identify missing values and remove them if found
print("\n--- Valeurs manquantes ---")
print(df.isnull().sum())

#supprimer les lignes avec valeurs manquantes 
df = df.dropna()
print("\n--- Valeurs manquantes supprimees ")


# 7: Remove irrelevant columns
print("\n")
print(df.columns)

if "id" in df.columns:
    df = df.drop(columns=["id"])
    print("\n--- Colonne ID supprimée ")


# 8: Check for duplicates and remove them
print(f"\n--- Nombre de doublons : {df.duplicated().sum()}")

df = df.drop_duplicates()
print("\n--- Doublons supprimes ")


# 9: Encode categorical variables 
categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\n--- Encodage One-Hot terminé ")


# 10: Select the features to be used for clustering
X = df.copy()
print(f"\n--- Features sélectionnées pour clustering ---")
print(X.columns.tolist())


# 11: Normalize or standardize numerical features 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\n--- Données standardisées ")


#################################################################### partie 2: Model Training ######################################################################################

# 1 : Split the dataset into a training set (80%) and a test set(20%)
# X_scaled = données standardisées prêtes pour K-Means
X_train, X_test = train_test_split(X_scaled, test_size=0.2, random_state=42)

print(f"\n--- Taille du training set : {X_train.shape}")
print(f"--- Taille du test set : {X_test.shape}")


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


#3 : Import the K-Means algorithm from sklearn and train it using the training set. 
k_optimal = 3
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


#################################################################### partie 3: Evaluation ######################################################################################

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


# 4 :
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