import pandas as pd

############################ PARTIE 1:  Data Exploration #############################
##### 1
df = pd.read_csv(r"D:\PROJET_IA\heart.csv")
print("Dataset chargé avec succès !")

##### 2
print("\n--- Premieres lignes ---")
print(df.head())
