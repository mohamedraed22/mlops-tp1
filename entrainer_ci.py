
# ==========================================
# 1. Importer les bibliothèques
# ==========================================
import shutil
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 2. Lire et préparer les données
# ==========================================
df = pd.read_csv("churn_data.csv")

# Transformer la colonne abonnement en colonnes numériques (0 et 1)
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)

# Définir la variable cible
y = df["churn"]

# ==========================================
# 3. Entraîner le modèle
# ==========================================
modele = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

modele.fit(X, y)

# ==========================================
# 4. Supprimer l'ancien dossier model
# ==========================================
shutil.rmtree("model", ignore_errors=True)

# ==========================================
# 5. Sauvegarder le modèle avec MLflow
# ==========================================
mlflow.sklearn.save_model(
    modele,
    "model",
    serialization_format="cloudpickle"
)

# ==========================================
# 6. Afficher le résultat
# ==========================================
print("Modèle entraîné et écrit dans le dossier model/")
