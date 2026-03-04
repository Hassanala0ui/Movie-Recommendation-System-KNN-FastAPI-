from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware 
import pickle
import numpy as np

# Initialisation de l'app
app = FastAPI(title="Movie Recommender API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Autorise toutes les origines (pour le dev c'est OK)
    allow_credentials=True,
    allow_methods=["*"],  # Autorise toutes les méthodes (GET, POST, etc.)
    allow_headers=["*"],  # Autorise tous les headers
)
# --- CHARGEMENT DES ARTEFACTS (Au démarrage seulement) ---
print("Chargement du modèle et des données...")
with open('model_knn.pkl', 'rb') as f:
    model_knn = pickle.load(f)

with open('movie_matrix.pkl', 'rb') as f:
    movie_matrix = pickle.load(f)
print("API prête !")

@app.get("/")
def read_root():
    return {"status": "API is running", "endpoints": "/recommend/{movie_name}"}

@app.get("/recommend/{movie_name}")
def get_recommendations(movie_name: str):
    """
    Recommande 5 films basés sur le film d'entrée.
    """
    # 1. Recherche du film (Insensible à la casse pour être sympa avec l'user)
    # On cherche un match partiel (ex: "Lion King" trouve "Lion King, The (1994)")
    matches = movie_matrix.index[movie_matrix.index.str.contains(movie_name, case=False, regex=False)]
    
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Film '{movie_name}' introuvable.")
    
    # On prend le premier match trouvé (le plus pertinent souvent)
    target_movie = matches[0]
    
    # 2. Inférence (Même logique que le notebook)
    try:
        movie_idx = movie_matrix.index.get_loc(target_movie)
        movie_vector = movie_matrix.iloc[movie_idx].values.reshape(1, -1)
        distances, indices = model_knn.kneighbors(movie_vector, n_neighbors=6) # 6 car le 1er est lui-même
        
        recommendations = []
        for i in range(1, len(distances.flatten())):
            recommendations.append({
                "title": movie_matrix.index[indices.flatten()[i]],
                "distance": float(distances.flatten()[i]) # float pour le JSON
            })
            
        return {
            "source_movie": target_movie,
            "recommendations": recommendations
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))