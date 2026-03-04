# 🎬 CinéMatch AI — Système de Recommandation de Films

Un système de recommandation de films basé sur le **filtrage collaboratif** (K-Nearest Neighbors), exposé via une **API REST** (FastAPI) avec une **interface web** interactive.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)

## 📖 Description

Ce projet implémente un moteur de recommandation qui suggère 5 films similaires à partir d'un film donné. L'algorithme analyse les **patterns de notation des utilisateurs** pour identifier des films ayant des profils similaires.

**Dataset** : [MovieLens Small](https://grouplens.org/datasets/movielens/) — 100 836 notes, 9 742 films, 610 utilisateurs.

## 🏗️ Architecture

```
┌──────────────┐     HTTP      ┌──────────────┐     KNN      ┌──────────────┐
│   Frontend   │ ────────────► │   FastAPI     │ ───────────► │  Modèle KNN  │
│  (HTML/JS)   │ ◄──────────── │   (API REST)  │ ◄─────────── │  (sklearn)   │
└──────────────┘    JSON       └──────────────┘   Prédiction  └──────────────┘
```

## 🚀 Démarrage rapide

### Prérequis
- Python 3.9+
- pip

### Installation

```bash
# Cloner le repo
git clone https://github.com/<ton-username>/cinematch-ai.git
cd cinematch-ai

# Installer les dépendances
pip install -r requirements.txt

# Lancer l'API
uvicorn main:app --reload
```

### Utilisation

1. Ouvrir `index.html` dans un navigateur
2. Taper un nom de film (ex: "Toy Story", "Matrix", "Batman")
3. Obtenir 5 recommandations avec leur score de similarité

### API

| Endpoint | Méthode | Description |
|----------|---------|-------------|
| `/` | GET | Status de l'API |
| `/recommend/{movie_name}` | GET | Recommandations pour un film |

**Exemple :**
```bash
curl http://127.0.0.1:8000/recommend/Toy%20Story
```

**Réponse :**
```json
{
  "source_movie": "Toy Story (1995)",
  "recommendations": [
    {"title": "Toy Story 2 (1999)", "distance": 0.32},
    {"title": "Bug's Life, A (1998)", "distance": 0.38},
    ...
  ]
}
```

## 🔬 Approche technique

### Données
- **ratings.csv** : 100 836 notes (userId, movieId, rating, timestamp)
- **movies.csv** : 9 742 films avec genres
- **tags.csv** : 3 683 tags utilisateurs

### Pipeline ML
1. **Nettoyage** : Jointure ratings ↔ movies, suppression des films avec peu de notes
2. **Matrice User-Movie** : Pivot table (films × utilisateurs) avec les notes moyennes
3. **Modèle KNN** : `NearestNeighbors` de scikit-learn avec distance cosinus
4. **Sérialisation** : Export du modèle et de la matrice en `.pkl`

### Stack technique
- **Backend** : FastAPI + Uvicorn
- **ML** : scikit-learn (KNN), pandas, numpy
- **Frontend** : HTML/CSS/JavaScript (vanilla)
- **Données** : MovieLens Small Dataset

## 📁 Structure du projet

```
├── main.py                  # API FastAPI
├── index.html               # Interface web
├── model_knn.pkl            # Modèle KNN entraîné
├── movie_matrix.pkl         # Matrice films-utilisateurs
├── movies.csv               # Dataset films
├── ratings.csv              # Dataset notes
├── tags.csv                 # Dataset tags
├── links.csv                # Liens IMDb/TMDb
├── requirements.txt         # Dépendances Python
├── Dockerfile               # Conteneurisation
└── README.md                # Ce fichier
```

## 🐳 Docker

```bash
docker build -t cinematch-ai .
docker run -p 8000:8000 cinematch-ai
```

## 📊 Améliorations possibles

- [ ] Comparaison KNN vs SVD (Singular Value Decomposition)
- [ ] Intégration des genres et tags (approche hybride)
- [ ] Ajout de métriques d'évaluation (RMSE, Precision@K)
- [ ] Déploiement sur un cloud (Render, Railway)

## 📝 Licence

Dataset MovieLens fourni par [GroupLens Research](https://grouplens.org/).

> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19.
