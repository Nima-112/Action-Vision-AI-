# Action Vision AI 
## Détection d'Actions Humaines avec Deep Learning

Ce projet implémente une solution complète de classification d'actions humaines basée sur le dataset **Stanford 40 Actions**, utilisant des architectures de pointe en vision par ordinateur (**ResNet50** et **Vision Transformer**).

---

##  Schéma du Pipeline Global

Le flux de traitement des données, de l'image brute à la décision expliquée, est illustré ci-dessous :

```mermaid
graph TD
    A[Image d'entrée] --> B[Prétraitement]
    B --> C[Redimensionnement 224x224]
    C --> D[Normalisation ImageNet]
    D --> E{Sélection du Modèle}
    E -->|ResNet50| F[CNN Backbone - Gelé]
    E -->|ViT-B/16| G[Transformer Encoder - Gelé]
    F --> H[Layer 4 - Fine-tuné]
    G --> I[Heads - Fine-tuné]
    H --> J[Softmax Layer]
    I --> J[Softmax Layer]
    J --> K[Prédiction Action]
    K --> L[Visualisation Grad-CAM]
```

---

##  Fonctionnalités principales

### 1. Inférence Interactive (Streamlit)
- **Prédiction en temps réel** : Chargez une image et obtenez instantanément l'action détectée parmi 25 catégories.
- **Top-K Probabilités** : Visualisation des meilleures prédictions sous forme de graphique radar ou de barres.
- **Interprétabilité (Grad-CAM)** : Visualisation des zones d'attention du modèle ResNet50 pour comprendre sa prise de décision.

### 2. Analyse de Projet
- **Tableau de bord des performances** : Comparaison des métriques réelles (Accuracy, F1-score) extraites de la phase d'entraînement.
- **Visualisation des données** : Graphiques de distribution des classes du dataset Stanford40 et courbes de perte (Loss) durant l'entraînement.

### 3. Module de Test & Évaluation
- **Évaluation par lots** : Possibilité de pointer vers un dossier local pour évaluer le modèle sur un nouveau jeu de données.
- **Métriques détaillées** : Calcul automatique de l'Accuracy, Précision, Rappel, F1-score et génération d'une matrice de confusion.

---

##  Stack Technique

- **Langage** : Python 3.11+
- **Deep Learning** : PyTorch, Torchvision
- **Interface Web** : Streamlit
- **Visualisation** : Plotly, Matplotlib, Seaborn
- **Traitement d'Image** : OpenCV, PIL
- **Analyse de données** : Pandas, Numpy, Scikit-learn

---

##  Résultats d'Entraînement

| Modèle | Configuration | Accuracy | F1-score |
| :--- | :--- | :--- | :--- |
| **ResNet50** | Fine-tuned (Layer4), Ep=10 | **89.49%** | **89.76%** |
| **ViT-B/16** | Fine-tuned (Heads), Ep=10 | 88.35% | 88.35% |

*Note : L'utilisation de la `Weighted CrossEntropyLoss` a permis de stabiliser l'apprentissage malgré le déséquilibre des classes.*

---

##  Installation et Utilisation

1. **Installer les dépendances** :
   ```bash
   pip install -r requirements.txt
   ```

2. **Lancer l'application** :
   ```bash
   python -m streamlit run app.py
   ```

3. **Utiliser votre modèle** :
   Placez votre fichier d'entraînement sous le nom `best_model.pth` à la racine du projet pour qu'il soit détecté automatiquement.

---

##  Structure du Projet

- `app.py` : Code principal de l'interface Streamlit.
- `model_utils.py` : Fonctions utilitaires (chargement modèle, prétraitement, Grad-CAM).
- `best_model.pth` : Poids du modèle entraîné (ResNet50).
- `requirements.txt` : Liste des bibliothèques nécessaires.
- `detection_vertion_final.ipynb` : Notebook de recherche et d'entraînement initial.
