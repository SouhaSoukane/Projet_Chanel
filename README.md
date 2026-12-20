# Recommandation de produits Chanel

Dans un environnement virtuel Python, ouvrez un terminal à la racine du dossier extrait.

```bash
python -m pip install -r 02_Prototype/requirements.txt
python -m streamlit run 02_Prototype/chanel_streamlit.py
```

Ouvrez l’adresse locale que Streamlit affiche. 


## Vérification
1. Image. Sélectionnez une photo du catalogue et lancez la recherche.
2. Texte. Choisissez Sentence-BERT et saisissez « lunettes de soleil noires ».
3. Image + texte. Choisissez un sac, ajoutez « schwarz » et gardez le poids visuel de 0,6. Vérifiez le classement puis essayez le filtre de prix.
Le moteur utilise les vecteurs enregistrés et calcule les descripteurs des requêtes à la demande.
