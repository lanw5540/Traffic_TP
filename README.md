Lancer le projet :  
```bash
uv sync
uv run traffic-tp
```

# Architecture du CNN et analyse de l'entraînement

Architecture choisie:  Le modèle est un réseau de neurones convolutif (CNN) séquentiel prenant en entrée 
des images RGB normalisées de dimension (30, 30, 3) :
1er bloc convolutif : 
Une couche Conv2D avec 32 filtres de taille 3×3 pour extraire les caractéristiques visuelles 
simples, suivie d'une couche MaxPooling2D de taille 2×2 pour réduire la dimension spatiale de moitié.
2e bloc convolutif : 
Une couche Conv2D avec 64 filtres de taille 3×3 pour combiner les motifs en formes plus complexes (cercles, triangles, chiffres, pictogrammes), suivie 
d'une seconde couche MaxPooling2D (2×2).
Couches Denses: 
Une couche Flatten aplatie les cartes de caractéristiques vers une couche cachée Dense de 128 neurones.
Régularisation (Dropout) :
Une couche Dropout(0.5) désactive aléatoirement 50 % des neurones à chaque étape d'entraînement pour éviter que 
le réseau ne mémorise les images par cœur. Eviter l'overfitting.
Sortie : 
Une couche Dense de 43 unités avec activation Softmax (une probabilité par catégorie de panneau), compilée avec 
l'optimiseur adam et la perte categorical_crossentropy.


# Comparaison des courbes et surapprentissage (Overfitting)

![Resultat01](./Result/Result01.png)

Observation : La perte (loss) diminue de façon continue tant sur l'entraînement (2.2772 -> 0.1439) que sur la validation (0.9744 -> 0.0490). 
De même, l'exactitude (accuracy) progresse régulièrement jusqu'à 95,32 % en entraînement et 98,95 % en validation.
Y a-t-il eu du surapprentissage ? Non. Un surapprentissage se traduirait par une val_loss qui remonte (ou stagne) alors que la loss d'entraînement
continue de baisser, avec une accuracy d'entraînement nettement supérieure à celle de validation.
Pourquoi la validation est-elle légèrement meilleure que l'entraînement (98,95 % vs 95,32 %)? 
C'est l'effet direct du Dropout(0.5) : pendant l'entraînement, la moitié des neurones de la couche dense sont éteints, ce qui rend 
la tâche artificiellement plus difficile. Lors de la validation et du test (model.evaluate), le Dropout est désactivé et 100 % des neurones 
participent à la prédiction.

# Impact d'une taille fixe de 30×30 sur l'apprentissage
Dans le jeu de données GTSRB d'origine, les images ont des résolutions variées (d'environ 15×15 à plus de 200×200 pixels). 
Imposer une taille fixe de 30×30 a plusieurs effets :
Nécessité architecturale et rapidité : Les couches denses (Flatten puis Dense) exigent un vecteur d'entrée de taille fixe. 
Une résolution basse de 30×30×3 (2 700 valeurs par image) réduit considérablement le nombre de paramètres, permettant un entraînement 
très rapide (~2 secondes par epoch sur CPU) et limitant le risque de surapprentissage.
Perte de détails fins (sous-échantillonnage) : Lorsqu'une grande image est réduite à 30×30, les petits détails (chiffres à l'intérieur 
des panneaux de limitation de vitesse 30, 50, 60, 80 ou petits textes) deviennent flous et pixellisés, ce qui explique la majorité des ~1 % d'erreurs 
restantes entre panneaux de même forme.
Artéfacts d'interpolation et déformation : Les images initialement plus petites que 30×30 sont agrandies par interpolation, ce qui crée du flou sans ajouter 
d'information. De plus, les images qui ne sont pas parfaitement carrées subissent un léger écrasement horizontal ou vertical lors du redimensionnement.

# Observation avec d'autres tests

Comparaison entre l'optimiseur "adam" et "sgd": 
Adam: ![Adam](./Result/Result01.png)
SGD: ![SGD](./Result/ResultSGD.png)
Premiere observation: "sgd" apprend plus lentement que "adam".
En comparant après 10 epoch, Adam a 11,5 points de validation de plus (98,70 % contre 87,19 %). La perte de validation de SGD 
est environ 9 fois plus haute (0,4833 contre 0,0542).

### Forcer un surapprentissage (overfitting)
```python
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation="relu"),
    tf.keras.layers.Dropout(0.0),

```
![Overfitting](./Result/ResultOverfitting.png)

Entre l'epoch 6 et l'epoch 9, la perte d'entraînement continue de baisser (0.0392 -> 0.0229), alors que la perte de validation remonte (0.0770 -> 0.0905 puis 0.0839).
Sans Dropout (Dense(512)) : val_accuracy = 97.88 % et val_loss = 0.0839, l'erreur sur le test a presque doublé (0.0490 contre 0.0839) alors que le modèle avait pourtant 99,41 % sur l'entraînement.