## 1. Cycle de vie du modèle et impacts sur la performance

Le cycle de vie du réseau de neurones (`model.keras`) est géré automatiquement par le décorateur `@lifespan` de FastMCP (`cycle_de_vie`) et une variable d'état interne (`etat` : `non_pret`, `pret`, `entrainement`) :

- **Démarrage (`non_pret` → `pret`)** : au lancement du serveur MCP, `model.keras` est chargé une seule fois en mémoire vive dans un fil d'exécution séparé (`asyncio.to_thread`). Si le fichier est absent ou illisible, l'état reste `non_pret` sans faire planter le serveur.
- **Exploitation (`pret`)** : chaque appel à `analyser_panneau` réutilise directement l'instance déjà chargée en mémoire.
- **Ré-entraînement (`pret` → `entrainement` → `pret`)** : lors d'un appel à `entrainer_panneau`, `etat` passe immédiatement à `entrainement`. Le serveur attend la fin des éventuelles inférences déjà en cours, puis exécute `model.fit(...)` et `model.save(...)` dans un fil d'exécution séparé (`asyncio.to_thread`). La boucle `asyncio` reste libre : le serveur continue de répondre (ex. ressource `categories`), tandis que toute demande d'inférence est immédiatement refusée tant que `etat != "pret"`.
- **Arrêt (`non_pret`)** : à la fermeture du serveur, les inférences en vol se terminent, la référence au modèle est libérée et `tf.keras.backend.clear_session()` nettoie les ressources TensorFlow.

### Impacts sur la performance
- **Latence d'inférence réduite** : conserver le modèle en mémoire évite de relire le disque et de désérialiser Keras à chaque appel (quelques millisecondes au lieu de plusieurs secondes par image).
- **Coût de démarrage unique** : le chargement de TensorFlow et du modèle n'est payé qu'une seule fois au lancement du serveur.
- **Empreinte mémoire stable** : une seule instance du modèle reste en RAM (~15–20 Mo avec les tenseurs actifs), sans accumulation.
- **Réactivité du serveur** : déporter le calcul TensorFlow (bloquant pour le CPU) dans un thread via `asyncio.to_thread` évite de figer le serveur MCP pendant l'inférence ou l'entraînement.

---

## 2. Sécurité et fiabilité dans un véhicule autonome

Connecter un LLM (probabiliste) à un modèle de vision via MCP dans un contexte critique comporte deux risques majeurs :

### Risque 1 — Accès arbitraire aux fichiers (*Path Traversal* et déni de service)
Un LLM manipulé par injection de prompt ou victime d'une hallucination peut transmettre un chemin arbitraire (`../../Windows/...` ou un fichier système/volumineux), exposant des informations ou saturant la mémoire.

**Mécanismes déterministes d'atténuation :**
1. **Confinement des chemins (*sandboxing*)** : chaque chemin est résolu (`Path.resolve()`) et vérifié avec `is_relative_to(ALLOWED_DIR)` pour bloquer toute sortie du répertoire autorisé.
2. **Liste blanche d'extensions** : seuls les formats d'images attendus (`.ppm`, `.png`, `.jpg`, `.jpeg`, `.bmp`) et les fichiers réguliers sont acceptés.
3. **Messages d'erreur sécuritaires** : aucune trace technique ni chemin interne du serveur n'est retourné au client.

### Risque 2 — Décision critique sur une prédiction peu fiable ou un modèle dégradé
Une image floue, obstruée ou hors distribution peut produire une prédiction erronée à faible confiance (ex. confondre un panneau « Stop » avec une limite de vitesse). De plus, un ré-entraînement non contrôlé sur une image mal étiquetée peut provoquer un *oubli catastrophique* (*catastrophic forgetting*).

**Mécanismes déterministes d'atténuation :**
1. **Seuil de confiance déterministe (`SEUIL_CONFIANCE = 0.80`)** : toute prédiction en dessous de 80 % déclenche un avertissement explicite. En production, un contrôleur déterministe (hors LLM) doit imposer un repli sécuritaire (ralentissement, confirmation sur plusieurs trames, fusion caméra/LIDAR/carte HD).
2. **Validation stricte et verrouillage d'état** : la catégorie est bornée (`0..42`), les époques sont limitées (`1..20`), et l'état `entrainement` empêche toute inférence sur des poids en cours de modification.
3. **Validation avant déploiement (en production)** : tout modèle ré-entraîné doit passer un jeu de test de régression (exactitude minimale sur les classes critiques comme « Stop ») avant de remplacer le modèle actif.
