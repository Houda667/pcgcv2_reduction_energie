# Méthodologie de mesure de l'énergie

PCGCv2 mélange des modules exécutés sur **GPU** (convolutions creuses MinkowskiEngine, blocs IRN, classification), sur **CPU** (codage G-PCC des coordonnées `tmc3`, codage entropique `torchac`) et des modules **mixtes** (tri, construction des `SparseTensor`, pruning top-k qui passe par le CPU). Aucun capteur unique ne couvre les deux : l'énergie GPU et l'énergie CPU ont été mesurées séparément.

## 1. Énergie GPU (Kaggle) — `src/measure_modules.py`

- **Capteur** : compteur d'énergie NVML (`nvmlDeviceGetTotalEnergyConsumption`) de la carte GPU entière.
- **Fenêtre de mesure** : le capteur est lent, donc chaque module est répété jusqu'à environ 1 s de mesure (entre 3 et 400 appels), puis l'énergie est divisée par le nombre d'appels. Une fenêtre de moins de 0,5 s est jugée peu fiable (`window_ok = False`) : les petits modules de l'encodeur (down + latent) sont alors regroupés.
- **Répétitions** : 7 répétitions par module ; intervalles de confiance à 95 % (Student).
- **Deux méthodes, pour se valider l'une l'autre** :
  1. *modules isolés* : chaque module est exécuté seul sur une copie neuve de son entrée (`fresh()`, cartes de voisinage reconstruites à froid) ;
  2. *pipeline réel avec sondes* : des sondes (hooks) mesurent les mêmes modules pendant un vrai `coder.encode` / `coder.decode`.
  Au décodeur, la somme des modules isolés vaut 108 % du total mesuré, contre 99 % (+ 1 % résiduel) dans le pipeline réel. L'écart d'environ 9 % vient du coût de reconstruction à froid des cartes de voisinage, et non d'une énergie supplémentaire du codec (voir `results/energy/gpu/tables/06_*` à `08_*`).
- **Limite** : RAPL n'est pas disponible sur Kaggle, donc l'énergie CPU n'y est pas mesurée.

## 2. Énergie CPU (WSL + HWiNFO64) — `src/measure_pcgcv2_cpu_wsl.py`

Le modèle s'exécute dans **WSL**, qui n'a pas accès au capteur de puissance du processeur. Deux programmes tournent donc en parallèle :

1. **Sous Windows, HWiNFO64** enregistre régulièrement la puissance **CPU Package Power [W]** dans un fichier CSV, avec l'heure de chaque mesure (format RFC 3339, période de 500 ms, ou 100 ms pour les lots de pruning, plus courts).
2. **Dans WSL, le script Python** exécute PCGCv2 sur CPU et mesure chaque bloc. Il enregistre l'heure de début et de fin de chaque fenêtre de mesure.
3. **Une fois les mesures terminées**, on arrête l'enregistrement HWiNFO. Le mode `--report` relit le CSV, récupère les mesures de puissance enregistrées entre le début et la fin de chaque bloc, et estime l'énergie (E = ∫ P dt).

Exemple : le script indique qu'un bloc a tourné de 21:24:04 à 21:24:10 ; on récupère dans le CSV HWiNFO les mesures de puissance de cet intervalle, puis on les intègre.

### Détails qui rendent la mesure fiable

- **Alignement des horloges WSL / Windows** : au début et à la fin de la campagne, le script interroge l'horloge UTC de Windows (via `powershell.exe`) 7 fois et garde l'échange le plus rapide. L'incertitude (demi aller-retour + 20 ms) sert de marge ; la campagne est rejetée si les deux horloges ont dérivé l'une par rapport à l'autre.
- **Intégration** : la puissance de chaque intervalle HWiNFO est multipliée par la durée de recouvrement avec la fenêtre du bloc. Une fenêtre doit contenir au moins **4 intervalles complets** ; sinon elle n'a pas d'estimation d'énergie.
- **Fenêtres d'environ 6 s** pour la plupart des modules, avec un nombre d'appels calibré (par exemple 1 680 à 1 961 appels pour le tri, 2 appels pour `dec.18_pruning2`).
- **Pruning** : chaque appel a besoin de sa propre carte de coordonnées, donc la taille des lots est limitée par la RAM de WSL. Un contrôle préalable vérifie qu'un lot réel couvre assez d'intervalles du log avant de lancer les répétitions.
- **Répétitions** : 5 par module, dans un ordre aléatoire ; IC à 95 % (Student).
- **Fusion de deux sessions** (`--merge-with`) : les modules de pruning ont été remesurés dans une seconde session (log à 100 ms) ; ils remplacent les lignes correspondantes de la première.

### Horodatages reconstruits — `src/recover_pcgcv2_energy.py`

Les logs HWiNFO présentaient des ruptures d'horodatage : des fractions de seconde semblaient avoir perdu leurs zéros de tête. Le script de récupération complète ces fractions à 5 chiffres (hypothèse « fraction terminant par 03 »), ce qui supprime toutes les ruptures (par exemple 324 → 0 et 7 → 0 pour r1) et redonne une période médiane cohérente (0,109 s et 0,501 s). Cette hypothèse **n'a pas été vérifiée de façon indépendante** : les valeurs CPU sont provisoires. Les logs et les mesures d'origine ne sont pas modifiés ; la reconstruction et les empreintes SHA-256 des logs sont tracées dans les fichiers produits.

## 3. Combinaison GPU + CPU

Le tableau `results/energy/gpu_cpu_combined/` additionne, pour chaque débit :
énergie GPU des modules GPU + énergie GPU des modules mixtes + énergie CPU des modules mixtes + énergie CPU des modules CPU.

Les deux parties viennent de machines différentes (GPU Kaggle, CPU du PC local) : le total est une **estimation** du coût d'un appel complet, pas une mesure sur une seule machine.
