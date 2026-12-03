# Post-traitement v2 : sur-échantillonnage guidé par le plan local

## Pourquoi une v2

La première méthode (A1 : nettoyage, A2 : ajout de points milieux) plafonnait :

- A2 ajoute des points entre voisins sans savoir lesquels existent vraiment : **trop de points** à `s` = 0.5 et 0.25 (985 k et 1,30 M pour 757 k points originaux sur redandblack). Ces points en trop pénalisent D1, et D2 gagne à peine (+0,5 à +1,7 dB).
- Elle **garde les points décodés**, qui restent sur la grille d'espacement 1/`s`, donc décalés jusqu'à 0,5/`s` voxel de la vraie surface.

## Idée

Un voxel décodé `v` (grille réduite) provient des voxels originaux `u` tels que `round(u·s) = v`. Ces candidats forment la *préimage* de `v`. Sans erreur du codec, **le nuage original est entièrement contenu dans les candidats**. La reconstruction devient donc une classification : quels candidats sont occupés ? C'est le même principe que l'upscaling de PCGCv2 (classification binaire + top-k avec le nombre de points).

- **Score** : distance du candidat au plan local, estimé par ACP sur les voxels décodés voisins.
- **Sélection** : le meilleur candidat de chaque voxel décodé (il est forcément occupé), puis les N − |V| meilleurs candidats restants.
- **N**, le nombre de points originaux, est soit **transmis** (32 bits ≈ 4·10⁻⁵ bpp, compté dans le bpp ; mode `N_MODE=transmis`, utilisé ici), soit **estimé** par N ≈ ratio(s)·|V|/s².

## Implémentations (`src/postproc_v2.py`)

| Fonction | Matériel | Voisinage du plan local |
|---|---|---|
| `plane_upsample` | CPU (numpy / scipy) | k plus proches voisins (kd-tree) |
| `plane_upsample_grid` | CPU (numpy) | cube (2r+1)³ par hachage |
| `plane_upsample_grid_torch` | GPU (torch) | même algorithme que `plane_upsample_grid` ; le nuage reste sur le GPU |

Pour les gros nuages (Owlii, jusqu'à environ 6 millions de candidats), les décompositions propres sur GPU sont faites **par blocs d'environ 1 million de matrices 3×3**, car le solveur cuSOLVER refuse les lots trop grands. Le résultat est identique.

## Protocole (`src/reconstruction_experiment.py`)

- `s` = 1 (dense, re-mesuré dans la même campagne), 0.75, 0.5, 0.25 ; débits r1 à r7 ; 5 répétitions pour l'énergie et la latence.
- Hyper-paramètres (`DEFAULT_PARAMS`) choisis sur des scènes de validation 8iVFB (longdress, loot), puis **gardés fixes** pour toutes les autres scènes et pour MVUB et Owlii.
- Contrôle optionnel `CHECK=1` : au premier débit de chaque `s`, la version GPU doit donner le même nuage que la version de référence numpy (IoU ≈ 1).
- Reprise `RESUME=1` (campagnes Owlii longues) : les configurations déjà terminées sont sautées.

## Résultats

- `results/postprocessing/<jeu>/tables/avant_apres_<nuage>_r7.csv` : points, bpp, D1, D2, plane-to-plane, SSIM, MS-SSIM avant / après, écart au dense.
- `avant_apres_moyenne_r7.csv` : moyenne des 4 nuages du jeu.
- `part_ecart_recuperee_r7.csv` : (après − avant) / (dense − avant), en %, pour comparer les métriques malgré leurs unités différentes (100 % = qualité du dense retrouvée).
- Figures : `P4_<nuage>_A` (débit–qualité), `_C` (qualité, énergie et latence selon `s` à r7), `_D` (selon le débit), `P4_E_part_ecart_recuperee.png`, et `P5_<nuage>_s<valeur>_avant_apres.png` (rendus avant / après).
