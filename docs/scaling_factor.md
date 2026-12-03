# `scaling_factor` : premier levier de réduction d'énergie

## Principe

Avant l'encodage, le nuage est **réduit** : coordonnées × `s`, puis arrondi sur la grille, ce qui fusionne les points voisins. Après le décodage, il est **remis à l'échelle** (× 1/`s`), comme le fait déjà `test.py` de PCGCv2. Il reste moins de points à traiter, donc moins de calcul et moins d'énergie. Le prix : la surface décodée devient une grille d'espacement 1/`s`, avec des trous.

| `s` | Rôle |
|---|---|
| 1.0 | référence dense (rien ne change) |
| 0.75 / 0.5 / 0.25 | de moins en moins de points, d'énergie et de qualité |

## Protocole (`src/scaling_experiment.py`)

- Valeurs exécutées **l'une après l'autre**, avec 20 s de refroidissement entre deux valeurs.
- Pour chaque valeur : débits r1 à r7 × **7 répétitions** (+ 1 échauffement non compté).
- Chaque mesure répète l'encodage (ou le décodage) pendant au moins 2 s (`WINDOW_S`), puis divise par le nombre d'appels.
- **Énergie** : GPU, carte entière (NVML). Option `CPU_W=65` : colonne d'*estimation* CPU (65 W supposés × temps, pas une mesure).
- **Qualité** : bpp (rapporté au nombre de points du nuage original), PSNR D1 et D2 (`pc_error`), plus plane-to-plane, SSIM et MS-SSIM par projection ([metriques.md](metriques.md)), calculés en dehors des mesures d'énergie.
- Un nuage par jeu : andrew (MVUB, RES = 512), redandblack (8iVFB, RES = 1024), basketball_player (Owlii, RES = 2048).

## Résultats

- `results/scaling_factor/<jeu>/tables/synthese_scaling_<nuage>_r7.csv` : synthèse au débit r7 (énergie ± σ, variation en %, latence, bpp, qualité).
- `results/scaling_factor/<jeu>/tables/scaling_tous_debits.csv` : les 7 débits × 4 valeurs.
- `results/scaling_factor/<jeu>/figures/S4_graphes_*.png` : débit–qualité, énergie et latence en fonction du bpp, avant / après, compromis qualité–énergie.
- `results/scaling_factor/<jeu>/figures/S5_nuage_apres_scaling.png` : rendu du nuage décodé, avec les cartes d'erreur D1 et de trous.

Au débit r7, l'énergie GPU du décodeur baisse de 35 à 42 % dès `s` = 0.75, et de 78 à 92 % à `s` = 0.25 ; le PSNR D1 perd 7 à 11 dB dès `s` = 0.75 (voir le tableau du [README](../README.md#2-scaling_factor--moins-dénergie-moins-de-qualité)).
