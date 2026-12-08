# Réduire l'énergie de PCGCv2 : `scaling_factor` et post-traitement

Étude de la consommation énergétique du codec de nuages de points **PCGCv2** ([Wang et al., 2021](https://arxiv.org/abs/2011.03799)), puis d'un levier simple pour la réduire : le **`scaling_factor`**, qui sous-échantillonne le nuage avant l'encodage. Ce levier fait baisser l'énergie mais aussi la qualité ; un **post-traitement** (sur-échantillonnage guidé par le plan local) récupère ensuite une grande partie de la qualité perdue.

Les expériences portent sur **12 nuages de points** issus de trois jeux de données de référence (MVUB, 8iVFB, Owlii), aux 7 débits de PCGCv2 (r1 à r7).

<p align="center">
  <img src="docs/images/soldier_s0.25_avant_apres.png" width="760" alt="soldier, scaling_factor = 0.25, original, avant et après reconstruction">
  <br><em>soldier (8iVFB), <code>scaling_factor</code> = 0.25, débit r7 (0,028 bpp). À gauche l'original (1 089 091 points) ; au centre le nuage décodé avant reconstruction (79 161 points, surface réduite à une grille de points espacés) ; à droite après reconstruction (1 089 091 points), D1 +5,42 dB. En bas : zoom sur le visage et le torse.</em>
</p>

---

## Sommaire

- [Résultats clés](#résultats-clés)
- [Démarche](#démarche)
- [Jeux de données](#jeux-de-données)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Reproduire les expériences](#reproduire-les-expériences)
- [Références](#références)

---

## Résultats clés

### 1. Où va l'énergie de PCGCv2 ? (redandblack, 8iVFB)

- **Le CPU compte pour environ un tiers de l'énergie totale.** Encodage + décodage au débit r1 : 94,7 J, dont 30,2 J côté CPU (31,9 %). Sur r1 à r7, cette part varie de 31,5 % à 37,1 % ([tableau](results/energy/gpu_cpu_combined/tables/energie_gpu_cpu_redandblack_r1_r7.csv)).
- **Côté décodeur, le pruning domine l'énergie CPU** : de 85,7 % à 93,3 % de l'énergie CPU des modules du décodeur mesurés, selon le débit ([tableau](results/energy/cpu_wsl/tables/energie_cpu_par_module_r1_r7.csv)).
  > **Qu'est-ce que le pruning ?** Le décodeur de PCGCv2 reconstruit le nuage en **trois niveaux successifs**, du nuage latent (résolution divisée par 8) jusqu'à la pleine résolution, en doublant la résolution à chaque niveau. À chaque niveau, une convolution de sur-échantillonnage génère des voxels candidats, une couche de classification estime pour chacun la probabilité d'être occupé, puis le **pruning** ne garde que les *k* voxels les plus probables (*k* = nombre de points de ce niveau, transmis par l'encodeur) et supprime les autres. Ce tri top-*k* s'exécute en partie sur le CPU.
  >
  > | Module | Niveau de reconstruction | Résolution produite | Part de l'énergie CPU du décodeur (moyenne r1–r7) |
  > |---|---|:---:|:---:|
  > | `dec.08_pruning0` | 1ᵉʳ niveau | 1/4 de la pleine résolution | ≈ 3,5 % |
  > | `dec.13_pruning1` | 2ᵉ niveau | 1/2 de la pleine résolution | ≈ 15,4 % |
  > | `dec.18_pruning2` | 3ᵉ niveau (dernier) | pleine résolution | ≈ 70,9 % |
  >
  > Le dernier niveau coûte le plus cher, car c'est lui qui trie le plus grand nombre de voxels candidats.
- **Côté encodeur, c'est le codage des coordonnées par G-PCC (`tmc3`)** : de 80,8 % (r7) à 95,1 % (r1) de l'énergie CPU des modules de l'encodeur mesurés (tri, codage entropique, `tmc3`).
  > **Qu'est-ce que `tmc3` ?** C'est le codec de référence MPEG G-PCC (TMC13). PCGCv2 l'utilise pour compresser **sans perte** (codage octree) les coordonnées du nuage latent, c'est-à-dire la position des points après les trois réductions de résolution de l'encodeur. Les caractéristiques (*features*) associées à ces points sont, elles, compressées **avec perte** par le codage entropique appris (`torchac`). Au décodage, `tmc3` restitue ces coordonnées à l'identique (`dec.01_tmc3_decode+sort`).
- **Sur GPU**, les blocs IRN du décodeur représentent 55,6 % de l'énergie GPU du décodeur à r1 ([tableau](results/energy/gpu/tables/02_profil_par_groupe_redandblack_r1.csv)).

### 2. `scaling_factor` : moins d'énergie, moins de qualité

Énergie GPU (carte entière, NVML) au débit r7, variation par rapport au nuage dense (`s` = 1), un nuage par jeu de données :

| `s` | MVUB — andrew<br>Δ enc. / Δ déc. / ΔD1 | 8iVFB — redandblack<br>Δ enc. / Δ déc. / ΔD1 | Owlii — basketball_player<br>Δ enc. / Δ déc. / ΔD1 |
|:---:|:---:|:---:|:---:|
| 0.75 | −9,3 % / −35,5 % / −7,07 dB | −15,9 % / −40,6 % / −8,44 dB | −30,0 % / −41,8 % / −10,71 dB |
| 0.5  | −35,6 % / −60,5 % / −9,81 dB | −45,5 % / −69,8 % / −11,24 dB | −63,3 % / −73,8 % / −13,55 dB |
| 0.25 | −49,3 % / −77,6 % / −14,56 dB | −72,4 % / −88,3 % / −16,15 dB | −83,4 % / −91,9 % / −18,36 dB |

Le gain d'énergie grandit avec la taille du nuage (vox9 → vox10 → vox11), mais la perte de qualité est importante dès `s` = 0.75. Sources : `results/scaling_factor/<jeu>/tables/synthese_scaling_*_r7.csv`.

### 3. Le post-traitement récupère une grande partie de la qualité

PSNR D1 et SSIM par projection au débit r7, **moyenne des 4 nuages de chaque jeu** (12 nuages au total), avant → après reconstruction :

| Jeu (dense : D1 / SSIM) | `s` | D1 (dB) avant → après | Écart D1 au dense après | SSIM avant → après |
|---|:---:|:---:|:---:|:---:|
| **MVUB** (66,81 dB / 0,9109) | 0.75 | 59,64 → **64,60** | −2,21 dB | 0,0656 → **0,8693** |
| | 0.5 | 56,88 → **62,27** | −4,54 dB | 0,0451 → **0,8125** |
| | 0.25 | 52,08 → **57,16** | −9,65 dB | 0,0624 → **0,7195** |
| **8iVFB** (75,01 dB / 0,9765) | 0.75 | 65,89 → **71,44** | −3,57 dB | 0,0378 → **0,8943** |
| | 0.5 | 63,07 → **68,85** | −6,17 dB | 0,0257 → **0,7945** |
| | 0.25 | 58,13 → **63,54** | −11,47 dB | 0,0395 → **0,8152** |
| **Owlii** (82,69 dB / 0,9918) | 0.75 | 72,04 → **78,70** | −4,00 dB | 0,0341 → **0,9490** |
| | 0.5 | 69,20 → **76,26** | −6,44 dB | 0,0278 → **0,8520** |
| | 0.25 | 64,35 → **72,09** | −10,61 dB | 0,0437 → **0,8678** |

Le SSIM par projection compare des cartes de profondeur du nuage vu sous 6 angles : il pénalise fortement les trous de la surface décodée (entre 0,03 et 0,07 en moyenne avant reconstruction) et montre clairement leur comblement par le post-traitement.

Part de l'écart au dense récupérée par la reconstruction, (après − avant) / (dense − avant) :

| Jeu | D1 (s = 0.75 / 0.5 / 0.25) | SSIM proj. (s = 0.75 / 0.5 / 0.25) |
|---|:---:|:---:|
| MVUB | 69,3 % / 54,3 % / 34,5 % | 95,1 % / 88,6 % / 77,4 % |
| 8iVFB | 60,8 % / 48,4 % / 32,0 % | 91,2 % / 80,9 % / 82,8 % |
| Owlii | 62,5 % / 52,3 % / 42,2 % | 95,5 % / 85,5 % / 86,9 % |

Sources : `results/postprocessing/<jeu>/tables/avant_apres_moyenne_r7.csv` et `part_ecart_recuperee_r7.csv`.

<p align="center">
  <img src="results/postprocessing/8iVFB/figures/P4_E_part_ecart_recuperee.png" width="720" alt="Part de l'écart au dense récupérée, 8iVFB">
  <br><em>8iVFB : part de l'écart au dense récupérée par la reconstruction, pour chaque métrique et chaque nuage.</em>
</p>

---

## Démarche

```
 ┌──────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
 │ 1. Profil énergétique    │   │ 2. scaling_factor        │   │ 3. Post-traitement v2    │
 │ GPU : NVML (Kaggle)      │──▶│ s = 1 / 0.75 / 0.5 / 0.25│──▶│ sur-échantillonnage      │
 │ CPU : HWiNFO (WSL)       │   │ énergie ↓   qualité ↓    │   │ guidé par plan local     │
 │ module par module        │   │ r1 à r7, 7 répétitions   │   │ qualité ↑ (12 nuages)    │
 └──────────────────────────┘   └──────────────────────────┘   └──────────────────────────┘
```

1. **Profil énergétique.** Chaque module de PCGCv2 (convolutions, blocs IRN, classification, pruning, codage entropique, `tmc3`…) est mesuré séparément. L'énergie GPU vient du compteur NVML sur Kaggle. Kaggle ne donne pas accès à l'énergie CPU : les modules CPU et mixtes ont donc été mesurés à part, sous WSL, avec la puissance « CPU Package » enregistrée par HWiNFO64 sous Windows. → [docs/methodologie_energie.md](docs/methodologie_energie.md)
2. **`scaling_factor`.** Le nuage est réduit (coordonnées × `s`) avant l'encodage, puis remis à l'échelle après le décodage. Moins de points → moins de calcul → moins d'énergie, mais la surface devient une grille trouée. → [docs/scaling_factor.md](docs/scaling_factor.md)
3. **Post-traitement v2.** Chaque voxel décodé provient d'un petit ensemble de voxels originaux possibles. La reconstruction choisit les plus probables selon leur distance au plan local, avec le nombre de points d'origine comme cible. → [docs/post_traitement.md](docs/post_traitement.md)

La qualité est mesurée par le **PSNR D1 / D2** (comme dans l'article PCGCv2) et par trois métriques géométriques complémentaires : **plane-to-plane**, **SSIM par projection** et **MS-SSIM par projection**. → [docs/metriques.md](docs/metriques.md)

---

## Reproductibilité

Origine de chaque tableau et figure de l'article, données brutes disponibles (mesures CPU par répétition dans `raw/cpu_wsl/`), commandes de recalcul et essai rejoué : voir [REPRODUCIBILITE.md](REPRODUCIBILITE.md).

---

## Jeux de données

| Jeu | Nuages | Voxelisation | Résolution PSNR |
|---|---|:---:|:---:|
| **MVUB** (Microsoft Voxelized Upper Bodies) | andrew, david, phil, sarah | vox9 | 512 |
| **8iVFB** (8i Voxelized Full Bodies) | longdress, loot, redandblack, soldier | vox10 | 1024 |
| **Owlii** (Owlii Dynamic Human) | basketball_player, dancer, exercise, model | vox11 | 2048 |

Les nuages ne sont pas inclus dans ce dépôt (licences propres à chaque jeu). Voir [docs/donnees.md](docs/donnees.md).

---

## Organisation du dépôt

```
pcgcv2_reduction_energie/
├── README.md
├── REPRODUCIBILITE.md                           # origine des tableaux de l'article, données brutes, commandes
├── LICENSE
├── requirements.txt
├── notebooks/                                   # notebooks Kaggle exécutés (sorties conservées)
│   ├── 01_energy_profiling_gpu_cpu.ipynb        # profil énergétique GPU + CPU par module
│   ├── 02_scaling_factor_postprocessing_MVUB.ipynb
│   ├── 03_scaling_factor_postprocessing_8iVFB.ipynb
│   └── 04_scaling_factor_postprocessing_Owlii.ipynb
├── src/                                         # scripts (à copier à la racine de PCGCv2)
│   ├── measure_modules.py                       # énergie GPU / temps / mémoire / MACs par module (Kaggle)
│   ├── measure_pcgcv2_cpu_wsl.py                # énergie CPU par module sous WSL + log HWiNFO
│   ├── recover_pcgcv2_energy.py                 # recalcul avec horodatages HWiNFO reconstruits
│   ├── scaling_experiment.py                    # campagne scaling_factor
│   ├── perceptual_metrics.py                    # plane-to-plane, SSIM / MS-SSIM par projection
│   ├── postproc_v2.py                           # post-traitement v2 (CPU et GPU)
│   └── reconstruction_experiment.py             # campagne post-traitement
├── results/                                     # tableaux (CSV), figures (PNG), journaux (TXT)
│   ├── README.md                                # description de chaque fichier
│   ├── energy/{gpu, cpu_wsl, gpu_cpu_combined}/
│   ├── scaling_factor/{MVUB, 8iVFB, Owlii}/
│   └── postprocessing/{MVUB, 8iVFB, Owlii}/
├── raw/cpu_wsl/r1 … r7/                          # mesures CPU brutes (WSL + HWiNFO64), une ligne par répétition
├── reproduce/                                   # recalcul des tableaux CPU, essai rejoué sur Kaggle
├── docs/                                        # méthodologie détaillée
└── tools/                                       # extraction des résultats depuis les notebooks
```

Les notebooks 02 à 04 sont conservés en pleine qualité : leur taille dépasse la limite d'affichage de GitHub. Pour les lire, téléchargez-les (bouton « Download raw file ») et ouvrez-les dans Jupyter ou VS Code ; toutes leurs figures sont aussi dans `results/`.

Chaque notebook se lit de haut en bas : installation, métriques (cellules M), `scaling_factor` (cellules S), post-traitement (cellules P). Les noms des fichiers de `results/` reprennent ces numéros de cellules (par ex. `S4_graphes_01.png`, `P4_<nuage>_A_debit_qualite.png`).

---

## Reproduire les expériences

Les expériences GPU ont tourné sur **Kaggle** (GPU NVIDIA) ; les mesures CPU sous **WSL** (Windows + HWiNFO64). Le détail des commandes est dans [docs/reproduire.md](docs/reproduire.md).

**Environnement (Kaggle) :** Python 3.8, PyTorch 1.13.1 + CUDA 11.6, MinkowskiEngine 0.5.4, torchac, open3d, numpy, scipy, pandas < 2.0, nvidia-ml-py.

```bash
# 1. Récupérer PCGCv2 (code, poids ckpts/, binaires tmc3 et pc_error_d)
git clone https://github.com/NJUVISION/PCGCv2.git
# 2. Copier les scripts de ce dépôt à la racine de PCGCv2
cp src/*.py PCGCv2/
cd PCGCv2
# 3. Campagne scaling_factor (exemple 8iVFB, un nuage)
SCALES=1.0,0.75,0.5,0.25 RATES=r1,r2,r3,r4,r5,r6,r7 SCENES=redandblack_vox10_1550 \
RES=1024 N_REPEAT=7 WINDOW_S=2.0 COOLDOWN_S=20 OUT=out/scaling_8ivfb \
python -u scaling_experiment.py
# 4. Campagne post-traitement (4 nuages 8iVFB)
SCALES=1.0,0.75,0.5,0.25 RATES=r1,r2,r3,r4,r5,r6,r7 \
SCENES=longdress_vox10_1300,loot_vox10_1200,redandblack_vox10_1550,soldier_vox10_0690 \
RES=1024 N_REPEAT=5 WINDOW_S=2.0 COOLDOWN_S=20 N_MODE=transmis OUT=out/reconstruction_8ivfb \
python -u reconstruction_experiment.py
```

Les scripts lisent les nuages et les poids aux emplacements utilisés sur Kaggle (`/tmp/work/...`) : adapter ces chemins ou les variables `SCENES`, `RES` et `OUT` à votre machine.



## Références

- J. Wang, D. Ding, Z. Li, Z. Ma, *Multiscale Point Cloud Geometry Compression*, Data Compression Conference (DCC), 2021. [arXiv:2011.03799](https://arxiv.org/abs/2011.03799) — code officiel : [NJUVISION/PCGCv2](https://github.com/NJUVISION/PCGCv2)
- E. Alexiou, T. Ebrahimi, *Point Cloud Quality Assessment Metric Based on Angular Similarity*, IEEE ICME, 2018 (plane-to-plane).
- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE TIP, 2004 (SSIM).

## Licence

Le code de ce dépôt est distribué sous licence MIT (voir [LICENSE](LICENSE)). PCGCv2, ses poids et les jeux de données restent soumis à leurs propres licences et ne sont pas redistribués ici.
