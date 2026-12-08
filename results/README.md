# Résultats

Les fichiers de ce dossier ont été **extraits des sorties des notebooks exécutés** sur Kaggle (tableaux affichés → CSV, figures → PNG, journaux → TXT). Les fichiers de `/kaggle/working/` n'ont pas été conservés après la fin des sessions ; les valeurs ci-dessous sont donc exactement celles affichées dans les notebooks.

Exception : `energy/cpu_wsl/tables/energie_cpu_par_module_r1_r7*.csv` a été transcrit depuis la sortie terminal des rapports WSL (`--report --merge-with`, horodatages reconstruits). La transcription a été contrôlée : pour chaque débit et chaque côté, les sommes d'énergie concordent à 0,0005 J près avec le tableau `gpu_cpu_combined/` du notebook.

> **Limite.** Seuls les tableaux *affichés* sont disponibles pour les mesures GPU : les fichiers bruts GPU par répétition (`pcgcv2_modules_raw.csv`, `pcgcv2_pipeline_raw.csv`, `scaling_raw.csv`, `reco_raw.csv`) n'ont pas été conservés. Les mesures **CPU** brutes par répétition sont, elles, dans `raw/cpu_wsl/`. Voir [../REPRODUCIBILITE.md](../REPRODUCIBILITE.md).

## `energy/` — profil énergétique de PCGCv2 (notebook `01`)

| Dossier | Contenu |
|---|---|
| `gpu/tables/00_test_officiel_pcgcv2.csv` | sortie du `test.py` officiel (redandblack, r1 à r7) |
| `gpu/tables/01` à `03` | énergie GPU par module, par groupe de modules, totaux par scène |
| `gpu/tables/04`, `05` | MACs théoriques contre énergie mesurée ; contrôle des FLOPs contre le papier |
| `gpu/tables/06` à `11` | validation : modules isolés contre pipeline réel, mémoire GPU, puissance au repos, environnement |
| `cpu_wsl/tables/energie_cpu_par_module_r1_r7.csv` | énergie CPU (package) des 9 modules CPU / mixtes, mesurée sous WSL avec HWiNFO, redandblack, r1 à r7 (moyenne ± IC95 sur 5 répétitions) |
| `cpu_wsl/tables/energie_cpu_par_module_r1_r7_resume.csv` | même énergie (J par appel), un module par ligne, un débit par colonne |
| `cpu_wsl/tables/energie_cpu_wsl_redandblack_r1.csv`, `figures/` | tableau et figure r1 tels qu'affichés dans le notebook (cellule 14) |
| `gpu_cpu_combined/` | énergie GPU + CPU combinée, r1 à r7 |
| `gpu/logs/` | journaux du test officiel, de la mesure par module et de la validation |

## `scaling_factor/<jeu>/` — réduction d'énergie par `scaling_factor` (notebooks `02`–`04`)

Valeurs testées : `s = 1` (dense), `0.75`, `0.5`, `0.25` ; débits r1 à r7 ; 7 répétitions. La campagne porte sur **un nuage par jeu** : `andrew` (MVUB), `redandblack` (8iVFB), `basketball_player` (Owlii).

| Fichier | Contenu |
|---|---|
| `tables/synthese_scaling_<nuage>_r7.csv` | énergie enc./déc. (± σ), latence, bpp, PSNR D1/D2, plane-to-plane, SSIM / MS-SSIM de projection, au débit r7 |
| `tables/scaling_tous_debits.csv` | même mesures pour les 7 débits × 4 valeurs de `s` |
| `figures/S4_graphes_*.png` | courbes débit–qualité, énergie et latence en fonction du débit |
| `figures/S5_nuage_apres_scaling.png` | rendu du nuage décodé, cartes d'erreur D1 et de trous |
| `logs/` | journal de la campagne (S2) et test des métriques (M2) |

## `postprocessing/<jeu>/` — récupération de la qualité (post-traitement v2)

Les 4 nuages de chaque jeu, soit **12 nuages** au total, débit r7.

| Fichier | Contenu |
|---|---|
| `tables/avant_apres_<nuage>_r7.csv` | points, bpp, D1, D2, plane-to-plane, SSIM, MS-SSIM avant / après reconstruction, et écart au dense |
| `tables/avant_apres_moyenne_r7.csv` | moyenne des 4 nuages du jeu |
| `tables/part_ecart_recuperee_r7.csv` | part (%) de l'écart au dense récupérée par la reconstruction (100 % = qualité du dense retrouvée) |
| `figures/P4_<nuage>_A_debit_qualite.png` | débit–qualité avant (pointillés) / après (trait plein) |
| `figures/P4_<nuage>_C_qualite_energie_latence_r7.png` | qualité D1, énergie GPU et latence selon `s` |
| `figures/P4_<nuage>_D_qualite_energie_vs_debit.png` | qualité après reconstruction, énergie et latence selon le débit |
| `figures/P4_E_part_ecart_recuperee.png` | synthèse de la part récupérée, par nuage et par métrique |
| `figures/P5_<nuage>_s<valeur>_avant_apres.png` | original / avant / après, zoom, carte d'erreur D1 et carte des trous |
| `logs/` | journaux des campagnes de reconstruction |

| Jeu | Nuages | Voxelisation |
|---|---|---|
| MVUB | andrew, david, phil, sarah | vox9 (RES = 512) |
| 8iVFB | longdress, loot, redandblack, soldier | vox10 (RES = 1024) |
| Owlii | basketball_player, dancer, exercise, model | vox11 (RES = 2048) |
