# Reproductibilité

Ce document indique, pour chaque tableau et figure de l'article *Compression neuronale de nuages de points économe en énergie : réduction d'échelle et sur-échantillonnage géométrique sans apprentissage*, d'où viennent les valeurs, quelles données brutes sont disponibles et quelles commandes les recréent.

## 1. Ce qui est disponible et ce qui ne l'est pas

| Données | État | Emplacement |
|---|---|---|
| Code exécuté pour l'article (notebooks Kaggle et scripts) | **disponible**, identique aux fichiers exécutés | `notebooks/`, `src/` |
| Mesures CPU brutes (WSL + HWiNFO64), une ligne par répétition, débits r1 à r7 | **disponible** | `raw/cpu_wsl/r1` … `raw/cpu_wsl/r7` |
| Tableaux de synthèse et figures produits par les notebooks | **disponible** | sorties des notebooks, et `results/` (extraits de ces sorties) |
| Mesures GPU brutes par répétition des campagnes de l'article (`pcgcv2_modules_raw.csv`, `pcgcv2_pipeline_raw.csv`, `scaling_raw.csv`, `reco_raw.csv`) | **non conservées** | — |
| Essai GPU rejoué principal (référence `s = 1` contre `s = 0,25` avec post-traitement, Redandblack, r7) : mesures brutes par répétition | **disponible** | `raw/gpu_essai_s1_s025/` |
| Premier essai GPU rejoué (référence `s = 1` contre `s = 0,5` et `0,25` avec post-traitement) : mesures brutes par répétition | **disponible** | `raw/gpu_essai_rejoue/` |

**Pourquoi les mesures GPU brutes manquent.** Les campagnes GPU ont tourné dans des sessions interactives Kaggle. Leurs fichiers de sortie (`/kaggle/working/`) n'existent que pendant la session ; ils n'ont pas été téléchargés avant la fin des sessions et ont donc été effacés. Seuls les tableaux et figures affichés dans les notebooks ont été conservés.

**Ce qui le remplace.** Un essai rejoué, avec le même code et sur le même type de matériel, qui conserve toutes les mesures brutes : `reproduce/essai_rejoue_kaggle.ipynb` (section 4).

## 2. Origine de chaque tableau et figure de l'article

| Article | Source des valeurs | Recréé par | Données brutes |
|---|---|---|---|
| Tableau II, colonnes GMACs, temps, E_GPU, % GPU, γ | notebook 01, `measure_modules.py` (cellules 9–10), tableau affiché en cellule 11 ; `results/energy/gpu/tables/01_energie_par_module_redandblack_r1.csv`, `04_macs_vs_energie_redandblack_r1.csv` | réexécuter le notebook 01 sur Kaggle | GPU : non conservées |
| Tableau II, colonne E_CPU (± IC95, 5 répétitions) | `raw/cpu_wsl/r1` | `python reproduce/cpu_tables_from_raw.py` (section 3) | **disponibles** |
| Tableau II, totaux GPU + CPU (12,84 J ; 81,84 J) et % total | notebook 01, cellule 15 ; `results/energy/gpu_cpu_combined/tables/energie_gpu_cpu_redandblack_r1_r7.csv` | notebook 01, cellule 15, à partir des deux colonnes précédentes | partiellement (CPU) |
| Lignes « Encodeur / Décodeur complet, pipeline réel » (temps et E_GPU) | notebook 01, totaux par scène (cellule 11) ; `results/energy/gpu/tables/03_totaux_par_scene.csv` ; validation par sondes : `07_validation_b_pipeline_sondes.csv` | réexécuter le notebook 01 | GPU : non conservées |
| Fig. 3, 4, 5 (énergie et temps par module, MACs contre énergie, GPU + CPU par débit) | notebook 01, figures des cellules 11 à 15 ; `results/energy/*/figures/` | réexécuter le notebook 01 | partiellement (CPU) |
| Tableau III, Fig. 6 à 10 (effet du facteur d'échelle, Redandblack, Andrew, Basketball_player) | notebooks 02–04, campagne S2 (`scaling_experiment.py`), tableau S3, figures S4 et S5 ; `results/scaling_factor/<jeu>/` | notebooks 02–04, cellules S2 à S5 | GPU : non conservées |
| Tableau IV, Fig. 11 à 18 (avant / après post-traitement, 12 nuages) | notebooks 02–04, campagne P3 (`reconstruction_experiment.py`), tableaux et figures P4, figures P5 ; `results/postprocessing/<jeu>/` | notebooks 02–04, cellules P1 à P5 | GPU : non conservées |
| Tableau V (moyenne sur 4 nuages et 7 débits) et Tableau VI (comparaison à débit voisin) | calculés à partir des fichiers `reco_raw.csv` et `reco_quality.csv` des campagnes P3 | **ne peuvent pas être recalculés** à partir du dépôt : ces fichiers n'ont pas été conservés et ces tableaux ne figurent pas dans les sorties des notebooks | non conservées |

## 3. Recréer les tableaux CPU à partir des mesures brutes

```bash
pip install pandas scipy
python reproduce/cpu_tables_from_raw.py raw/cpu_wsl cpu_tables_from_raw.csv
```

Le script lit, pour chaque débit, `earlier_run/r1_energy_windows.csv` et `pruning_run/r1_energy_windows.csv` (les modules de sélection top-k, remesurés avec un relevé HWiNFO à 100 ms, remplacent ceux de la première session), puis calcule pour chaque module la moyenne du temps et de l'énergie par appel sur les 5 répétitions et leur intervalle de confiance de Student à 95 %.

Vérification : les 63 valeurs (7 débits × 9 modules) obtenues sont identiques, à 10⁻⁴ près, à `results/energy/cpu_wsl/tables/energie_cpu_par_module_r1_r7.csv` et à la colonne E_CPU du Tableau II.

**Contenu de `raw/cpu_wsl/<débit>/`** (copie non modifiée des dossiers produits sur la station WSL) :

| Fichier | Contenu |
|---|---|
| `*/r1_windows.csv` | une ligne par fenêtre de mesure : module, répétition, nombre d'appels, instants de début et de fin (horloge WSL) |
| `*/r1_energy_windows.csv` | les mêmes fenêtres avec leurs instants UTC Windows, l'énergie par appel intégrée sur la puissance HWiNFO, le nombre d'intervalles HWiNFO complets et le statut |
| `*/experiment.json` | processeur, nombre de threads, versions de PyTorch et MinkowskiEngine, nuage et modèle avec leurs **SHA-256**, ancrages d'horloge WSL / Windows |
| `*/energy_method.json` | période médiane du relevé HWiNFO, nombre minimal d'intervalles, marge d'alignement des horloges |
| `*/cpu_r1_table*.csv`, `pruning_run/cpu_r1_merged_table*.csv` | tableaux par module produits à la fin de la campagne |
| `READ_FIRST.txt`, `*/experiment.json → timestamp_reconstruction` | voir la remarque ci-dessous |

Les noms `r1_*.csv` sont des noms de fichiers fixes du script ; le débit réel de chaque dossier est indiqué par `checkpoint` dans `experiment.json`.

**Version exacte des entrées CPU** (tous débits) : nuage `redandblack_vox10_1550.ply`, 757 691 points, SHA-256 `7177731811728ca6c1f5471335a4a7899c53b527de5709642e57335bd84a3997` ; processeur Intel Core i7-6700HQ, 2 threads, PyTorch 1.8.1+cpu, MinkowskiEngine 0.5.4. Les SHA-256 des modèles r1 à r7 figurent dans chaque `experiment.json`.

**Remarque sur les horodatages HWiNFO.** Dans les fichiers CSV produits par HWiNFO64, les fractions de seconde des horodatages avaient perdu leurs zéros de tête, ce qui créait des retours en arrière apparents dans le temps. Avant l'intégration, ces fractions ont été complétées à cinq chiffres (`src/recover_pcgcv2_energy.py`). Après cette correction, il ne reste aucune rupture d'horodatage et la période médiane du relevé correspond au réglage de HWiNFO (≈ 0,50 s et ≈ 0,11 s). La correction, le nombre d'horodatages modifiés et l'empreinte SHA-256 de chaque relevé HWiNFO d'origine sont enregistrés dans `experiment.json` (`timestamp_reconstruction`) et dans `READ_FIRST.txt`. Les relevés HWiNFO bruts eux-mêmes ne sont pas inclus dans le dépôt.

## 4. Essai rejoué : codec de référence contre variante

`reproduce/essai_rejoue_kaggle.ipynb` rejoue sur Kaggle (GPU NVIDIA T4, même dataset `pcgcv2-env`) un essai réduit, avec le code de l'article : ses cellules d'installation et de création des scripts sont copiées sans modification du notebook 03 (8iVFB).

- Nuage : `redandblack_vox10_1550` ; débit : r7 ; 5 répétitions par configuration.
- Codec de référence : PCGCv2 d'origine (`s = 1`).
- Variante : `s = 0.5` et `s = 0.25`, suivis du sur-échantillonnage guidé par plan local.
- Sorties conservées dans `essai_rejoue_resultats.zip` :
  - `reco_raw.csv` : temps et énergie GPU de chaque répétition (encodage, décodage, reconstruction) ;
  - `reco_quality.csv` : bits, bpp, nombre de points, PSNR D1 / D2, plane-to-plane, SSIM et MS-SSIM par projection avant et après ;
  - `versions_et_empreintes.json` : SHA-256 du nuage, du modèle r7, de `tmc3`, de `pc_error_d` et des scripts, ainsi que `pip freeze` et `nvidia-smi` ;
  - `reco_env.json` : GPU, pilote et versions ;
  - `bin/` : les flux binaires ;
  - `synthese_essai_vs_article.csv` : moyennes recalculées depuis `reco_raw.csv`, à côté des valeurs de l'article.

**Résultats.**
- Essai principal (`s = 1` contre `s = 0,25`) : `raw/gpu_essai_s1_s025/` et sa synthèse `raw/gpu_essai_s1_s025/RESULTATS.md` ; notebook `reproduce/essai_rejoue_s1_s025_kaggle.ipynb`, version exécutée `reproduce/essai_rejoue_s1_s025_kaggle_execute.ipynb`. Débit et qualité identiques à l'article à 0,01 dB près ; énergie GPU totale par nuage, reconstruction comprise : 65,68 J → 13,71 J (−79,1 %) ; décodage −86,3 % (article : −88,3 %).
- Premier essai (`s = 1`, `0,5` et `0,25`) : `raw/gpu_essai_rejoue/` et `raw/gpu_essai_rejoue/RESULTATS.md` ; notebook `reproduce/essai_rejoue_kaggle.ipynb`, version exécutée `reproduce/essai_rejoue_kaggle_execute.ipynb`. À `s = 0,5`, la reconstruction (deux passes, dont un raffinement à pleine résolution) coûte 42,17 J, ce qui annule l'économie du codec pour ce facteur.

Lancement : importer le notebook sur Kaggle, choisir l'accélérateur GPU T4, ajouter le dataset `pcgcv2-env`, puis **Save Version → Save & Run All** afin que les fichiers de sortie soient conservés avec la version.

## 5. Recréer les campagnes complètes

Les commandes complètes de chaque campagne (profil énergétique GPU, campagnes `scaling_factor` et post-traitement des 12 nuages, mesures CPU sous WSL) sont dans [docs/reproduire.md](docs/reproduire.md) et dans les cellules des notebooks (S2 et P3). Lancées sur Kaggle avec **Save & Run All**, elles conservent leurs fichiers bruts (`*_raw.csv`, `*_quality.csv`) avec la version du notebook.

## 6. Empreintes des fichiers exécutés

Les notebooks de `notebooks/` sont, octet pour octet, ceux exécutés sur Kaggle pour l'article.

| Fichier | SHA-256 |
|---|---|
| `notebooks/01_energy_profiling_gpu_cpu.ipynb` | `0394f5d594a17d38022719e26b7360a619272dd9ad01d64a48fb34ae72a75a59` |
| `notebooks/02_scaling_factor_postprocessing_MVUB.ipynb` | `bf7d9c6003d2ea30a2b7fbaf77c5012265615d55664bfddf4f4bd1779b1cda17` |
| `notebooks/03_scaling_factor_postprocessing_8iVFB.ipynb` | `b03cb98356610910cdc3d22ec5edadb8120b017ff51191f648b3d80a391d9052` |
| `notebooks/04_scaling_factor_postprocessing_Owlii.ipynb` | `2e4d310b7b3c7bc59282c62426c64de0d9687730faf526c800628c3e6123d2d8` |
