# Essai principal : codec de référence (`s = 1`) contre `s = 0,25` + sur-échantillonnage guidé par plan local

Exécution du 8 décembre 2026 (21 h 31) sur Kaggle : Tesla T4, pilote 580.178.04, PyTorch 1.13.1+cu116,
MinkowskiEngine 0.5.4. Notebook : `reproduce/essai_rejoue_s1_s025_kaggle.ipynb` ; version exécutée avec ses sorties :
`reproduce/essai_rejoue_s1_s025_kaggle_execute.ipynb` (même code ; seul le texte de présentation diffère).
Fichiers bruts : ce dossier (contenu de `essai_s1_s025_resultats.zip`,
SHA-256 `9fa0de69ee1f7b2cb52224b9db9bbc896138575f571ef78df0d072f608550105`).

## Entrées

Nuage `redandblack_vox10_1550.ply` (757 691 points), SHA-256
`7177731811728ca6c1f5471335a4a7899c53b527de5709642e57335bd84a3997` : le même que pour les mesures CPU de l'article.
Modèle r7 (`aefea7b5d42001bc…`), `tmc3` (`65355b7065ded3dc…`) et `pc_error_d` (`758e1d7a744bfae3…`) : les mêmes que pour
l'exécution GPU de l'article. Scripts : copiés sans modification du notebook 8iVFB de l'article
(empreintes dans `versions_et_empreintes.json`).

## Tableau comparatif (débit r7, 5 répétitions, moyenne ± écart type)

| Mesure | Référence `s = 1` | `s = 0,25` + reconstruction | Variation |
|---|---|---|---|
| Points traités par le codec | 757 691 | 54 905 | −92,8 % |
| Points du nuage final | 757 691 | 757 691 | |
| Débit (bpp) | 0,410 | 0,028 | −93,1 % |
| Énergie GPU encodage (J) | 14,71 ± 0,32 | 5,40 ± 0,56 | −63,3 % |
| Énergie GPU décodage (J) | 50,97 ± 0,94 | 6,99 ± 0,16 | −86,3 % |
| Énergie GPU reconstruction (J) | — | 1,33 ± 0,04 | |
| **Énergie GPU totale, reconstruction comprise (J)** | **65,68 ± 1,16** | **13,71 ± 0,62** | **−79,1 %** |
| Temps total, reconstruction comprise (s) | 1,243 ± 0,012 | 0,341 ± 0,003 | −72,5 % |
| PSNR D1 (dB) avant → après | 74,25 | 58,10 → 63,10 | |
| PSNR D2 (dB) avant → après | 78,34 | 60,59 → 64,09 | |
| SSIM par projection avant → après | 0,962 | 0,040 → 0,801 | |
| MS-SSIM par projection avant → après | 0,978 | 0,461 → 0,879 | |
| Taille moyenne des trous (voxel) avant → après | 0 | 2,08 → 0,81 | |

Fichiers : `tableau_comparatif.csv` (recalculé à partir de `reco_raw.csv` et
`reco_quality.csv`), `energie_s1_s025.png` (énergie par étape),
`nuage_s1_s025.png` (original, avant et après reconstruction, zoom et carte des trous).

## Contrôle

La reconstruction GPU donne le même nuage que la version de référence numpy (IoU 0,9995).
