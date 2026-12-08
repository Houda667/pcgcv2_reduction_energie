# Résultats de l'essai rejoué

Exécution du 8 décembre 2026 sur Kaggle (Tesla T4, pilote 580.178.04, limite de puissance 70 W, PyTorch 1.13.1+cu116,
MinkowskiEngine 0.5.4), avec `reproduce/essai_rejoue_kaggle.ipynb` sans modification (version exécutée, avec ses sorties :
`reproduce/essai_rejoue_kaggle_execute.ipynb`). Fichiers bruts : ce dossier (contenu de `essai_rejoue_resultats.zip`,
SHA-256 `ca11cf2ed9a445b4fff6a07cdfeff0ead0aea65a10ac7b925db7a3a88a43b0af`).

## Version exacte des entrées

| Entrée | SHA-256 | Concordance |
|---|---|---|
| `redandblack_vox10_1550.ply` (757 691 points) | `7177731811728ca6c1f5471335a4a7899c53b527de5709642e57335bd84a3997` | même nuage que les mesures CPU de l'article (`raw/cpu_wsl/*/*/experiment.json`) |
| `ckpts/r7_0.4bpp.pth` | `aefea7b5d42001bc…` | même modèle que l'exécution GPU de l'article (journal de la « Cellule 10 » du notebook 01 : `results/energy/gpu/logs/mesure_par_module.txt`) |
| `tmc3` | `65355b7065ded3dc…` | idem |
| `pc_error_d` | `758e1d7a744bfae3…` | idem |
| scripts | voir `resultats/versions_et_empreintes.json` | copiés sans modification des cellules du notebook 8iVFB de l'article |

## Débit et qualité (Redandblack, r7) : identiques à l'article

| `s` | bits | bpp | D1 avant → après (dB) | D2 avant → après (dB) | SSIM proj. avant → après | MS-SSIM proj. avant → après |
|---|---|---|---|---|---|---|
| 1 | 310 640 | 0,410 | 74,25 | 78,34 | 0,962 | 0,978 |
| 0,5 | 83 544 | 0,110 | 63,01 → 68,32 | 67,97 → 70,57 | 0,026 → 0,789 | 0,707 → 0,904 |
| 0,25 | 21 344 | 0,028 | 58,10 → 63,10 | 60,59 → 64,09 | 0,040 → 0,801 | 0,461 → 0,879 |

Ces valeurs sont identiques, à 0,01 dB près, au Tableau III et aux résultats de Redandblack après post-traitement
(codage et métriques déterministes). La reconstruction GPU donne le même nuage que la version de référence numpy
(IoU 0,9993 pour `s = 0,5` et 0,9995 pour `s = 0,25`).

## Énergie GPU (NVML, carte entière) : 5 répétitions par configuration

| `s` | E_enc (J) | E_déc (J) | E_reco (J) | T_enc (s) | T_déc (s) | T_reco (s) |
|---|---|---|---|---|---|---|
| 1 | 14,77 | 50,38 | — | 0,319 | 0,904 | — |
| 0,5 | 8,63 | 17,28 | 42,17 | 0,177 | 0,326 | 0,634 |
| 0,25 | 5,93 | 7,38 | 1,33 | 0,134 | 0,187 | 0,021 |

Coefficient de variation entre répétitions : 2,4 à 3,3 % au décodage, 0,6 % pour la reconstruction, 1,3 à 10,3 %
à l'encodage (la première répétition à `s = 0,25` est plus basse que les quatre suivantes).

**Comparaison avec l'article (Tableau III).**

| | Essai rejoué | Article |
|---|---|---|
| Baisse de E_déc, `s = 0,5` | −65,7 % | −69,8 % |
| Baisse de E_déc, `s = 0,25` | −85,4 % | −88,3 % |
| Baisse de E_enc, `s = 0,5` | −41,6 % | −45,4 % |
| Baisse de E_enc, `s = 0,25` | −59,8 % | −72,4 % |
| E_déc absolue, `s = 1` / `0,5` / `0,25` | 50,38 / 17,28 / 7,38 J | 58,37 / 17,61 / 6,84 J |
| E_enc absolue, `s = 1` / `0,5` / `0,25` | 14,77 / 8,63 / 5,93 J | 16,04 / 8,75 / 4,43 J |

Le sens et l'ordre de grandeur des baisses sont retrouvés ; les valeurs absolues diffèrent de −14 % à +34 % selon la
configuration. Au cours de l'essai, la puissance de repos de la carte est passée de 28,7 W à 33,0 W et sa température
de 54 à 76 °C : les configurations mesurées en dernier (`s = 0,25`) le sont sur une carte plus chaude, ce qui pèse
surtout sur les mesures courtes de l'encodeur. L'énergie nette (au-dessus de la puissance de repos) est enregistrée
dans `reco_raw.csv` (`*_gpu_net_j`).

## Énergie totale, reconstruction comprise

| `s` | E_enc + E_déc (J) | + E_reco (J) | Variation par rapport à `s = 1` |
|---|---|---|---|
| 1 | 65,16 | 65,16 | — |
| 0,5 | 25,91 | 68,08 | +4,5 % |
| 0,25 | 13,31 | 14,65 | −77,5 % |

Pour `s = 0,25`, la reconstruction coûte 1,33 J et l'économie totale reste de 77,5 %. Pour `s = 0,5`, la
reconstruction (deux passes, dont une de raffinement à pleine résolution) coûte 42,17 J en 0,63 s : dans cet essai,
elle annule l'économie réalisée par le codec.
