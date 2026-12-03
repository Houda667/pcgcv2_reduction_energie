# Métriques de qualité

PCGCv2 ne code que la **géométrie** (pas de couleur). Toutes les métriques n'utilisent donc que les coordonnées.

| Colonne | Métrique | Ce qu'elle mesure | Valeurs |
|---|---|---|---|
| `d1_psnr` | **PSNR D1** (point-à-point, `pc_error`) | distance de chaque point au point le plus proche de l'autre nuage | dB, plus haut = mieux |
| `d2_psnr` | **PSNR D2** (point-à-plan, `pc_error`) | même distance, projetée sur la normale | dB |
| `p2plane` | **Plane-to-plane** (Alexiou & Ebrahimi, ICME 2018) | orientation de la surface : 1 − 2θ/π entre normales voisines, moyenne, pire des deux sens | 0 à 1 |
| `ssim_proj` | **SSIM par projection** | 6 cartes de profondeur (1 voxel = 1 pixel) comparées par SSIM sur les pixels occupés | 0 à 1 |
| `ms_ssim_proj` | **MS-SSIM par projection** (simplifié) | même chose, moyenne sur les vues réduites ×1, ×2, ×4, ×8 | 0 à 1 |

Le PSNR mesure des **distances** entre points : il voit mal ce qui frappe l'œil, c'est-à-dire les **trous** et la **continuité de la surface**. Les métriques de projection, elles, pénalisent fortement un trou, qui laisse voir la surface de derrière (saut de profondeur).

## Points d'attention

- `ssim_proj` réagit très fortement aux trous : avant reconstruction, il vaut entre 0,01 et 0,07 sur les 12 nuages, quelle que soit la valeur de `s` < 1. Il voit bien le gain du post-traitement, mais ne distingue pas les valeurs de `s` entre elles.
- `ssim_proj` est la métrique de projection retenue dans les tableaux du README : c'est elle qui mesure le plus directement le comblement des trous par le post-traitement.
- `ms_ssim_proj` voit aussi le gain et classe en plus les valeurs de `s` entre elles ; ses valeurs restent disponibles dans `results/postprocessing/<jeu>/tables/`.
- `p2plane` est **peu sensible aux trous** : un nuage clairsemé garde des normales lisses et peut même être avantagé. Sa « part récupérée » est négative à `s` = 0.5 et 0.25.
- Le MS-SSIM utilisé ici est une version simplifiée (pas de pondération par échelle) : il suit l'idée du MS-SSIM officiel sans en être une implémentation exacte.

Normales estimées par ACP sur 20 voisins, avec la même méthode pour l'original et le nuage testé. Calcul en numpy / scipy, **en dehors** des mesures d'énergie. Code : `src/perceptual_metrics.py`.
