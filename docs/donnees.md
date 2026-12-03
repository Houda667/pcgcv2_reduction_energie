# Jeux de données

Les nuages de points **ne sont pas inclus** dans ce dépôt : chaque jeu a sa propre licence. Ils sont à télécharger auprès de leurs sources, puis à placer dans le dossier de données de PCGCv2.

| Jeu | Nuages (trame utilisée) | Voxelisation | `RES` (PSNR) | Source |
|---|---|:---:|:---:|---|
| **MVUB** — Microsoft Voxelized Upper Bodies | andrew (frame0000), david (frame0000), phil (frame0139), sarah (frame0023) | vox9 | 512 | [JPEG Pleno Database](http://plenodb.jpeg.org/pc/microsoft) |
| **8iVFB** — 8i Voxelized Full Bodies | longdress (1300), loot (1200), redandblack (1550), soldier (0690) | vox10 | 1024 | [JPEG Pleno Database](http://plenodb.jpeg.org/pc/8ilabs) |
| **Owlii** — Owlii Dynamic Human | basketball_player (00000200), dancer (00000001), exercise (00000001), model (00000001) | vox11 | 2048 | contenu de test MPEG (MPEG-PCC) |

- basketball_player et dancer sont les deux nuages Owlii utilisés dans l'article PCGCv2 ; exercise et model ont été ajoutés ici.
- Sur Kaggle, le code PCGCv2, les nuages et le wheel MinkowskiEngine étaient fournis dans un dataset privé (`pcgcv2-env`), décompressé dans `/tmp/work/`.
