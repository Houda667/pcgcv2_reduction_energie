# Reproduire les expériences

## 1. Environnement GPU (Kaggle)

Le notebook installe tout dans `/tmp/py38` (cellule 1) :

```bash
micromamba create -y -p /tmp/py38 python=3.8 openblas cudatoolkit=11.6 libxcrypt gxx_linux-64=9.5.0 ninja -c conda-forge
/tmp/py38/bin/pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
/tmp/py38/bin/pip install MinkowskiEngine-0.5.4-cp38-cp38-linux_x86_64.whl   # wheel compilé à part
/tmp/py38/bin/pip install torchac open3d numpy scipy "pandas<2.0" tqdm h5py nvidia-ml-py
```

Le code PCGCv2 ([NJUVISION/PCGCv2](https://github.com/NJUVISION/PCGCv2)), ses poids (`ckpts/r1_*.pth` … `r7_*.pth`) et les binaires `tmc3` et `pc_error_d` doivent être dans `/tmp/work/PCGCv2`. Les scripts de `src/` se copient à la racine de ce dossier.

## 2. Profil énergétique GPU (notebook 01)

```bash
cd /tmp/work/PCGCv2
QUICK=0 MEM_GB=4 RATES=r1,r2,r3,r4,r5,r6,r7 SCENES=redandblack N_REPEAT=7 N_PIPE=7 PIPE=1 APPEND=0 \
python -u measure_modules.py
```

## 3. Énergie CPU sous WSL

1. Sous Windows, dans HWiNFO64 : format de date **RFC 3339**, période **500 ms** (100 ms pour le pruning), journalisation du capteur **CPU Package Power** dans un CSV.
2. Dans WSL, depuis la racine de PCGCv2 (environnement CPU avec MinkowskiEngine) :

```bash
# vérifier le log HWiNFO
python measure_pcgcv2_cpu_wsl.py --hwinfo-log /mnt/c/.../hwinfo.csv --check-log
# mesurer (ici les 9 modules CPU / mixtes, débit r1)
python measure_pcgcv2_cpu_wsl.py --hwinfo-log /mnt/c/.../hwinfo.csv --ply <nuage>.ply --rate r1 --missing-kaggle
# arrêter HWiNFO, puis calculer l'énergie
python measure_pcgcv2_cpu_wsl.py --hwinfo-log /mnt/c/.../hwinfo.csv --report results_cpu_r1_wsl/<run>
# fusionner avec une seconde session (pruning remesuré)
python measure_pcgcv2_cpu_wsl.py --hwinfo-log <log_pruning>.csv --report <run_pruning> --merge-with <run_precedent>
```

3. Si le log présente des ruptures d'horodatage, `recover_pcgcv2_energy.py` recalcule les deux sessions avec les horodatages reconstruits (voir [methodologie_energie.md](methodologie_energie.md)) :

```bash
python recover_pcgcv2_energy.py --pruning-run <run_pruning> --pruning-log <log_pruning>.csv \
  --base-run <run_precedent> --output <nouveau_dossier>
```

## 4. `scaling_factor` et post-traitement (notebooks 02 à 04)

| Jeu | `SCENES` (scaling) | `RES` |
|---|---|:---:|
| MVUB | `andrew_vox9_frame0000` | 512 |
| 8iVFB | `redandblack_vox10_1550` | 1024 |
| Owlii | `basketball_player_vox11_00000200` | 2048 |

```bash
# campagne scaling_factor (≈ 30–40 min sur MVUB / 8iVFB, 1 h 30 à 2 h sur Owlii)
SCALES=1.0,0.75,0.5,0.25 RATES=r1,r2,r3,r4,r5,r6,r7 SCENES=<scène> RES=<res> \
N_REPEAT=7 WINDOW_S=2.0 COOLDOWN_S=20 OUT=<dossier> python -u scaling_experiment.py

# campagne post-traitement (4 scènes ; ≈ 3 à 4 h sur 8iVFB, 2 à 3 h par scène sur Owlii)
SCALES=1.0,0.75,0.5,0.25 RATES=r1,r2,r3,r4,r5,r6,r7 SCENES=<4 scènes séparées par des virgules> RES=<res> \
N_REPEAT=5 WINDOW_S=2.0 COOLDOWN_S=20 CPU_W=65 N_MODE=transmis CHECK=0 RESUME=1 OUT=<dossier> \
python -u reconstruction_experiment.py
```

Pendant une campagne, ne rien lancer d'autre sur la machine : cela fausserait les mesures d'énergie.

## 5. Régénérer `results/` à partir des notebooks

```bash
python tools/extract_outputs.py raw_results \
  notebooks/01_energy_profiling_gpu_cpu.ipynb=energy \
  notebooks/02_scaling_factor_postprocessing_MVUB.ipynb=MVUB \
  notebooks/03_scaling_factor_postprocessing_8iVFB.ipynb=8iVFB \
  notebooks/04_scaling_factor_postprocessing_Owlii.ipynb=Owlii
python tools/organize_results.py raw_results results_regeneres
```
