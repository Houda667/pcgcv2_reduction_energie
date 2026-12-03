"""PCGCv2 + scaling_factor + RECONSTRUCTION apres decodage (une seule methode : plan local, sur GPU).

Pour chaque scaling_factor s x debit :
  1. encodage du nuage reduit (x s) ; N_orig (32 bits) ajoute au flux et compte dans le bpp (s < 1)
  2. decodage + remise a l'echelle (x 1/s)                      -> nuage "AVANT reconstruction"
  3. reconstruction (plan local, GPU) : exactement N_orig points -> nuage "APRES reconstruction"
  4. qualite D1 / D2 (pc_error) avant et apres + plane-to-plane, SSIM projection x1 et multi-echelle (perceptual_metrics)
  5. temps + energie GPU (compteur NVML, carte entiere) de l'encodage, du decodage et de la reconstruction,
     repetes N_REPEAT fois (classe Meter de scaling_experiment.py)
s = 1 : reference dense (aucune reconstruction), mesuree dans les memes conditions.
REPRISE (RESUME=1) : si les CSV existent deja dans OUT, les configurations terminees sont sautees et les nouvelles lignes
sont AJOUTEES (permet de lancer les scenes en plusieurs fois). Pour repartir de zero : supprimer le dossier OUT.
Tout le calcul (codec + reconstruction) tourne sur le GPU : toute l'energie est MESUREE (aucune estimation CPU).
"""
import os, sys, gc, glob, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/tmp/work/PCGCv2")
import scaling_experiment as SE
import postproc_v2 as PV

OUT   = os.environ.get("OUT", "/kaggle/working/reconstruction_owlii")
CHECK = os.environ.get("CHECK", "0") == "1"            # controle GPU == reference numpy (1er debit de chaque s) ; long sur Owlii -> 0 par defaut
RESUME = os.environ.get("RESUME", "1") == "1"          # reprise : les configurations deja faites (qualite + N_REPEAT mesures) sont sautees
os.makedirs(OUT + "/bin", exist_ok=True); os.makedirs(OUT + "/decoded", exist_ok=True)


def main():
    info = SE.env_info(); info.update(dict(methode="plan local GPU (postproc_v2.plane_upsample_grid_torch)", params=PV.DEFAULT_PARAMS))
    json.dump(info, open(f"{OUT}/reco_env.json", "w"), indent=1, default=str); print(json.dumps(info, indent=1, default=str))
    model = SE.PCCModel().to(SE.device).eval()
    ckpts = {os.path.basename(p).split("_")[0]: p for p in sorted(glob.glob(SE.PROJ + "/ckpts/*.pth"))}
    raw_rows, q_rows, done = [], [], set()
    qf, rf = f"{OUT}/reco_quality.csv", f"{OUT}/reco_raw.csv"
    if RESUME and os.path.exists(qf) and os.path.exists(rf):                 # reprise apres arret ou 2e lancement
        q_old, r_old = pd.read_csv(qf), pd.read_csv(rf)
        cnt = r_old.groupby(["scene", "scale", "rate"]).size()
        ok = {k_ for k_, n_ in cnt.items() if n_ >= SE.N_REPEAT}
        q_old = q_old[[t in ok for t in zip(q_old.scene, q_old.scale, q_old.rate)]]
        r_old = r_old[[t in ok for t in zip(r_old.scene, r_old.scale, r_old.rate)]]
        q_rows, raw_rows = q_old.to_dict("records"), r_old.to_dict("records")
        done = set(zip(q_old.scene, q_old.scale, q_old.rate))
        print(f"[REPRISE] {len(done)} configurations deja faites dans {OUT} -> sautees")
    for scene in SE.SCENES:
        if all((scene, s_, r_) in done for s_ in SE.SCALES for r_ in SE.RATES):
            print(f"[REPRISE] scene {scene} deja terminee -> sautee"); continue
        path = SE.find_scene(scene)
        if path is None: print(f"[AVERTISSEMENT] scene '{scene}' introuvable -> ignoree"); continue
        x = SE.load_sparse_tensor(path, SE.device); n_orig = len(x)
        print(f"\n================ SCENE {scene} : {n_orig:,} points ================")
        ref = SE.PM.Reference(x.C[:, 1:].cpu().numpy())          # normales + vues de l'original (une fois par scene)
        for s in SE.SCALES:
            if all((scene, s, r_) in done for r_ in SE.RATES): continue
            gc.collect(); torch.cuda.empty_cache(); time.sleep(SE.COOLDOWN_S)
            p_idle = SE.idle_power(); tag = str(s).replace(".", "p")
            n_scaled = len(SE.scale_sparse_tensor(x, s)) if s != 1 else n_orig
            print(f"\n######## s = {s} | GPU au repos {p_idle:.1f} W | points traites {n_scaled:,} ########")
            for k, rate in enumerate(SE.RATES):
                if (scene, s, rate) in done: continue
                model.load_state_dict(torch.load(ckpts[rate], map_location=SE.device)["model"])
                filename = f"{OUT}/bin/{scene}_s{tag}_{rate}"
                coder = SE.Coder(model=model, filename=filename)

                def enc_fn():
                    coder.encode(SE.scale_sparse_tensor(x, s) if s != 1 else x)
                def dec_fn():
                    out = coder.decode(rho=1.0)
                    return SE.scale_sparse_tensor(out, 1.0 / s) if s != 1 else out

                enc_fn()
                bits = sum(os.path.getsize(filename + sfx) * 8 for sfx in ["_C.bin", "_F.bin", "_H.bin", "_num_points.bin"])
                if s < 1: bits += 32                                     # information annexe : N_orig sur 32 bits
                out = dec_fn(); torch.cuda.synchronize()
                P0_gpu = out.C[:, 1:].contiguous(); del out
                P0 = P0_gpu.cpu().numpy().astype(np.int64)
                reco_fn = lambda: PV.plane_upsample_grid_torch(P0_gpu, s, n_orig)

                def quality(P, ply):
                    SE.write_ply_ascii_geo(ply, np.asarray(P).astype(np.int32))
                    m = SE.pc_error(path, ply, res=SE.RES, normal=True, show=False)
                    return float(m["mseF,PSNR (p2point)"][0]), float(m["mseF,PSNR (p2plane)"][0]), ref.evaluate(P)
                d1_0, d2_0, pm0 = quality(P0, f"{OUT}/decoded/{scene}_s{tag}_{rate}_avant.ply")
                if s < 1:
                    Q = reco_fn(); torch.cuda.synchronize(); Q = Q.cpu().numpy()
                    d1_1, d2_1, pm1 = quality(Q, f"{OUT}/decoded/{scene}_s{tag}_{rate}_apres.ply")
                else:
                    Q, d1_1, d2_1, pm1 = P0, d1_0, d2_0, pm0
                row = dict(scene=scene, scale=s, rate=rate, n_points_orig=n_orig, n_points_scaled=n_scaled,
                           n_points_avant=len(P0), n_points_apres=len(Q), bits=bits, bpp=bits / n_orig,
                           d1_avant=d1_0, d2_avant=d2_0, d1_apres=d1_1, d2_apres=d2_1,
                           **{f"{k_}_avant": v for k_, v in pm0.items()}, **{f"{k_}_apres": v for k_, v in pm1.items()})
                if s < 1 and CHECK and k == 0:                           # controle : GPU == reference numpy
                    R = PV.plane_upsample_grid(P0, s, n_orig)
                    a, b = set(map(tuple, Q.tolist())), set(map(tuple, R.tolist()))
                    row["iou_gpu_vs_numpy"] = len(a & b) / max(1, len(a | b))
                q_rows.append(row); pd.DataFrame(q_rows).to_csv(f"{OUT}/reco_quality.csv", index=False)

                enc_fn(); dec_fn()
                if s < 1: reco_fn()
                torch.cuda.synchronize()                                 # echauffement (non compte)
                for rep in range(SE.N_REPEAT):
                    r = dict(scene=scene, scale=s, rate=rate, rep=rep, p_idle_w=p_idle,
                             temp_c=SE.pynvml.nvmlDeviceGetTemperature(SE.HANDLE, SE.pynvml.NVML_TEMPERATURE_GPU))
                    for name, fn in (("enc", enc_fn), ("dec", dec_fn), ("reco", reco_fn if s < 1 else None)):
                        if fn is None:
                            r[f"{name}_time_s"] = 0.0; r[f"{name}_gpu_j"] = 0.0; r[f"{name}_gpu_net_j"] = 0.0; continue
                        m = SE.measure(fn, SE.WINDOW_S)
                        r[f"{name}_time_s"] = m["t"]; r[f"{name}_gpu_j"] = m["gpu_j"]; r[f"{name}_gpu_net_j"] = m["gpu_j"] - p_idle * m["t"]
                    raw_rows.append(r)
                pd.DataFrame(raw_rows).to_csv(f"{OUT}/reco_raw.csv", index=False)
                rr = raw_rows[-SE.N_REPEAT:]; mean = lambda c: np.mean([z[c] for z in rr])
                print(f"  {scene} s={s} {rate} | bpp {row['bpp']:.3f} | pts {len(P0):,} -> {len(Q):,}"
                      f" | D1 {d1_0:.2f} -> {d1_1:.2f} | D2 {d2_0:.2f} -> {d2_1:.2f}"
                      f" | P2Plane {pm0['p2plane']:.3f} -> {pm1['p2plane']:.3f} | MS-SSIM proj {pm0['ms_ssim_proj']:.3f} -> {pm1['ms_ssim_proj']:.3f}"
                      f" | enc {mean('enc_time_s'):.3f} s {mean('enc_gpu_j'):.1f} J | dec {mean('dec_time_s'):.3f} s {mean('dec_gpu_j'):.1f} J"
                      f" | reco {mean('reco_time_s'):.3f} s {mean('reco_gpu_j'):.1f} J"
                      + (f" | IoU GPU/numpy {row['iou_gpu_vs_numpy']:.4f}" if "iou_gpu_vs_numpy" in row else ""))
                del P0_gpu; gc.collect(); torch.cuda.empty_cache()
    print("\nTERMINE :", f"{OUT}/reco_quality.csv", f"{OUT}/reco_raw.csv")


if __name__ == "__main__":
    main()
