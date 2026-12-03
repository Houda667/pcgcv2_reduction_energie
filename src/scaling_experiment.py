"""PCGCv2 - parametre de controle d'energie n°1 : scaling_factor (avant tout pruning).

Principe : le nuage est REDUIT (coordonnees x scaling_factor) avant l'encodage, puis REMIS a l'echelle (x 1/scaling_factor)
apres le decodage, exactement comme dans test.py. Moins de points a traiter -> moins de calcul.
Les valeurs sont executees L'UNE APRES L'AUTRE (boucle sequentielle), avec une pause de refroidissement entre deux valeurs.

Mesures (pour chaque scene x scaling_factor x debit x repetition) :
  * encodeur : temps + energie GPU (compteur NVML, carte entiere) [+ CPU si RAPL ou CPU_W]
  * decodeur : idem
  * qualite  : bpp (par point du nuage ORIGINAL), PSNR D1 (point-a-point), PSNR D2 (point-a-plan)
               + metriques complementaires (perceptual_metrics.py) : plane-to-plane, SSIM par projection (x1 et multi-echelle)
  * nuages decodes sauvegardes (.ply) pour la visualisation
Chaque mesure = on repete encode (ou decode) pendant >= WINDOW_S secondes puis on divise par le nombre d'appels,
car le capteur d'energie GPU est lent (un seul appel de ~0,3 s serait trop imprecis).
"""
import os, sys, gc, glob, time, json, math, platform, threading
import numpy as np
import pandas as pd
import pynvml
import torch
import MinkowskiEngine as ME

PROJ = "/tmp/work/PCGCv2"
sys.path.insert(0, PROJ); os.chdir(PROJ)
from pcc_model import PCCModel
from coder import Coder
from data_utils import load_sparse_tensor, scale_sparse_tensor, write_ply_ascii_geo
from pc_error import pc_error
import perceptual_metrics as PM      # nouvelles metriques (en plus du PSNR)

# ============================ REGLAGES (variables d'environnement) ============================
SCALES     = [float(s) for s in os.environ.get("SCALES", "1.0,0.75,0.5,0.25").split(",")]   # ordre d'execution
RATES      = os.environ.get("RATES", "r1,r2,r3,r4,r5,r6,r7").split(",")           # points de debit (r1..r7)
SCENES     = os.environ.get("SCENES", "redandblack_vox10_1550").split(",")
N_REPEAT   = int(os.environ.get("N_REPEAT", "7"))                        # repetitions par configuration
WINDOW_S   = float(os.environ.get("WINDOW_S", "2.0"))                    # duree minimale d'une mesure (s)
COOLDOWN_S = float(os.environ.get("COOLDOWN_S", "20"))                   # pause avant chaque nouvelle valeur (s)
IDLE_S     = float(os.environ.get("IDLE_S", "5"))                        # duree de la mesure de puissance au repos (s)
CPU_W      = float(os.environ.get("CPU_W", "nan"))                       # puissance CPU SUPPOSEE (W) -> colonne 'estimation'
RES        = int(os.environ.get("RES", "1024"))                          # resolution des nuages 8iVFB
OUT        = os.environ.get("OUT", "/kaggle/working/scaling")
# ==============================================================================================
os.makedirs(OUT + "/bin", exist_ok=True); os.makedirs(OUT + "/decoded", exist_ok=True)
torch.set_grad_enabled(False)
device = torch.device("cuda:0")

# ------------------------------ capteurs ------------------------------
pynvml.nvmlInit()
HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
try:
    pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE); HAS_COUNTER = True
except Exception:
    HAS_COUNTER = False                       # ex. GPU Pascal : on integre la puissance a la place
RAPL = sorted(glob.glob("/sys/class/powercap/intel-rapl:[0-9]"))
def read_rapl_uj():
    try:    return sum(int(open(p + "/energy_uj").read()) for p in RAPL) if RAPL else None
    except Exception: return None
HAS_RAPL = read_rapl_uj() is not None

class Meter:
    """Temps + energie GPU (compteur NVML) + energie CPU (RAPL si disponible)."""
    def _poll(self):
        while self.running:
            self.samples.append(pynvml.nvmlDeviceGetPowerUsage(HANDLE) / 1000.0); time.sleep(0.01)
    def __enter__(self):
        torch.cuda.synchronize()
        self.samples = [pynvml.nvmlDeviceGetPowerUsage(HANDLE) / 1000.0]; self.running = True
        self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE) if HAS_COUNTER else None
        self.c0 = read_rapl_uj(); self.t0 = time.perf_counter()
        self.th = threading.Thread(target=self._poll, daemon=True); self.th.start(); return self
    def __exit__(self, *a):
        torch.cuda.synchronize(); self.t = time.perf_counter() - self.t0
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE) if HAS_COUNTER else None
        c1 = read_rapl_uj(); self.running = False; self.th.join()
        self.avg_w = float(np.mean(self.samples))
        self.gpu_j = (e1 - self.e0) / 1000.0 if HAS_COUNTER else self.avg_w * self.t
        self.cpu_j = (c1 - self.c0) / 1e6 if (c1 is not None and self.c0 is not None and c1 >= self.c0) else float("nan")

def measure(fn, window_s):
    """Repete fn() pendant >= window_s secondes ; renvoie les valeurs PAR APPEL."""
    n = 0
    with Meter() as m:
        t_end = time.perf_counter() + window_s
        while True:
            fn(); n += 1
            if time.perf_counter() >= t_end: break
    return dict(t=m.t / n, gpu_j=m.gpu_j / n, cpu_j=m.cpu_j / n, calls=n, w=m.avg_w)

def idle_power():
    with Meter() as m:
        time.sleep(IDLE_S)
    return m.gpu_j / m.t

def find_scene(name):
    c = sorted(glob.glob(f"/tmp/work/datasets/**/{name}*.ply", recursive=True))
    return c[0] if c else None

def env_info():
    return dict(gpu=pynvml.nvmlDeviceGetName(HANDLE), driver=pynvml.nvmlSystemGetDriverVersion(),
                power_limit_w=pynvml.nvmlDeviceGetPowerManagementLimit(HANDLE) / 1000.0,
                torch=torch.__version__, me=ME.__version__, python=platform.python_version(),
                has_energy_counter=HAS_COUNTER, has_rapl=HAS_RAPL, cpu_w_assumed=CPU_W,
                scales=SCALES, rates=RATES, scenes=SCENES, n_repeat=N_REPEAT, window_s=WINDOW_S,
                cooldown_s=COOLDOWN_S, date=time.strftime("%Y-%m-%d %H:%M:%S"))

def main():
    info = env_info(); print(json.dumps(info, indent=1, default=str))
    json.dump(info, open(f"{OUT}/scaling_env.json", "w"), indent=1, default=str)
    model = PCCModel().to(device).eval()
    ckpts = {os.path.basename(p).split("_")[0]: p for p in sorted(glob.glob(PROJ + "/ckpts/*.pth"))}
    raw_rows, q_rows = [], []
    raw_csv, q_csv = f"{OUT}/scaling_raw.csv", f"{OUT}/scaling_quality.csv"

    for scene in SCENES:
        path = find_scene(scene)
        if path is None:
            print(f"[AVERTISSEMENT] scene '{scene}' introuvable sous /tmp/work/datasets -> ignoree"); continue
        x = load_sparse_tensor(path, device); n_orig = len(x)
        print(f"\n================ SCENE {scene} : {n_orig:,} points ================")
        ref = PM.Reference(x.C[:, 1:].cpu().numpy())             # normales + vues de l'original (une fois par scene)

        for s in SCALES:                                     # <<< les valeurs passent L'UNE APRES L'AUTRE
            print(f"\n######## scaling_factor = {s} : pause de {COOLDOWN_S:.0f} s (refroidissement) ########")
            gc.collect(); torch.cuda.empty_cache(); time.sleep(COOLDOWN_S)
            p_idle = idle_power()
            tag = str(s).replace(".", "p")
            n_scaled = len(scale_sparse_tensor(x, s)) if s != 1 else n_orig
            print(f"puissance GPU au repos : {p_idle:.1f} W | points apres reduction : {n_scaled:,} ({100*n_scaled/n_orig:.1f} %)")

            for rate in RATES:
                model.load_state_dict(torch.load(ckpts[rate], map_location=device)["model"])
                filename = f"{OUT}/bin/{scene}_s{tag}_{rate}"
                coder = Coder(model=model, filename=filename)

                def enc_fn():                                # reduction + encodage (comme test.py)
                    x_in = scale_sparse_tensor(x, s) if s != 1 else x
                    coder.encode(x_in)
                def dec_fn():                                # decodage + remise a l'echelle (comme test.py)
                    out = coder.decode(rho=1.0)
                    if s != 1: out = scale_sparse_tensor(out, 1.0 / s)
                    return out

                enc_fn(); dec_fn(); torch.cuda.synchronize()          # echauffement : NON compte
                for rep in range(N_REPEAT):
                    e = measure(enc_fn, WINDOW_S)
                    d = measure(dec_fn, WINDOW_S)
                    row = dict(scene=scene, scale=s, rate=rate, rep=rep, n_points_orig=n_orig, n_points_scaled=n_scaled,
                               p_idle_w=p_idle, sm_mhz=pynvml.nvmlDeviceGetClockInfo(HANDLE, pynvml.NVML_CLOCK_SM),
                               temp_c=pynvml.nvmlDeviceGetTemperature(HANDLE, pynvml.NVML_TEMPERATURE_GPU))
                    for side, r in (("enc", e), ("dec", d)):
                        row[f"{side}_time_s"] = r["t"]; row[f"{side}_gpu_j"] = r["gpu_j"]
                        row[f"{side}_gpu_net_j"] = r["gpu_j"] - p_idle * r["t"]          # energie au-dessus du repos
                        row[f"{side}_cpu_j"] = r["cpu_j"]                                 # RAPL (nan si indisponible)
                        row[f"{side}_cpu_est_j"] = CPU_W * r["t"] if not math.isnan(CPU_W) else float("nan")
                        row[f"{side}_calls"] = r["calls"]; row[f"{side}_avg_w"] = r["w"]
                    raw_rows.append(row)
                pd.DataFrame(raw_rows).to_csv(raw_csv, index=False)

                # ---- qualite (une fois par configuration : le resultat est deterministe) ----
                out = dec_fn(); torch.cuda.synchronize()
                dec_ply = f"{OUT}/decoded/{scene}_s{tag}_{rate}_dec.ply"
                write_ply_ascii_geo(dec_ply, out.C.detach().cpu().numpy()[:, 1:])
                m = pc_error(path, dec_ply, res=RES, normal=True, show=False)
                pm_ = ref.evaluate(out.C[:, 1:].detach().cpu().numpy())   # plane-to-plane + SSIM projection
                bits = sum(os.path.getsize(filename + sfx) * 8 for sfx in ["_C.bin", "_F.bin", "_H.bin", "_num_points.bin"])
                q_rows.append(dict(scene=scene, scale=s, rate=rate, n_points_dec=len(out), bits=bits, bpp=bits / n_orig,
                                   d1_psnr=float(m["mseF,PSNR (p2point)"][0]), d2_psnr=float(m["mseF,PSNR (p2plane)"][0]), **pm_))
                pd.DataFrame(q_rows).to_csv(q_csv, index=False)
                last = raw_rows[-N_REPEAT:]
                print(f"  {scene} s={s} {rate} | bpp={q_rows[-1]['bpp']:.3f} D1={q_rows[-1]['d1_psnr']:.2f} dB D2={q_rows[-1]['d2_psnr']:.2f} dB"
                      f" P2Plane={pm_['p2plane']:.4f} SSIMproj={pm_['ssim_proj']:.4f} MS-SSIMproj={pm_['ms_ssim_proj']:.4f}"
                      f" | enc {np.mean([r['enc_time_s'] for r in last]):.3f} s / {np.mean([r['enc_gpu_j'] for r in last]):.2f} J"
                      f" | dec {np.mean([r['dec_time_s'] for r in last]):.3f} s / {np.mean([r['dec_gpu_j'] for r in last]):.2f} J")
                del out; gc.collect(); torch.cuda.empty_cache()
    print("\nTERMINE. Fichiers :", raw_csv, q_csv)

if __name__ == "__main__":
    main()
