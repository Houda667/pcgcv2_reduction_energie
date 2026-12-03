"""PCGCv2 - énergie / temps / mémoire / MACs PAR MODULE  (version 2, corrigée).

Référence UNIQUE de mesure (remplace measure_energy.py, obsolète).
Principes :
  * énergie GPU = compteur NVML (carte GPU entière) ; énergie CPU NON mesurée (RAPL indisponible sur Kaggle)
  * modules 'cpu'   -> le TEMPS est la métrique ; énergie "non mesurée" (ou "estimation" si CPU_W est fourni) ; exclus des %
  * modules 'mixed' -> énergie GPU partielle (le CPU n'est pas compté) ; exclus des %
  * modules 'gpu'   -> énergie mesurée ; seuls modules inclus dans les pourcentages d'énergie
  * 2e méthode de validation : sondes (hooks) dans le VRAI pipeline coder.encode / coder.decode
  * plusieurs scènes, MACs par module, mémoire (torch vs NVML), granularité réelle du capteur
"""
import os, sys, gc, glob, time, json, math, random, platform, threading, subprocess, hashlib
import numpy as np
import pandas as pd
import pynvml
import torch
import MinkowskiEngine as ME
from scipy import stats

sys.path.insert(0, "/tmp/work/PCGCv2")
os.chdir("/tmp/work/PCGCv2")
from pcc_model import PCCModel
from coder import Coder
from data_utils import load_sparse_tensor, sort_spare_tensor, array2vector

# ============================ RÉGLAGES ============================
QUICK     = os.environ.get("QUICK", "1") == "1"                        # 1 = test rapide, 0 = vraie campagne
RATES     = os.environ.get("RATES", "r3" if QUICK else "r1,r4,r7").split(",")
SCENES    = os.environ.get("SCENES", "redandblack" if QUICK else "redandblack,loot,longdress,soldier").split(",")
DEV_SCENES = set(os.environ.get("DEV_SCENES", "redandblack").split(","))   # scène de RÉGLAGE ; les autres = TEST
N_REPEAT  = int(os.environ.get("N_REPEAT", "3" if QUICK else "7"))     # répétitions par module (>=5 pour un IC95 correct)
N_PIPE    = int(os.environ.get("N_PIPE", "3" if QUICK else "7"))       # répétitions du pipeline complet (méthode 2, hooks)
PIPE      = os.environ.get("PIPE", "1") == "1"                         # 1 = validation par hooks dans le pipeline
APPEND    = os.environ.get("APPEND", "0") == "1"                       # 1 = fusionne avec les CSV existants (relances par scène)
CPU_W     = float(os.environ.get("CPU_W", "nan"))                      # puissance CPU SUPPOSÉE (W) -> colonne ESTIMATION, sinon vide
TARGET_WINDOW_S = 1.0     # on répète chaque module jusqu'à ~1 s de mesure (le capteur GPU est lent)
RELIABLE_S      = 0.5     # fenêtre minimale pour qu'une mesure soit jugée fiable
N_MIN, N_MAX    = 3, int(os.environ.get("N_MAX", "400"))
MEM_BUDGET      = int(float(os.environ.get("MEM_GB", "2.5")) * 2**30)
IDLE_S, SEED    = 8, 0
PAPER_MEM_MB    = {"enc": 333.0, "dec": 1273.0}                         # valeurs du papier (Sec. 4, Runtime Comparison)
PAPER_GFLOPS    = {"enc": 17.5, "dec": 60.0}
PROJ    = "/tmp/work/PCGCv2"
OUT     = "/kaggle/working"
CUR     = {"file": None}
# ===================================================================

torch.set_grad_enabled(False)   # comme le vrai codec (inférence)
device = torch.device("cuda:0")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------------------------- capteurs ----------------------------
pynvml.nvmlInit()
HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
try:
    pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE); HAS_COUNTER = True
except Exception:
    HAS_COUNTER = False
RAPL = sorted(glob.glob("/sys/class/powercap/intel-rapl:[0-9]"))

def read_rapl_uj():
    try:
        return sum(int(open(p + "/energy_uj").read()) for p in RAPL) if RAPL else None
    except Exception:
        return None
HAS_RAPL = read_rapl_uj() is not None

class Meter:
    """Temps + énergie GPU (compteur NVML, sinon intégration de la puissance) + énergie CPU (RAPL si dispo)."""
    def _poll(self):
        while self.running:
            self.samples.append(pynvml.nvmlDeviceGetPowerUsage(HANDLE) / 1000.0)
            time.sleep(0.01)
    def __enter__(self):
        torch.cuda.synchronize()
        self.samples = [pynvml.nvmlDeviceGetPowerUsage(HANDLE) / 1000.0]
        self.running = True
        self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE) if HAS_COUNTER else None
        self.c0 = read_rapl_uj()
        self.t0 = time.perf_counter()
        self.th = threading.Thread(target=self._poll, daemon=True); self.th.start()
        return self
    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.t = time.perf_counter() - self.t0
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE) if HAS_COUNTER else None
        c1 = read_rapl_uj()
        self.running = False; self.th.join()
        self.avg_w = float(np.mean(self.samples))
        self.gpu_j = (e1 - self.e0) / 1000.0 if HAS_COUNTER else self.avg_w * self.t
        self.cpu_j = (c1 - self.c0) / 1e6 if (c1 is not None and self.c0 is not None and c1 >= self.c0) else float("nan")

class PowerLog:
    """Journal horodaté (compteur d'énergie + puissance) pour la méthode 2 : énergie sur des fenêtres [t0,t1] arbitraires."""
    def _poll(self):
        while self.running:
            self.T.append(time.perf_counter())
            self.P.append(pynvml.nvmlDeviceGetPowerUsage(HANDLE) / 1000.0)
            self.C.append(pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE) / 1000.0 if HAS_COUNTER else float("nan"))
            time.sleep(0.003)
    def __enter__(self):
        self.T, self.P, self.C = [], [], []; self.running = True
        self.th = threading.Thread(target=self._poll, daemon=True); self.th.start(); return self
    def __exit__(self, *a):
        self.running = False; self.th.join()
        self.T, self.P, self.C = np.array(self.T), np.array(self.P), np.array(self.C)
        self.cumP = np.concatenate([[0.0], np.cumsum(0.5 * (self.P[1:] + self.P[:-1]) * np.diff(self.T))])
    def energy(self, a, b):
        cum = self.C if HAS_COUNTER else self.cumP
        return float(np.interp(b, self.T, cum) - np.interp(a, self.T, cum))

class NvmlMemPoll:
    """Pic de mémoire VUE PAR LE DRIVER (inclut ce que MinkowskiEngine alloue hors de l'allocateur PyTorch)."""
    def _poll(self):
        while self.running:
            self.peak = max(self.peak, pynvml.nvmlDeviceGetMemoryInfo(HANDLE).used); time.sleep(0.002)
    def __enter__(self):
        self.peak = pynvml.nvmlDeviceGetMemoryInfo(HANDLE).used; self.running = True
        self.th = threading.Thread(target=self._poll, daemon=True); self.th.start(); return self
    def __exit__(self, *a):
        self.running = False; self.th.join()
        self.peak = max(self.peak, pynvml.nvmlDeviceGetMemoryInfo(HANDLE).used)

def fresh(t):
    """Copie 'neuve' d'un SparseTensor (nouveau cache de cartes de voisinage) : coût 'à froid'."""
    return ME.SparseTensor(features=t.F.clone(), coordinates=t.C.clone(),
                           tensor_stride=t.tensor_stride, device=t.device)

# ------------------------- MACs (théorie) -------------------------
def pairs27(t):
    """Nb de paires (entrée, sortie, offset) actives d'une conv 3x3x3 stride 1 sur les coordonnées de t."""
    C = t.C.long(); s = int(t.tensor_stride[0])
    xyz = C[:, 1:] // s
    xyz = xyz - xyz.min(0).values + 1
    M = int(xyz.max()) + 3
    key = ((C[:, 0] * M + xyz[:, 0]) * M + xyz[:, 1]) * M + xyz[:, 2]
    skey, _ = torch.sort(key)
    total = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k2 = key + (dx * M + dy) * M + dz
                pos = torch.searchsorted(skey, k2).clamp_(max=len(skey) - 1)
                total += int((skey[pos] == k2).sum())
    return total

def conv_macs(mods, t, cache, ckey):
    """MACs = (nb de paires de la carte de voisinage) x Cin x Cout, sommés sur les convolutions éparses de `mods`.
    nan si aucune convolution (entropie, tmc3, tri, pruning, cat/add : pas de MAC de convolution)."""
    seen, total, found = set(), 0.0, False
    n_in = len(t)
    for m in mods:
        for L in m.modules():
            kern = getattr(L, "kernel", None)
            if id(L) in seen or not isinstance(kern, torch.nn.Parameter) or kern.dim() != 3:
                continue
            seen.add(id(L)); found = True
            K, cin, cout = kern.shape
            tr = bool(getattr(L, "is_transpose", False)) or "Transpose" in type(L).__name__
            if K == 1:      pairs = n_in
            elif tr:        pairs = K * n_in           # up (génératif) : chaque entrée produit K sorties
            elif K == 8:    pairs = n_in               # down 2x2x2 stride 2 : 1 sortie par entrée
            elif K == 27:
                if ckey not in cache: cache[ckey] = pairs27(t)
                pairs = cache[ckey]
            else:           pairs = float("nan")
            total += pairs * cin * cout
    return total if found else float("nan")

# ------------------ état intermédiaire réel du pipeline ------------------
def dec_coords(coder):                       # = début de Coder.decode (tmc3 + lecture + tri)
    y_C = coder.coordinate_coder.decode()
    y_C = torch.cat((torch.zeros((len(y_C), 1)).int(), torch.tensor(y_C).int()), dim=-1)
    idx = np.argsort(array2vector(y_C, y_C.max() + 1))
    return y_C[idx]

def build_state(model, coder, x):
    E, D = model.encoder, model.decoder
    S = {"x": x}
    cur = x
    for k, (cv, dn, blk) in enumerate([(E.conv0, E.down0, E.block0), (E.conv1, E.down1, E.block1), (E.conv2, E.down2, E.block2)]):
        S[f"h{k}"] = E.relu(cv(cur))
        S[f"a{k}"] = E.relu(dn(S[f"h{k}"]))
        S[f"b{k}"] = blk(S[f"a{k}"])
        cur = S[f"b{k}"]
    S["y"]  = E.conv3(S["b2"])
    S["y_sorted"] = coder.encode(x)               # écrit aussi les .bin nécessaires au décodage
    S["num_points"] = [len(S["b1"]), len(S["b0"]), len(x)]
    S["nums"] = [[n] for n in S["num_points"]]    # rho = 1
    S["yC"] = dec_coords(coder)
    S["yF"] = coder.feature_coder.decode()
    S["y_dec"] = ME.SparseTensor(features=S["yF"], coordinates=S["yC"] * 8, tensor_stride=8, device=device)
    inp = S["y_dec"]
    for k, (up, cv, blk, cls) in enumerate([(D.up0, D.conv0, D.block0, D.conv0_cls),
                                             (D.up1, D.conv1, D.block1, D.conv1_cls),
                                             (D.up2, D.conv2, D.block2, D.conv2_cls)]):
        S[f"v{k}"] = D.relu(up(inp))
        S[f"u{k}"] = D.relu(cv(S[f"v{k}"]))
        S[f"d{k}"] = blk(S[f"u{k}"])
        S[f"c{k}"] = cls(S[f"d{k}"])
        S[f"p{k}"] = D.prune_voxel(S[f"d{k}"], S[f"c{k}"], S["nums"][k], None, False)
        inp = S[f"p{k}"]
    return S

def make_modules(model, coder, S, ckpt_path):
    E, D = model.encoder, model.decoder
    rE, rD = E.relu, D.relu
    M, cache = [], {}
    def add(name, side, group, kind, setup, run, mods=(), detail=False, inkey=None):
        params = sum(p.numel() for m in mods for p in m.parameters())
        macs, n_in = float("nan"), float("nan")
        if inkey is not None:
            n_in = len(S[inkey]); macs = conv_macs(mods, S[inkey], cache, inkey)
        M.append(dict(name=name, side=side, group=group, kind=kind, setup=setup, run=run, params=params,
                      detail=detail, macs=macs, n_in=n_in))
    fr   = lambda key: (lambda n: [fresh(S[key]) for _ in range(n)])
    none = lambda n: [None] * n
    const = lambda obj: (lambda n: [obj] * n)

    def add_irn_detail(tag, side, blk, key):
        """Détail interne d'un bloc IRN (unité 0). Lignes DÉTAILS : exclues des sommes/pourcentages."""
        u = blk[0]; ru = u.relu; g = "IRN détail (unité 0)"
        add(f"{tag}.irn_u0_total",  side, g, "gpu", fr(key), lambda i: u(i), [u], detail=True, inkey=key)
        add(f"{tag}.irn_u0_brA(conv0_0,conv0_1)", side, g, "gpu", fr(key),
            lambda i: u.conv0_1(ru(u.conv0_0(i))), [u.conv0_0, u.conv0_1], detail=True, inkey=key)
        add(f"{tag}.irn_u0_brB(conv1_0,1,2)", side, g, "gpu", fr(key),
            lambda i: u.conv1_2(ru(u.conv1_1(ru(u.conv1_0(i))))), [u.conv1_0, u.conv1_1, u.conv1_2], detail=True, inkey=key)
        def setup_cat(n):
            out = []
            for _ in range(n):
                x_ = fresh(S[key])
                out.append((x_, u.conv0_1(ru(u.conv0_0(x_))), u.conv1_2(ru(u.conv1_1(ru(u.conv1_0(x_)))))))
            return out
        add(f"{tag}.irn_u0_cat+add", side, g, "gpu", setup_cat, lambda t: ME.cat(t[1], t[2]) + t[0], [], detail=True)

    sd = lambda: torch.load(ckpt_path, map_location=device)["model"]
    add("pre.model_load", "pre", "Prétraitement (chargement checkpoint)", "cpu", none, lambda _: model.load_state_dict(sd()))
    add("pre.load_ply", "pre", "Prétraitement (lecture .ply)", "cpu", none, lambda _: load_sparse_tensor(CUR["file"], device))
    # ---------------- ENCODEUR ----------------
    enc = [(E.conv0, E.down0, E.block0, "x"), (E.conv1, E.down1, E.block1, "b0"), (E.conv2, E.down2, E.block2, "b1")]
    DOWNLAT = "Encodeur down + latent (regroupé)"      # regroupement : fenêtres courtes (< 0,5 s) à bas débit
    for k, (cv, dn, blk, src) in enumerate(enc):
        add(f"enc.{3*k+1:02d}_conv{k}",  "enc", "Encodeur conv", "gpu", fr(src), (lambda cv: lambda i: rE(cv(i)))(cv), [cv], inkey=src)
        add(f"enc.{3*k+2:02d}_down{k}",  "enc", DOWNLAT, "gpu", fr(f"h{k}"), (lambda dn: lambda i: rE(dn(i)))(dn), [dn], inkey=f"h{k}")
        add(f"enc.{3*k+3:02d}_block{k}_IRN", "enc", "Encodeur IRN (bloc = 3 unités)", "gpu", fr(f"a{k}"), (lambda blk: lambda i: blk(i))(blk), [blk], inkey=f"a{k}")
        add_irn_detail(f"enc.{3*k+3:02d}", "enc", blk, f"a{k}")
    add("enc.10_conv3_latent", "enc", DOWNLAT, "gpu", fr("b2"), lambda i: E.conv3(i), [E.conv3], inkey="b2")
    add("enc.11_sort",         "enc", "Tri des points", "mixed", const(S["y"]), lambda i: sort_spare_tensor(i))
    add("enc.12_entropy_enc",  "enc", "Codage entropique (torchac, CPU)", "cpu", const(S["y_sorted"]),
        lambda i: coder.feature_coder.encode(i.F), [model.entropy_bottleneck])
    add("enc.13_coords_tmc3",  "enc", "Coordonnées G-PCC tmc3 (CPU)", "cpu", const(S["y_sorted"]),
        lambda i: coder.coordinate_coder.encode((i.C // i.tensor_stride[0]).detach().cpu()[:, 1:]))
    # ---------------- DÉCODEUR ----------------
    add("dec.01_tmc3_decode+sort", "dec", "Coordonnées G-PCC tmc3 (CPU)", "cpu", none, lambda _: dec_coords(coder))
    add("dec.02_entropy_dec",      "dec", "Codage entropique (torchac, CPU)", "cpu", none, lambda _: coder.feature_coder.decode(), [model.entropy_bottleneck])
    add("dec.03_build_sparse",     "dec", "Construction SparseTensor", "mixed", const((S["yC"], S["yF"])),
        lambda p: ME.SparseTensor(features=p[1], coordinates=p[0] * 8, tensor_stride=8, device=device))
    blocks = [(D.up0, D.conv0, D.block0, D.conv0_cls), (D.up1, D.conv1, D.block1, D.conv1_cls), (D.up2, D.conv2, D.block2, D.conv2_cls)]
    for k, (up, cv, blk, cls) in enumerate(blocks):
        src = "y_dec" if k == 0 else f"p{k-1}"
        n0 = 4 + 5 * k
        add(f"dec.{n0:02d}_up{k}",   "dec", "Décodeur up",   "gpu", fr(src), (lambda up: lambda i: rD(up(i)))(up), [up], inkey=src)
        add(f"dec.{n0+1:02d}_conv{k}", "dec", "Décodeur conv", "gpu", fr(f"v{k}"), (lambda cv: lambda i: rD(cv(i)))(cv), [cv], inkey=f"v{k}")
        add(f"dec.{n0+2:02d}_block{k}_IRN", "dec", "Décodeur IRN (bloc = 3 unités)", "gpu", fr(f"u{k}"), (lambda blk: lambda i: blk(i))(blk), [blk], inkey=f"u{k}")
        add_irn_detail(f"dec.{n0+2:02d}", "dec", blk, f"u{k}")
        add(f"dec.{n0+3:02d}_classif{k}", "dec", "Décodeur classification", "gpu", fr(f"d{k}"), (lambda cls: lambda i: cls(i))(cls), [cls], inkey=f"d{k}")
        def setup_prune(n, k=k, cls=cls):
            out = []
            for _ in range(n):
                d = fresh(S[f"d{k}"]); out.append((d, cls(d)))
            return out
        add(f"dec.{n0+4:02d}_pruning{k}", "dec", "Décodeur pruning (top-k, passe par le CPU)", "mixed", setup_prune,
            (lambda k: lambda p: D.prune_voxel(p[0], p[1], S["nums"][k], None, False))(k))
    # ---------------- TOTAUX ----------------
    add("enc.TOTAL", "enc", "TOTAL", "mixed", fr("x"), lambda i: coder.encode(i))
    add("dec.TOTAL", "dec", "TOTAL", "mixed", none, lambda _: coder.decode(rho=1.0))
    return M

# ---------------------------- protocole ----------------------------
def calibrate(m):
    torch.cuda.synchronize()
    inp = m["setup"](1); m["run"](inp[0]); torch.cuda.synchronize(); del inp          # échauffement (non mesuré)
    gc.collect(); torch.cuda.empty_cache()
    a = torch.cuda.memory_allocated()
    inp = m["setup"](1); b = torch.cuda.memory_allocated()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); m["run"](inp[0]); torch.cuda.synchronize()
    t1 = time.perf_counter() - t0
    peak1 = (torch.cuda.max_memory_allocated() - b) / 2**20      # surcoût mémoire d'UN seul appel (allocateur PyTorch)
    del inp; gc.collect(); torch.cuda.empty_cache()
    cap = int(max(N_MIN, min(N_MAX, (MEM_BUDGET - peak1 * 2**20) // max(b - a, 1))))
    n = int(min(cap, max(N_MIN, math.ceil(TARGET_WINDOW_S / max(t1, 1e-4)))))
    return n, t1, peak1

def one_rep(m, n):
    inputs = m["setup"](n)
    torch.cuda.synchronize()
    with Meter() as mt:
        for inp in inputs:
            m["run"](inp)
    del inputs; gc.collect(); torch.cuda.empty_cache()
    return dict(time_s=mt.t / n, gpu_j=mt.gpu_j / n, gpu_w=mt.avg_w, cpu_j=mt.cpu_j / n,
                window_s=mt.t,
                temp_c=pynvml.nvmlDeviceGetTemperature(HANDLE, pynvml.NVML_TEMPERATURE_GPU),
                sm_mhz=pynvml.nvmlDeviceGetClockInfo(HANDLE, pynvml.NVML_CLOCK_SM))

def idle_power():
    """Repos 'à froid' (après IDLE_S s de sleep). Gardé comme analyse de SENSIBILITÉ uniquement (cf. p_wait)."""
    with Meter() as mt:
        time.sleep(IDLE_S)
    return mt.gpu_j / mt.t, pynvml.nvmlDeviceGetClockInfo(HANDLE, pynvml.NVML_CLOCK_SM)

def ci95(s):
    s = s.dropna(); n = len(s)
    return stats.t.ppf(0.975, n - 1) * s.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")

def summarize(raw, meta, p_idle, p_wait):
    """meta : index 'module' (ordre du pipeline), colonnes side/group/kind/params/detail/macs/n_in/order."""
    raw = raw.copy()
    kind = raw["module"].map(meta["kind"])
    # Énergie "active" = énergie carte - P_base * temps. P_base = puissance GPU en ATTENTE CHAUDE (mesurée pendant les
    # modules CPU purs : horloges restées hautes), pas le repos à froid (qui sous-estime le plancher réel).
    raw["gpu_active_j"] = np.where(kind == "cpu", np.nan, raw["gpu_j"] - p_wait * raw["time_s"])
    raw["gpu_active_cold_j"] = np.where(kind == "cpu", np.nan, raw["gpu_j"] - p_idle * raw["time_s"])   # sensibilité
    raw["energy_valid_j"] = np.where(kind == "cpu", np.nan, raw["gpu_j"])        # énergie interprétable (cpu -> NaN)
    raw["cpu_est_j"] = np.where(kind == "cpu", CPU_W * raw["time_s"], np.nan)    # ESTIMATION (vide si CPU_W absent)
    g = raw.groupby("module", sort=False)
    agg = pd.DataFrame({"n_calls_per_meas": g["n"].first(), "reps": g.size()})
    for col in ["time_s", "gpu_j", "energy_valid_j", "gpu_active_j", "gpu_active_cold_j", "gpu_w", "cpu_j", "cpu_est_j", "peak_mb", "sm_mhz"]:
        agg[col + "_mean"] = g[col].mean(); agg[col + "_std"] = g[col].std(ddof=1); agg[col + "_ci95"] = g[col].apply(ci95)
    agg["window_s"] = g["window_s"].mean()
    agg["reliable"] = agg["window_s"] >= RELIABLE_S
    agg = meta.join(agg, how="inner").sort_values("order")           # ORDRE DU PIPELINE (numéro de module)
    agg.index.name = "module"; agg = agg.reset_index()
    agg["detail"] = agg["detail"].astype(bool)
    agg["energy_status"] = agg["kind"].map({
        "gpu": "mesurée (GPU)",
        "mixed": "partielle (GPU seul, CPU non mesuré)",
        "cpu": "estimation (hypothèse CPU_W=%g W)" % CPU_W if CPU_W == CPU_W else "non mesurée (CPU, RAPL indisponible)"})
    agg["gmacs"] = agg["macs"] / 1e9
    agg["j_per_gmac"] = np.where(agg["kind"] == "gpu", agg["gpu_j_mean"] / agg["gmacs"], np.nan)
    keep = (agg["group"] != "TOTAL") & (~agg["detail"]) & (agg["side"] != "pre")
    for side in ["enc", "dec"]:
        m_gpu = keep & (agg["side"] == side) & (agg["kind"] == "gpu")      # POURCENTAGES D'ÉNERGIE : modules GPU uniquement
        for col, out in [("gpu_j_mean", "share_gpu_energy_pct"), ("gpu_active_j_mean", "share_gpu_active_pct"), ("time_s_mean", "share_time_gpu_pct")]:
            tot = agg.loc[m_gpu, col].clip(lower=0).sum()
            agg.loc[m_gpu, out] = 100 * agg.loc[m_gpu, col].clip(lower=0) / tot
        m_all = keep & (agg["side"] == side)                                # le TEMPS est valable pour tous les modules
        agg.loc[m_all, "share_time_all_pct"] = 100 * agg.loc[m_all, "time_s_mean"] / agg.loc[m_all, "time_s_mean"].sum()
    for col in ["share_gpu_energy_pct", "share_gpu_active_pct", "share_time_gpu_pct", "share_time_all_pct"]:
        if col not in agg: agg[col] = np.nan
    return agg

def group_summary(raw, meta, p_wait):
    """Regroupement par type de module (somme PAR RÉPÉTITION puis IC95) : réponse aux fenêtres < 0,5 s. GPU uniquement."""
    r = raw.merge(meta.reset_index()[["module", "side", "group", "kind", "detail", "order"]], on="module")
    r = r[(r.group != "TOTAL") & (~r.detail.astype(bool)) & (r.kind == "gpu")].copy()
    r["gpu_active_j"] = r["gpu_j"] - p_wait * r["time_s"]
    per = r.groupby(["side", "group", "rep"]).agg(time_s=("time_s", "sum"), gpu_j=("gpu_j", "sum"), gpu_active_j=("gpu_active_j", "sum")).reset_index()
    info = r.groupby(["side", "group"]).agg(n_modules=("module", "nunique"), window_min_s=("window_s", "min"), order=("order", "min")).reset_index()
    out = per.groupby(["side", "group"]).agg(time_s_mean=("time_s", "mean"), gpu_j_mean=("gpu_j", "mean"), gpu_active_j_mean=("gpu_active_j", "mean")).reset_index()
    for col in ["time_s", "gpu_j"]:
        out[col + "_ci95"] = per.groupby(["side", "group"])[col].apply(ci95).values
    out = out.merge(info, on=["side", "group"]).sort_values(["side", "order"])
    out["window_ok"] = out["window_min_s"] >= RELIABLE_S
    for side in ["enc", "dec"]:
        m = out.side == side
        out.loc[m, "share_gpu_energy_pct"] = 100 * out.loc[m, "gpu_j_mean"] / out.loc[m, "gpu_j_mean"].sum()
    return out

# --------- environnement, reproductibilité, granularité du capteur ---------
def _try(f, *a):
    try: return f(*a)
    except Exception: return None

def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()[:16]

def os_info():
    pretty = None
    try:
        for l in open("/etc/os-release"):
            if l.startswith("PRETTY_NAME="): pretty = l.split("=", 1)[1].strip().strip('"')
    except Exception: pass
    return dict(os=pretty, kernel=platform.release(), platform=platform.platform())

def git_info(path=PROJ):
    run = lambda *c: subprocess.check_output(["git", "-C", path] + list(c), stderr=subprocess.DEVNULL).decode().strip()
    d = dict(commit=_try(run, "rev-parse", "HEAD"), remote=_try(run, "config", "--get", "remote.origin.url"),
             modifications_locales=_try(run, "status", "--porcelain"))
    if d["commit"] is None:
        d["commit"] = "NON DISPONIBLE (archive sans .git) -> noter l'URL et le SHA du dépôt PCGCv2 d'origine"
    files = ["pcc_model.py", "coder.py", "data_utils.py", "test.py", "tmc3", "pc_error_d"] + [os.path.relpath(p, path) for p in sorted(glob.glob(path + "/ckpts/*.pth"))]
    d["sha256_16"] = {f: _sha(os.path.join(path, f)) for f in files if os.path.exists(os.path.join(path, f))}
    return d

def gpu_info():
    g = lambda f: _try(lambda: f(HANDLE))
    mw = lambda v: None if v is None else v / 1000.0
    name = pynvml.nvmlDeviceGetName(HANDLE); name = name.decode() if isinstance(name, bytes) else name
    drv = pynvml.nvmlSystemGetDriverVersion(); drv = drv.decode() if isinstance(drv, bytes) else drv
    return dict(gpu=name, driver=drv,
                power_limit_w=mw(g(pynvml.nvmlDeviceGetPowerManagementLimit)),
                power_limit_default_w=mw(g(pynvml.nvmlDeviceGetPowerManagementDefaultLimit)),
                power_limit_enforced_w=mw(g(pynvml.nvmlDeviceGetEnforcedPowerLimit)),
                max_sm_clock_mhz=_try(lambda: pynvml.nvmlDeviceGetMaxClockInfo(HANDLE, pynvml.NVML_CLOCK_SM)),
                max_mem_clock_mhz=_try(lambda: pynvml.nvmlDeviceGetMaxClockInfo(HANDLE, pynvml.NVML_CLOCK_MEM)),
                persistence_mode=g(pynvml.nvmlDeviceGetPersistenceMode),
                mem_total_mb=_try(lambda: pynvml.nvmlDeviceGetMemoryInfo(HANDLE).total / 2**20))

def sensor_granularity():
    """Granularité RÉELLE des capteurs NVML sous charge : période de rafraîchissement et plus petit pas d'énergie."""
    a = torch.randn(4096, 4096, device=device); ev = threading.Event()
    def burn():
        while not ev.is_set():
            for _ in range(20): torch.mm(a, a)
            torch.cuda.synchronize()
    th = threading.Thread(target=burn, daemon=True); th.start()
    ts, en, pw = [], [], []; t_end = time.perf_counter() + 2.0
    while time.perf_counter() < t_end:
        ts.append(time.perf_counter()); pw.append(pynvml.nvmlDeviceGetPowerUsage(HANDLE))
        en.append(pynvml.nvmlDeviceGetTotalEnergyConsumption(HANDLE) if HAS_COUNTER else 0)
        time.sleep(0.0005)
    ev.set(); th.join(); del a; torch.cuda.empty_cache()
    def stat(v):
        ts_, v_ = np.array(ts), np.array(v, dtype=float); idx = np.where(np.diff(v_) != 0)[0] + 1
        if len(idx) < 3: return dict(update_period_ms=float("nan"), n_changes=int(len(idx)), min_step=float("nan"))
        return dict(update_period_ms=1e3 * float(np.median(np.diff(ts_[idx]))), n_changes=int(len(idx)),
                    min_step=float(np.min(np.abs(np.diff(v_)[idx - 1]))))
    return dict(energy_counter_mJ=stat(en) if HAS_COUNTER else "indisponible", power_mW=stat(pw), poll_s=0.0005)

def env_info():
    cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][:1]
    d = dict(os_info()); d.update(gpu_info())
    d.update(cpu=cpu[0] if cpu else "?", n_cpu=os.cpu_count(),
             ram_gb=round(int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 2**20, 1),
             python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, minkowski=ME.__version__,
             numpy=np.__version__, pandas=pd.__version__, pynvml=getattr(pynvml, "__version__", "?"),
             gpu_energy_method="NVML total-energy counter" if HAS_COUNTER else "intégration de la puissance NVML (moins précis)",
             cpu_energy_method="RAPL" if HAS_RAPL else "NON MESURÉE (RAPL indisponible)",
             perimetre="carte GPU (NVML)" + (" + CPU package (RAPL)" if HAS_RAPL else " seulement ; CPU/RAM/machine NON inclus"),
             git=git_info(), quick=QUICK, rates=RATES, scenes=SCENES, dev_scenes=sorted(DEV_SCENES), n_repeat=N_REPEAT, n_pipe=N_PIPE,
             cpu_w_assumed=CPU_W, seed=SEED, target_window_s=TARGET_WINDOW_S, reliable_window_s=RELIABLE_S)
    return d

def mem_check(coder, x):
    """Mémoire GPU du pipeline complet : allocateur PyTorch vs driver (NVML), à comparer à 333 / 1273 Mo du papier."""
    out = {}
    for side in ("enc", "dec"):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        base = pynvml.nvmlDeviceGetMemoryInfo(HANDLE).used
        a0, r0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        with NvmlMemPoll() as mp:
            _ = coder.encode(x) if side == "enc" else coder.decode(rho=1.0)
            torch.cuda.synchronize()
        out[f"{side}_torch_peak_alloc_mb"] = (torch.cuda.max_memory_allocated() - a0) / 2**20
        out[f"{side}_torch_peak_reserved_mb"] = (torch.cuda.max_memory_reserved() - r0) / 2**20
        out[f"{side}_nvml_peak_delta_mb"] = (mp.peak - base) / 2**20
        out[f"{side}_nvml_peak_abs_mb"] = mp.peak / 2**20
        out[f"{side}_paper_mb"] = PAPER_MEM_MB[side]
        del _
    return out

# ----------- MÉTHODE 2 : sondes (hooks) dans le VRAI pipeline -----------
def pipeline_probe(model, coder, x, n_reps, scene, rate):
    """Exécute coder.encode / coder.decode réels (cartes de voisinage réutilisées comme en production) avec des sondes
    synchronisées sur chaque module ; énergie par fenêtre via un journal horodaté du compteur NVML."""
    E, D = model.encoder, model.decoder
    targets = []
    for k in range(3):
        targets += [(f"enc.{3*k+1:02d}_conv{k}", getattr(E, f"conv{k}")), (f"enc.{3*k+2:02d}_down{k}", getattr(E, f"down{k}")),
                    (f"enc.{3*k+3:02d}_block{k}_IRN", getattr(E, f"block{k}"))]
    targets.append(("enc.10_conv3_latent", E.conv3))
    for k in range(3):
        n0 = 4 + 5 * k
        targets += [(f"dec.{n0:02d}_up{k}", getattr(D, f"up{k}")), (f"dec.{n0+1:02d}_conv{k}", getattr(D, f"conv{k}")),
                    (f"dec.{n0+2:02d}_block{k}_IRN", getattr(D, f"block{k}")), (f"dec.{n0+3:02d}_classif{k}", getattr(D, f"conv{k}_cls"))]
    recs, st, handles, restores = [], {"rep": 0, "t0": {}, "pr": 0}, [], []
    def pre(name):
        def f(m, inp): torch.cuda.synchronize(); st["t0"][name] = time.perf_counter()
        return f
    def post(name):
        def f(m, inp, out): torch.cuda.synchronize(); recs.append((st["rep"], name, st["t0"][name], time.perf_counter()))
        return f
    def wrap(obj, attr, namefn):
        orig = getattr(obj, attr)
        def f(*a, **k):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r = orig(*a, **k)
            torch.cuda.synchronize(); recs.append((st["rep"], namefn(), t0, time.perf_counter()))
            return r
        setattr(obj, attr, f); restores.append((obj, attr))
    def prune_name():
        k = st["pr"]; st["pr"] += 1
        return f"dec.{4+5*k+4:02d}_pruning{k}"
    with torch.no_grad():                                   # échauffement (sans sondes)
        coder.encode(x); coder.decode(rho=1.0); torch.cuda.synchronize()
    totals = []
    try:
        for name, mod in targets:
            handles.append(mod.register_forward_pre_hook(pre(name))); handles.append(mod.register_forward_hook(post(name)))
        wrap(D, "prune_voxel", prune_name)
        wrap(coder.feature_coder, "encode", lambda: "enc.12_entropy_enc")
        wrap(coder.coordinate_coder, "encode", lambda: "enc.13_coords_tmc3")
        wrap(coder.coordinate_coder, "decode", lambda: "dec.01_tmc3_decode+sort")   # NB : ici tmc3 seul (le tri n'est pas inclus)
        wrap(coder.feature_coder, "decode", lambda: "dec.02_entropy_dec")
        with torch.no_grad(), PowerLog() as pl:
            for r in range(n_reps):
                st["rep"] = r; st["pr"] = 0
                torch.cuda.synchronize(); a = time.perf_counter(); coder.encode(x); torch.cuda.synchronize()
                totals.append((r, "enc.TOTAL", a, time.perf_counter()))
                st["pr"] = 0
                torch.cuda.synchronize(); a = time.perf_counter(); coder.decode(rho=1.0); torch.cuda.synchronize()
                totals.append((r, "dec.TOTAL", a, time.perf_counter()))
    finally:
        for h in handles: h.remove()
        for obj, attr in restores:
            try: delattr(obj, attr)
            except AttributeError: pass
    rows = [dict(scene=scene, rate=rate, rep=r, module=n, time_s=t1 - t0, gpu_j=pl.energy(t0, t1)) for r, n, t0, t1 in recs + totals]
    return pd.DataFrame(rows)

def save_csv(df, name, keys=("scene", "rate")):
    path = f"{OUT}/{name}"
    if APPEND and os.path.exists(path):
        old = pd.read_csv(path); keys = list(keys)
        new = set(map(tuple, df[keys].drop_duplicates().values))
        old = old[~old[keys].apply(tuple, axis=1).isin(new)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)

def find_scene(name):
    if "/" in name: return name if os.path.exists(name) else None
    c = sorted(glob.glob(f"/tmp/work/datasets/**/{name}*.ply", recursive=True))
    return c[0] if c else None

def main():
    info = env_info()
    info["sensor_granularity"] = sensor_granularity()
    t0 = time.perf_counter(); model = PCCModel().to(device).eval(); torch.cuda.synchronize()
    info["model_build_s"] = round(time.perf_counter() - t0, 3)
    ckpts = {os.path.basename(p).split("_")[0]: p for p in sorted(glob.glob("./ckpts/*.pth"))}
    t0 = time.perf_counter(); model.load_state_dict(torch.load(ckpts[RATES[0]], map_location=device)["model"]); torch.cuda.synchronize()
    info["ckpt_load_s_first"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(info, indent=1, ensure_ascii=False, default=str))
    json.dump(info, open(f"{OUT}/pcgcv2_modules_env.json", "w"), indent=1, ensure_ascii=False, default=str)
    all_raw, all_sum, all_grp, all_pipe, all_mem = [], [], [], [], []
    for scene in SCENES:
        path = find_scene(scene)
        if path is None:
            print(f"[AVERTISSEMENT] scène '{scene}' introuvable sous /tmp/work/datasets -> ignorée"); continue
        CUR["file"] = path
        t0 = time.perf_counter(); x = load_sparse_tensor(path, device); torch.cuda.synchronize()
        n_points = len(x); print(f"\n================ SCÈNE {scene} ({n_points} points, chargement {time.perf_counter()-t0:.2f} s) ================")
        for rate in RATES:
            print(f"\n######## {scene} / {rate} ########")
            model.load_state_dict(torch.load(ckpts[rate], map_location=device)["model"])
            coder = Coder(model=model, filename="energy_tmp")
            S = build_state(model, coder, x)
            n_latent = len(S["yC"])
            for k in range(3): S.pop(f"c{k}", None)
            S.pop("p2", None); gc.collect(); torch.cuda.empty_cache()
            M = make_modules(model, coder, S, ckpts[rate])
            meta = pd.DataFrame([{**{k: m[k] for k in ("params", "detail", "macs", "n_in", "side", "group", "kind")},
                                  "module": m["name"], "order": i} for i, m in enumerate(M)]).set_index("module")
            p_idle0, clk0 = idle_power(); print(f"Puissance GPU au repos à froid (début) : {p_idle0:.1f} W (SM {clk0} MHz)")
            plan, peaks = {}, {}
            for m in M:
                plan[m["name"]], _, peaks[m["name"]] = calibrate(m)
            print("Calibrage OK. Mesures (ordre aléatoire à chaque répétition)...")
            rows, order = [], list(range(len(M)))
            for r in range(N_REPEAT):
                random.shuffle(order)
                for i in order:
                    m = M[i]
                    try:
                        rec = one_rep(m, plan[m["name"]])
                    except (RuntimeError, MemoryError):
                        gc.collect(); torch.cuda.empty_cache()
                        plan[m["name"]] = max(2, plan[m["name"]] // 2)
                        print(f"  [mémoire] {m['name']} : nombre d'appels réduit à {plan[m['name']]}")
                        rec = one_rep(m, plan[m["name"]])
                    rec.update(rate=rate, module=m["name"], rep=r, n=plan[m["name"]]); rows.append(rec)
                print(f"  répétition {r+1}/{N_REPEAT} terminée")
            p_idle1, clk1 = idle_power(); print(f"Puissance GPU au repos à froid (fin)   : {p_idle1:.1f} W (SM {clk1} MHz)")
            raw = pd.DataFrame(rows); raw["peak_mb"] = raw["module"].map(peaks)
            raw["p_idle_start_w"] = p_idle0; raw["p_idle_end_w"] = p_idle1; raw["idle_sm_mhz"] = (clk0 + clk1) / 2
            p_idle = (p_idle0 + p_idle1) / 2
            cpu_names = set(meta.index[meta["kind"] == "cpu"])
            cpu_raw = raw[raw["module"].isin(cpu_names) & (raw["window_s"] >= RELIABLE_S)]
            p_wait = float(cpu_raw["gpu_w"].median()) if len(cpu_raw) else p_idle
            print(f"P_attente chaude (GPU pendant modules CPU) = {p_wait:.1f} W  | repos à froid = {p_idle:.1f} W  "
                  f"-> la différence ({p_wait - p_idle:.1f} W) est du plancher d'horloge, PAS de l'énergie de module")
            for df in (raw,): df.insert(0, "scene", scene); df.insert(1, "role", "reglage" if scene in DEV_SCENES else "test")
            summ = summarize(raw, meta, p_idle, p_wait); grp = group_summary(raw, meta, p_wait)
            for df in (summ, grp):
                df.insert(0, "rate", rate); df.insert(0, "scene", scene)
            summ["role"] = "reglage" if scene in DEV_SCENES else "test"; summ["n_points"] = n_points; summ["n_latent"] = n_latent
            summ["p_idle_cold_w"] = p_idle; summ["p_wait_hot_w"] = p_wait
            grp["role"] = summ["role"].iloc[0]
            all_raw.append(raw); all_sum.append(summ); all_grp.append(grp)
            mem = mem_check(coder, x); mem.update(scene=scene, rate=rate, n_points=n_points); all_mem.append(pd.DataFrame([mem]))
            print("Mémoire (Mo) :", {k: round(v, 1) for k, v in mem.items() if k.endswith("_mb")})
            if PIPE:
                print(f"Méthode 2 : sondes dans le pipeline réel ({N_PIPE} répétitions)...")
                all_pipe.append(pipeline_probe(model, coder, x, N_PIPE, scene, rate))
            save_csv(pd.concat(all_raw), "pcgcv2_modules_raw.csv"); save_csv(pd.concat(all_sum), "pcgcv2_modules_summary.csv")
            save_csv(pd.concat(all_grp), "pcgcv2_modules_groups.csv"); save_csv(pd.concat(all_mem), "pcgcv2_memory.csv")
            if all_pipe: save_csv(pd.concat(all_pipe), "pcgcv2_pipeline_raw.csv")
            vis = summ[~summ.detail & (summ.side != "pre")]
            print(vis[["module", "kind", "time_s_mean", "energy_valid_j_mean", "energy_status", "share_gpu_energy_pct", "reliable"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
            for side in ["enc", "dec"]:
                parts = summ[(summ.side == side) & (summ.group != "TOTAL") & (~summ.detail)]; tot = summ[summ.module == f"{side}.TOTAL"].iloc[0]
                print(f"[{side}] somme des modules isolés = {parts.time_s_mean.sum():.3f} s / {parts.gpu_j_mean.sum():.2f} J (énergie carte, tous modules) | "
                      f"{side}.TOTAL = {tot.time_s_mean:.3f} s / {tot.gpu_j_mean:.2f} J | GMACs (analytique) = {parts.gmacs.sum():.2f}")
            del S, M, coder; gc.collect(); torch.cuda.empty_cache()
        del x; gc.collect(); torch.cuda.empty_cache()
    print("\nFichiers : pcgcv2_modules_raw/summary/groups.csv, pcgcv2_pipeline_raw.csv, pcgcv2_memory.csv, pcgcv2_modules_env.json dans", OUT)

if __name__ == "__main__":
    main()