"""Post-traitement v2 pour PCGCv2 + scaling_factor : SUR-ECHANTILLONNAGE GUIDE PAR PLAN LOCAL, nombre de points cible.

Pourquoi l'ancienne methode (A1 nettoyage + A2 points milieux) plafonne :
  * elle ajoute des points "entre" voisins sans savoir lesquels existent vraiment -> trop de points pour s = 0.5 / 0.25
    (985 k et 1,30 M au lieu de 757 k), D1 progresse peu et D2 presque pas ;
  * elle garde les points decodes, qui sont sur la grille 1/s et donc decales jusqu'a 0,5/s voxel de la surface.

Idee v2 : un voxel decode v (grille reduite) provient d'un ou plusieurs voxels originaux u tels que round(u*s) = v.
On enumere ces candidats (la "preimage" de v) ; sans erreur du codec, le nuage original y est ENTIEREMENT contenu.
Le probleme devient une classification (quels candidats sont occupes ?), exactement comme l'upscaling de PCGCv2
(classification binaire + top-k avec le nombre de points connu). Score = distance au plan local (ACP des voxels decodes
voisins). Selection = meilleur candidat de chaque voxel decode (forcement occupe) + top-(N - |V|) global.
N = nombre de points originaux : transmis (32 bits, ~4e-5 bpp) ou estime N = ratio(s) * |V| / s^2 (ratio calibre en validation).

Deux implementations :
  * CPU numpy/scipy : plane_upsample (voisins kd-tree) et plane_upsample_grid (voisinage cubique par hachage)
  * GPU torch      : plane_upsample_grid_torch (meme algorithme que plane_upsample_grid, tout reste sur le GPU)
"""
import math
import numpy as np
from scipy.spatial import cKDTree


def _eigh_chunked(C, chunk=1 << 20):
    """torch.linalg.eigh par blocs (~1 million de matrices 3x3) : le solveur GPU (cusolver syevjBatched) refuse
    les lots trop grands (CUSOLVER_STATUS_INVALID_VALUE vers 2 millions de matrices, vu sur soldier s = 0.5).
    Sur Owlii il y a jusqu'a ~6 millions de candidats. Resultat identique (chaque matrice est independante)."""
    import torch
    if C.shape[0] <= chunk:
        return torch.linalg.eigh(C)
    ws, vs = zip(*(torch.linalg.eigh(C[i:i + chunk]) for i in range(0, C.shape[0], chunk)))
    return torch.cat(ws), torch.cat(vs)

# Hyper-parametres choisis sur la forme de VALIDATION (sim_best_params.json) ; a re-choisir sur VOS scenes de validation.
# iters = 2 : une passe de raffinement a pleine resolution (plans re-estimes sur les points retenus, cube (2*r2+1)^3).
# Simulation : +1,0 dB (s=0.75) et +0,7 dB (s=0.5) ; DEGRADE s=0.25 (voisinage trop petit vs espacement 4) -> iters=1.
DEFAULT_PARAMS = {0.75: dict(kd_k=16, grid_r=2, ratio=0.856, iters=2, r2=2),
                  0.5:  dict(kd_k=16, grid_r=1, ratio=0.738, iters=2, r2=2),
                  0.25: dict(kd_k=12, grid_r=1, ratio=0.650, iters=1, r2=2)}


def params_for(s, table=None):
    t = table or DEFAULT_PARAMS
    return t[min(t, key=lambda x: abs(float(x) - s))]


def to_scaled(P0, s):
    """Coordonnees decodees remises a l'echelle (round(v/s)) -> grille reduite v (exact pour s <= 1)."""
    return np.rint(np.asarray(P0, np.float64) * s).astype(np.int64)


def _key(P):
    P = np.asarray(P, np.int64) + 4096
    return (P[:, 0] << 26) | (P[:, 1] << 13) | P[:, 2]


def preimage(V, s):
    """Candidats u (grille originale) avec round(u*s) == v pour v dans V. Renvoie (U, parent) ; parent est trie."""
    V = np.asarray(V, np.int64)
    m = int(math.ceil(1.0 / s)) + 1
    lo = np.ceil((V - 0.5) / s - 1e-9).astype(np.int64)
    hi = np.floor((V + 0.5) / s + 1e-9).astype(np.int64)
    ax = lo[:, :, None] + np.arange(m)[None, None, :]                  # (n,3,m)
    ok = (ax <= hi[:, :, None]) & (np.rint(ax * s) == V[:, :, None])   # meme arrondi que torch.round (au pair)
    M = ok[:, 0, :, None, None] & ok[:, 1, None, :, None] & ok[:, 2, None, None, :]
    i, a, b, c = np.nonzero(M)
    U = np.stack([ax[i, 0, a], ax[i, 1, b], ax[i, 2, c]], 1)
    return U, i


def _cov_to_normal(m, E):
    n = len(m); C = np.empty((n, 3, 3), np.float32)
    C[:, 0, 0], C[:, 1, 1], C[:, 2, 2] = E[:, 0], E[:, 1], E[:, 2]
    C[:, 0, 1] = C[:, 1, 0] = E[:, 3]; C[:, 0, 2] = C[:, 2, 0] = E[:, 4]; C[:, 1, 2] = C[:, 2, 1] = E[:, 5]
    C -= (m[:, :, None] * m[:, None, :]).astype(np.float32)
    w, v = np.linalg.eigh(C)
    return v[:, :, 0], w                                               # normale = vecteur propre de la plus petite valeur propre


def local_planes(X, k=16):
    """Centroide + normale par ACP sur les k plus proches voisins (kd-tree)."""
    X = np.asarray(X)
    _, idx = cKDTree(X).query(X, k=k, workers=-1)
    N = (X[idx] - X[:, None, :]).astype(np.float32)                    # coordonnees relatives : pas de perte de precision
    x, y, z = N[..., 0], N[..., 1], N[..., 2]
    m = N.mean(1)
    E = np.stack([(x * x).mean(1), (y * y).mean(1), (z * z).mean(1), (x * y).mean(1), (x * z).mean(1), (y * z).mean(1)], 1)
    nrm, w = _cov_to_normal(m, E)
    return X + m, nrm, w


def grid_planes(V, r=1):
    """Centroide + normale par ACP sur le voisinage cubique (2r+1)^3 (cles triees + searchsorted)."""
    V = np.asarray(V, np.int64)
    ks = np.sort(_key(V)); n = len(V)
    cnt = np.zeros(n, np.float32); S1 = np.zeros((n, 3), np.float32); S2 = np.zeros((n, 6), np.float32)
    rr = np.arange(-r, r + 1)
    for o in np.stack(np.meshgrid(rr, rr, rr, indexing="ij"), -1).reshape(-1, 3):
        q = _key(V + o); pos = np.minimum(np.searchsorted(ks, q), n - 1)
        hit = (ks[pos] == q).astype(np.float32)
        cnt += hit; S1 += hit[:, None] * o
        S2 += hit[:, None] * np.array([o[0]*o[0], o[1]*o[1], o[2]*o[2], o[0]*o[1], o[0]*o[2], o[1]*o[2]], np.float32)
    m = S1 / cnt[:, None]; E = S2 / cnt[:, None]
    nrm, w = _cov_to_normal(m, E)
    return V + m, nrm, w


def planes_at(Q, Y, r):
    """Plan local autour de chaque point de Q (pleine resolution), estime sur les points de Y dans le cube (2r+1)^3.
    Renvoie la distance de chaque point de Q a son plan."""
    ks = np.sort(_key(Y)); n = len(Y); m = len(Q)
    cnt = np.zeros(m, np.float32); S1 = np.zeros((m, 3), np.float32); S2 = np.zeros((m, 6), np.float32)
    rr = np.arange(-r, r + 1)
    for o in np.stack(np.meshgrid(rr, rr, rr, indexing="ij"), -1).reshape(-1, 3):
        q = _key(Q + o); pos = np.minimum(np.searchsorted(ks, q), n - 1)
        hit = (ks[pos] == q).astype(np.float32)
        cnt += hit; S1 += hit[:, None] * o
        S2 += hit[:, None] * np.array([o[0]*o[0], o[1]*o[1], o[2]*o[2], o[0]*o[1], o[0]*o[2], o[1]*o[2]], np.float32)
    cnt = np.maximum(cnt, 1); m_ = S1 / cnt[:, None]; E = S2 / cnt[:, None]
    nrm, _ = _cov_to_normal(m_, E)
    return np.abs(np.einsum("ni,ni->n", -m_, nrm))


def _select(score, parent, n_par, n_target):
    """1 meilleur candidat par voxel decode + les (n_target - n_par) meilleurs restants. parent est trie."""
    starts = np.flatnonzero(np.r_[True, parent[1:] != parent[:-1]])
    seg_min = np.minimum.reduceat(score, starts)
    is_min = score == np.repeat(seg_min, np.diff(np.r_[starts, len(score)]))
    cand = np.flatnonzero(is_min)
    first = cand[np.r_[True, parent[cand[1:]] != parent[cand[:-1]]]]   # premier ex-aequo de chaque segment
    keep = np.zeros(len(score), bool); keep[first] = True
    extra = int(n_target) - len(first)
    if extra > 0:
        rest = np.flatnonzero(~keep); extra = min(extra, len(rest))
        keep[rest[np.argpartition(score[rest], extra - 1)[:extra]]] = True
    return keep


def _n_target(n_target, V, s, ratio):
    return int(n_target) if n_target is not None else int(round(ratio * len(V) / s ** 2))


def plane_upsample(P0, s, n_target=None, k=None, ratio=None):
    """CPU, voisins kd-tree. P0 : nuage decode remis a l'echelle (entiers). n_target=None -> N estime."""
    P0 = np.asarray(P0, np.int64)
    if s >= 1: return P0
    p = params_for(s); k = k or p["kd_k"]; ratio = ratio or p["ratio"]
    V = to_scaled(P0, s)
    U, parent = preimage(V, s)
    mu, nrm, _ = local_planes(V, k)                                    # plans sur la grille reduite
    score = np.abs(np.einsum("ni,ni->n", U - mu[parent] / s, nrm[parent]))
    return U[_select(score, parent, len(V), _n_target(n_target, V, s, ratio))]


def plane_upsample_grid(P0, s, n_target=None, r=None, ratio=None):
    """CPU, voisinage cubique (reference numpy de la version GPU)."""
    P0 = np.asarray(P0, np.int64)
    if s >= 1: return P0
    p = params_for(s); r = r or p["grid_r"]; ratio = ratio or p["ratio"]
    V = to_scaled(P0, s)
    U, parent = preimage(V, s)
    mu, nrm, _ = grid_planes(V, r)
    score = np.abs(np.einsum("ni,ni->n", U - mu[parent] / s, nrm[parent]))
    nt = _n_target(n_target, V, s, ratio)
    keep = _select(score, parent, len(V), nt)
    for _ in range(p.get("iters", 1) - 1):                             # raffinement a pleine resolution
        keep = _select(planes_at(U, U[keep], p.get("r2", 2)), parent, len(V), nt)
    return U[keep]


# =============================== version GPU (torch >= 1.12) ===============================
def plane_upsample_grid_torch(P0, s, n_target=None, r=None, ratio=None):
    """Meme algorithme que plane_upsample_grid, entierement sur le GPU. P0 : tenseur entier (N,3) sur le GPU
    (ex. out.C[:, 1:] apres remise a l'echelle). Renvoie un tenseur long (M,3) sur le meme device."""
    import torch
    with torch.no_grad():
        P0 = P0.long()
        if s >= 1: return P0
        p = params_for(s); r = r or p["grid_r"]; ratio = ratio or p["ratio"]
        dev = P0.device
        V = torch.round(P0.double() * s).long()
        key = lambda P: ((P[:, 0] + 4096) * 8192 + (P[:, 1] + 4096)) * 8192 + (P[:, 2] + 4096)
        # --- preimage ---
        m = int(math.ceil(1.0 / s)) + 1
        Vf = V.double()
        lo = torch.ceil((Vf - 0.5) / s - 1e-9).long(); hi = torch.floor((Vf + 0.5) / s + 1e-9).long()
        ax = lo[:, :, None] + torch.arange(m, device=dev)[None, None, :]
        ok = (ax <= hi[:, :, None]) & (torch.round(ax.double() * s).long() == V[:, :, None])
        M = ok[:, 0, :, None, None] & ok[:, 1, None, :, None] & ok[:, 2, None, None, :]
        i, a, b, c = M.nonzero(as_tuple=True)
        U = torch.stack([ax[i, 0, a], ax[i, 1, b], ax[i, 2, c]], 1)
        parent = i
        # --- plans locaux (voisinage cubique) ---
        n = V.shape[0]
        ks, _ = torch.sort(key(V))
        cnt = torch.zeros(n, device=dev); S1 = torch.zeros(n, 3, device=dev); S2 = torch.zeros(n, 6, device=dev)
        rr = torch.arange(-r, r + 1, device=dev)
        offs = torch.stack(torch.meshgrid(rr, rr, rr, indexing="ij"), -1).reshape(-1, 3)
        for o in offs:
            q = key(V + o)
            pos = torch.searchsorted(ks, q).clamp_(max=n - 1)
            hit = (ks[pos] == q).float()
            of = o.float()
            cnt += hit; S1 += hit[:, None] * of
            S2 += hit[:, None] * torch.stack([of[0] * of[0], of[1] * of[1], of[2] * of[2], of[0] * of[1], of[0] * of[2], of[1] * of[2]])
        mm = S1 / cnt[:, None]; E = S2 / cnt[:, None]
        C = torch.stack([torch.stack([E[:, 0], E[:, 3], E[:, 4]], 1),
                         torch.stack([E[:, 3], E[:, 1], E[:, 5]], 1),
                         torch.stack([E[:, 4], E[:, 5], E[:, 2]], 1)], 1) - mm[:, :, None] * mm[:, None, :]
        _, vec = _eigh_chunked(C)
        nrm = vec[:, :, 0]
        mu = (V.float() + mm) / s
        score = ((U.float() - mu[parent]) * nrm[parent]).sum(1).abs()
        # --- selection ---
        nt = int(n_target) if n_target is not None else int(round(ratio * n / s ** 2))

        def select(score):
            seg_min = torch.full((n,), float("inf"), device=dev).scatter_reduce(0, parent, score, reduce="amin", include_self=True)
            idx = torch.arange(score.shape[0], device=dev)
            is_min = score == seg_min[parent]
            first = torch.full((n,), score.shape[0], dtype=torch.long, device=dev).scatter_reduce(
                0, parent[is_min], idx[is_min], reduce="amin", include_self=True)
            first = first[first < score.shape[0]]
            keep = torch.zeros(score.shape[0], dtype=torch.bool, device=dev); keep[first] = True
            extra = min(nt - first.shape[0], int((~keep).sum()))
            if extra > 0:
                sc = score.masked_fill(keep, float("inf"))
                keep[torch.topk(sc, extra, largest=False).indices] = True
            return keep

        def planes_at_t(Q, Y, rq):
            ksY, _ = torch.sort(key(Y)); nY = Y.shape[0]; m_ = Q.shape[0]
            c = torch.zeros(m_, device=dev); T1 = torch.zeros(m_, 3, device=dev); T2 = torch.zeros(m_, 6, device=dev)
            rq_ = torch.arange(-rq, rq + 1, device=dev)
            for o in torch.stack(torch.meshgrid(rq_, rq_, rq_, indexing="ij"), -1).reshape(-1, 3):
                q = key(Q + o)
                pos = torch.searchsorted(ksY, q).clamp_(max=nY - 1)
                hit = (ksY[pos] == q).float(); of = o.float()
                c += hit; T1 += hit[:, None] * of
                T2 += hit[:, None] * torch.stack([of[0] * of[0], of[1] * of[1], of[2] * of[2], of[0] * of[1], of[0] * of[2], of[1] * of[2]])
            c = c.clamp(min=1); mq = T1 / c[:, None]; Eq = T2 / c[:, None]
            Cq = torch.stack([torch.stack([Eq[:, 0], Eq[:, 3], Eq[:, 4]], 1),
                              torch.stack([Eq[:, 3], Eq[:, 1], Eq[:, 5]], 1),
                              torch.stack([Eq[:, 4], Eq[:, 5], Eq[:, 2]], 1)], 1) - mq[:, :, None] * mq[:, None, :]
            _, vq = _eigh_chunked(Cq)
            return (-mq * vq[:, :, 0]).sum(1).abs()

        keep = select(score)
        for _ in range(p.get("iters", 1) - 1):                         # raffinement a pleine resolution
            keep = select(planes_at_t(U, U[keep], p.get("r2", 2)))
        return U[keep]
