"""Metriques de qualite geometrique COMPLEMENTAIRES au PSNR D1 / D2 (on ne remplace pas le PSNR).

PCGCv2 ne code que la geometrie (pas de couleur) : les deux metriques ci-dessous n'utilisent que les coordonnees.

1. Plane-to-plane (similarite angulaire, Alexiou & Ebrahimi, ICME 2018)
   On compare l'ORIENTATION de la surface (les normales) entre l'original et le nuage teste.
   Pour chaque point : similarite = 1 - 2*theta/pi, theta = angle entre sa normale et celle du point le plus proche
   de l'autre nuage (0 <= theta <= pi/2). Moyenne sur tous les points, dans les deux sens ; on garde le PIRE sens
   (comme le PSNR symetrique de pc_error). 1 = surfaces identiques. Normales estimees par ACP sur les k plus
   proches voisins, avec la MEME methode pour les deux nuages.

2. SSIM par projection (metrique "image", proche de ce que voit l'oeil)
   On photographie les deux nuages sous 6 angles (avant / arriere sur chaque axe) en cartes de profondeur
   (chaque pixel = profondeur du point le plus proche de la camera), puis on compare les images avec le SSIM
   (Wang et al. 2004, fenetre gaussienne sigma = 1,5). Le score est la moyenne du SSIM sur les pixels occupes par
   au moins un des deux nuages (le fond vide n'est pas compte), puis la moyenne des 6 vues. 1 = images identiques.
   Un trou dans la surface laisse voir la surface de derriere (saut de profondeur) : le SSIM le penalise fortement.
   * ssim_proj    : vues a pleine resolution (1 voxel = 1 pixel), tres sensible aux trous ;
   * ms_ssim_proj : version MULTI-ECHELLE simplifiee = moyenne du SSIM sur les vues reduites x1, x2, x4, x8
     (reduction = profondeur minimale de chaque bloc, comme si l'on regardait l'objet de plus loin).
     Ce n'est pas le MS-SSIM officiel (pas de ponderation par echelle) mais il en suit l'idee.

Utilisation :
    ref = Reference(P_original)          # une fois par scene (normales + vues de l'original mises en cache)
    m   = ref.evaluate(P_teste)          # dict : p2plane, p2plane_ref2dec, p2plane_dec2ref, ssim_proj, ms_ssim_proj
Seulement numpy + scipy (aucune installation supplementaire).
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter

K_NORMALS = 20          # voisins pour l'ACP des normales
SSIM_SIGMA = 1.5        # fenetre gaussienne du SSIM (valeur standard)
MS_SCALES = (1, 2, 4, 8)  # echelles de la version multi-echelle
CHUNK = 200_000         # traitement par blocs (limite la memoire)


def _clean(P):
    """Coordonnees entieres uniques (float64)."""
    return np.unique(np.rint(np.asarray(P, np.float64)), axis=0)


def normals_pca(P, k=K_NORMALS, tree=None):
    """Normale de chaque point = vecteur propre de la plus petite valeur propre de la covariance des k voisins."""
    tree = tree if tree is not None else cKDTree(P)
    k = min(k, len(P)); N = np.empty((len(P), 3))
    for i in range(0, len(P), CHUNK):
        _, idx = tree.query(P[i:i + CHUNK], k=k, workers=-1)
        X = P[idx]; X = X - X.mean(1, keepdims=True)
        _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
        N[i:i + CHUNK] = v[:, :, 0]
    return N


def _angular_similarity(nA, nB):
    cos = np.clip(np.abs(np.einsum("ni,ni->n", nA, nB)), 0.0, 1.0)
    return 1.0 - 2.0 * np.arccos(cos) / np.pi


def _depth_views(P, lo, ext):
    """6 cartes de profondeur cadrees sur la boite englobante de l'original. Fond = ext[axe] (plus loin que tout)."""
    Q = np.clip(np.rint(P - lo).astype(np.int64), 0, ext - 1)
    views = []
    for ax in range(3):
        u, v = [a for a in range(3) if a != ax]
        bg = float(ext[ax])
        for front in (True, False):
            d = Q[:, ax] if front else (ext[ax] - 1 - Q[:, ax])
            img = np.full((ext[u], ext[v]), bg)
            np.minimum.at(img, (Q[:, u], Q[:, v]), d.astype(np.float64))
            views.append((img, bg))
    return views


def _min_pool(img, bg, f):
    """Reduit l'image d'un facteur f : chaque bloc f x f garde la profondeur la plus proche de la camera."""
    if f == 1: return img
    h, w = img.shape; H, W = -(-h // f) * f, -(-w // f) * f
    z = np.full((H, W), bg); z[:h, :w] = img
    return z.reshape(H // f, f, W // f, f).min((1, 3))


def _ssim_map(a, b, L, sigma=SSIM_SIGMA):
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    g = lambda z: gaussian_filter(z, sigma, truncate=3.5)
    ma, mb = g(a), g(b)
    saa, sbb, sab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return ((2 * ma * mb + C1) * (2 * sab + C2)) / ((ma * ma + mb * mb + C1) * (saa + sbb + C2))


class Reference:
    """Nuage original : normales et vues de profondeur calculees une seule fois."""

    def __init__(self, P, k=K_NORMALS):
        self.P = _clean(P); self.k = k
        self.tree = cKDTree(self.P)
        self.N = normals_pca(self.P, k, self.tree)
        self.lo = self.P.min(0)
        self.ext = (self.P.max(0) - self.lo + 1).astype(np.int64)
        self.views = _depth_views(self.P, self.lo, self.ext)
        self.pooled = {f: [_min_pool(a, bg, f) for a, bg in self.views] for f in MS_SCALES}

    def plane_to_plane(self, P, tree=None):
        tree = tree if tree is not None else cKDTree(P)
        nP = normals_pca(P, self.k, tree)
        _, j = tree.query(self.P, k=1, workers=-1)          # original -> teste (revele les trous)
        s_ref2dec = float(_angular_similarity(self.N, nP[j]).mean())
        _, i = self.tree.query(P, k=1, workers=-1)          # teste -> original
        s_dec2ref = float(_angular_similarity(nP, self.N[i]).mean())
        return min(s_ref2dec, s_dec2ref), s_ref2dec, s_dec2ref

    def ssim_projection(self, P):
        """Renvoie (SSIM a pleine resolution, SSIM multi-echelle) moyennes sur les 6 vues."""
        views = _depth_views(P, self.lo, self.ext)
        per_scale = {}
        for f in MS_SCALES:
            scores = []
            for a, (b, bg) in zip(self.pooled[f], views):
                b = _min_pool(b, bg, f); fg = (a < bg) | (b < bg)
                scores.append(float(_ssim_map(a, b, bg)[fg].mean()))
            per_scale[f] = float(np.mean(scores))
        return per_scale[1], float(np.mean(list(per_scale.values())))

    def evaluate(self, P):
        P = _clean(P)
        p2p, r2d, d2r = self.plane_to_plane(P)
        ss1, ms = self.ssim_projection(P)
        return dict(p2plane=p2p, p2plane_ref2dec=r2d, p2plane_dec2ref=d2r, ssim_proj=ss1, ms_ssim_proj=ms)
