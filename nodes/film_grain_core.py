"""
Grain de film : calcul pur (torch + numpy), sans ComfyUI.

Principe, "negatif virtuel" : l'image affichee est ramenee a la densite d'une
pellicule, le grain est ajoute la, couche par couche, puis on revient a
l'affichage. Le grain ne se pose pas sur l'image : il la module.
  - force selon le ton : granularite publiee par le fabricant (rms, ouverture
    ronde de 48 um), voir FILMS ;
  - taille : en micrometres sur la pellicule. Le bruit est tire par pixel avec
    la variance que la pellicule a sur la surface de ce pixel, puis flou de
    somme 1 : meme aspect quelle que soit la definition, sans correction ;
  - retour a l'affichage en logit de la lumiere : le noir et le blanc purs
    restent intacts, rien n'est ecrete.

Mesure et suppose. Publie : granularite, courbes de densite, format. Suppose :
contraste de l'affichage (SLOPE), rayon des nuages de colorant (non publie),
part de gros grain selon le ton, melange des couleurs (chroma).
"""

import math
import zlib
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

LEVELS = 1025                              # pas des tables, sur la valeur affichee 0-1
APERTURE = math.sqrt(math.pi * 24.0 ** 2)  # racine de la surface de mesure (48 um), en um
SLOPE = 4.3                                # logit de la lumiere par unite de log d'exposition : contraste 1,5 au gris 18 %
GREY = math.log(0.18 / 0.82)
LUMA = (0.2126, 0.7152, 0.0722)
_LUMA_RMS = math.sqrt(sum(w * w for w in LUMA))    # rms de la luminance de trois couches independantes de rms 1

# Kodak VISION3 500T 5219, publication H-1-5219t, "Diffuse rms Granularity Curves",
# lues sur le graphique (a quelques % pres). Log d'exposition relative 0 a 5, pas
# de 0,25 ; densite au-dessus du voile (x 1000) et granularite sigma D (x 10000).
_E = np.arange(21) * 0.25
_VISION3_500T = (
    ((0, 7, 13, 20, 27, 70, 195, 340, 451, 594, 738, 877, 1015, 1138, 1261, 1377, 1493, 1592, 1690, 1745, 1799),
     (55, 56, 57, 57, 67, 89, 106, 91, 74, 69, 64, 60, 64, 64, 60, 60, 57, 54, 52, 51, 55), 0.560),          # rouge
    ((0, 2, 5, 7, 27, 75, 212, 381, 538, 707, 875, 1010, 1145, 1306, 1466, 1611, 1755, 1868, 1980, 2046, 2112),
     (73, 74, 75, 80, 95, 127, 138, 114, 93, 90, 77, 71, 75, 81, 83, 80, 76, 71, 67, 62, 58), 0.606),         # vert
    ((0, 0, 0, 19, 53, 113, 217, 374, 550, 703, 856, 995, 1133, 1290, 1447, 1576, 1705, 1811, 1917, 1993, 2069),
     (271, 274, 277, 275, 296, 310, 313, 294, 240, 206, 192, 191, 198, 202, 200, 193, 166, 150, 133, 118, 103), 0.583),  # bleu
)
_E_GREY = 2.45                             # exposition du gris 18 % sur cette echelle

# Grain "Super 35 mm" regle a 0,6 dans la scene Blender d'ENSO, mesure sur 9 gris
# en 3072 x 1728 (2026-12-29) : rms de la luminance en niveaux sur 255, et ecart
# de couleur des canaux rapporte a cette luminance. _ENSO_GAIN : recale sur deux
# images du film (orange et bleue), ou Blender en met un peu plus que sur les gris.
_ENSO_GAIN = 1.08
_ENSO = ((8, 20, 40, 70, 110, 160, 210, 240),
         (1.395, 1.576, 1.736, 2.050, 2.298, 2.073, 0.942, 0.345),
         (0.501, 0.494, 0.323, 0.245, 0.228, 0.135, 0.124, 0.124))


@dataclass(frozen=True)
class Layer:
    amp: np.ndarray       # ecart type en logit, rapporte a une surface de 1 um x 1 um
    coarse: np.ndarray    # part de la variance portee par le gros grain, 0-1
    radius: tuple         # rayon (ecart type, um) du grain fin et du gros grain


@dataclass(frozen=True)
class Film:
    width: float          # largeur du cadre, mm
    layers: tuple         # 3 couches (rouge, vert, bleu), ou 1 (noir et blanc)
    chroma: np.ndarray = field(default_factory=lambda: np.zeros(LEVELS))   # part de couleur a color = 1
    shared: bool = False  # vrai : un meme dessin de grain, dose dans chaque canal selon son propre ton


def _scales():
    v = np.linspace(0.0, 1.0, LEVELS)
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    lin = np.clip(lin, 1e-7, 1 - 1e-7)
    return v, lin, np.log(lin / (1 - lin)) - GREY


def _vision3_500t():
    _, _, logit = _scales()
    fine_e = np.linspace(0, 5, 2001)
    layers = []
    for (dens, sigma, gamma), scale in zip(_VISION3_500T, (1.05, 1.0, 1.25)):    # couche bleue : plus gros grain
        d = np.interp(fine_e, _E, np.array(dens) / 1000) + 1e-6 * fine_e         # strictement croissante
        grey = np.interp(_E_GREY, fine_e, d)
        e = np.interp(grey + logit * gamma / SLOPE, d, fine_e)
        coarse = 0.15 + 0.7 / (1 + np.exp((e - 2.1) / 0.35))                     # couche rapide : ombres surtout
        layers.append(Layer(np.interp(e, _E, np.array(sigma) / 10000) * SLOPE / gamma * APERTURE,
                            coarse, (3.6 * scale, 7.2 * scale)))
    return Film(24.89, tuple(layers), np.full(LEVELS, 0.35))


def _tri_x_400():
    # rms 17 a densite nette 1, contraste 0,56 (Kodak F-4017). Entre les deux :
    # granularite en racine de la densite, comme un argentique classique.
    _, _, logit = _scales()
    d = np.clip(0.66 + logit * 0.56 / SLOPE, 0, 2.2)
    return Film(36.0, (Layer(0.017 * np.sqrt(d + 0.03) * SLOPE / 0.56 * APERTURE, 0.35 + 0.4 * np.exp(-d / 0.5), (4.0, 8.0)),))


def _velvia_100():
    # rms 8 a densite 1 (Fujifilm AF3-202E). Diapositive : l'image EST le film,
    # aucun tirage n'amplifie son grain. La mesure est visuelle : repartie sur
    # trois couches independantes.
    _, lin, _ = _scales()
    d = -np.log10(np.maximum(lin, 1e-4))
    amp = 0.008 * np.minimum(np.sqrt(d), 1.3) / _LUMA_RMS * math.log(10) / np.maximum(1 - lin, 0.02) * APERTURE
    return Film(36.0, tuple(Layer(amp, np.full(LEVELS, 0.25), (3.2 * k, 6.0 * k)) for k in (1.05, 1.0, 1.25)),
                np.full(LEVELS, 0.35))


def _enso():
    v, lin, _ = _scales()
    tones, rms, tint = (np.array(x, dtype=float) for x in _ENSO)
    x = np.clip(v * 255, tones[0], tones[-1])
    slope = np.interp(x / 255, v, np.gradient(v, lin) * lin * (1 - lin))         # valeur affichee par unite de logit
    pitch = 24.89 * 1000 / 3072                                                 # um par pixel a la mesure
    radius, coarse = (3.63, 7.83), 0.87
    seen = math.sqrt((1 - coarse) * _kernel_energy(radius[0] / pitch) ** 2 + coarse * _kernel_energy(radius[1] / pitch) ** 2)
    amp = _ENSO_GAIN * np.interp(x, tones, rms) / 255 / slope / seen / _LUMA_RMS * pitch
    return Film(24.89, tuple(Layer(amp, np.full(LEVELS, coarse), radius) for _ in LUMA),
                np.interp(x, tones, tint) / 1.262, shared=True)                 # 1,262 : ecart de couleur de trois couches independantes


# --- noyaux ---------------------------------------------------------------------

def _taps(sigma):
    n = max(1, math.ceil(sigma * 3.5 + 0.5))
    def cdf(t):
        return math.erf(t / (sigma * math.sqrt(2)))
    k = [(cdf(i + 0.5) - cdf(i - 0.5)) / 2 for i in range(-n, n + 1)]
    total = sum(k)
    return [x / total for x in k]


@lru_cache(maxsize=256)
def _kernel(sigma):
    """
    Noyau gaussien discret de somme 1, dont la variance laissee est celle du
    grain continu moyenne sur la surface du pixel. Un grain plus petit que le
    pixel faiblit donc comme sur un vrai scan.
    """
    if sigma > 0.02:
        q = math.sqrt(2) * sigma                                                # integrale du triangle x gaussienne
        target = math.erf(1 / (q * math.sqrt(2))) - q * math.sqrt(2 / math.pi) * (1 - math.exp(-1 / (2 * q * q)))
    else:
        target = 1.0
    lo, hi = 0.02, sigma + 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(x * x for x in _taps(mid)) > target else (lo, mid)
    return tuple(_taps((lo + hi) / 2))


def _kernel_energy(sigma):
    return sum(x * x for x in _kernel(sigma))


FILMS = {
    "Kodak Vision3 500T": _vision3_500t,
    "Kodak Tri-X 400": _tri_x_400,
    "Fuji Velvia 100": _velvia_100,
    "ENSO Super 35": _enso,
}


@lru_cache(maxsize=None)
def film(name):
    if name not in FILMS:
        raise ValueError(f"film grain : unknown film {name!r}")
    return FILMS[name]()


# --- image ----------------------------------------------------------------------

def _noise(h, w, sigma, gen, device):
    k = _kernel(round(sigma, 4))
    n = len(k) // 2
    k = torch.tensor(k, device=device, dtype=torch.float32)
    x = torch.randn(1, 1, h + 2 * n, w + 2 * n, generator=gen, device=device)
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[0, 0]


def equivalent_width(w, h):
    """Largeur du 16:9 de meme diagonale : un recadrage vertical ou carre garde le meme grain."""
    return math.hypot(w, h) * 16 / math.hypot(16, 9)


def grain_frame(x, name, strength=0.5, size=1.0, color=1.0, gen=None):
    """x : [H, W, 3], float32, 0-1. Rend une image de meme taille."""
    f = film(name)
    h, w = x.shape[:2]
    pitch = f.width * 1000 / size / equivalent_width(w, h)                       # um de pellicule par pixel
    luma = torch.tensor(LUMA, device=x.device, dtype=x.dtype)

    def table(a, idx):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=x.device)[idx]

    y_idx = ((x * luma).sum(-1).clamp(0, 1) * (LEVELS - 1)).round_().long()
    amps, noises = [], []
    for i, layer in enumerate(f.layers):
        idx = y_idx if len(f.layers) == 1 else (x[..., i] * (LEVELS - 1)).round().long()
        coarse = table(layer.coarse, idx)
        g = (1 - coarse).sqrt_() * _noise(h, w, layer.radius[0] / pitch, gen, x.device)
        g += coarse.sqrt_() * _noise(h, w, layer.radius[1] / pitch, gen, x.device)
        amps.append(table(layer.amp, idx) / pitch)
        noises.append(g)
    g, amp = torch.stack(noises, -1), torch.stack(amps, -1)
    if g.shape[-1] == 1:
        g = g * amp                                                             # noir et blanc : le meme grain sur les trois canaux
    else:
        # color ne change que l'ecart a la luminance du grain, pas sa force visible
        if not f.shared:
            g = g * amp
        y = (g * luma).sum(-1, keepdim=True)
        g = y + (g - y) * (table(f.chroma, y_idx)[..., None] * color)
        if f.shared:
            g = g * amp
    e = torch.exp(g.mul_(strength))
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    lin = lin * e / (1 + lin * (e - 1))                                         # logit(lin) + g, sans passer par le logit
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-9) ** (1 / 2.4) - 0.055).clamp_(0, 1)


def frame_seed(seed, index, frame):
    """
    Graine d'une image : seed, rang dans le lot et contenu. Le contenu evite
    qu'un film traite par lots reprenne la meme suite de grains a chaque lot.
    """
    sample = (frame[::16, ::16, :3].float().clamp(0, 1) * 65535).round().to(torch.int32).cpu().numpy()
    return zlib.crc32(sample.tobytes(), zlib.crc32(f"{int(seed)}:{int(index)}".encode())) + (int(seed) << 32)


@torch.no_grad()
def add_grain(image, name, strength=0.5, size=1.0, color=1.0, seed=0, device=None, on_frame=None):
    """
    image : [N, H, W, C], 0-1. Une image a la fois sur `device` ; seul le lot de
    sortie est alloue en entier. L'alpha eventuel passe tel quel.
    """
    if strength <= 0:
        return image
    device = torch.device(device or image.device)
    out = torch.empty_like(image)
    n = image.shape[0]
    for i in range(n):
        x = image[i]
        gen = torch.Generator(device=device).manual_seed(frame_seed(seed, i, x) % (2 ** 63))
        rgb = x[..., :3].to(device=device, dtype=torch.float32).clamp(0, 1)
        out[i, ..., :3] = grain_frame(rgb, name, strength, size, color, gen).to(device=out.device, dtype=out.dtype)
        if image.shape[-1] > 3:
            out[i, ..., 3:] = x[..., 3:]
        if on_frame:
            on_frame(i + 1, n)
    return out
