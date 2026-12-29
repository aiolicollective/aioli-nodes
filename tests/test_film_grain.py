"""🎥 Aioli Film Grain : force, tons, definition, images differentes, couleur, cas limites."""

import os

import numpy as np
import pytest
import torch

from conftest import ROOT
from nodes.film_grain_core import FILMS, LUMA, add_grain, equivalent_width, film, frame_seed, grain_frame

NAMES = list(FILMS)
COLOR_FILMS = [n for n in NAMES if n != "Kodak Tri-X 400"]


def luma(d):
    return (d.double() * torch.tensor(LUMA, dtype=torch.float64)).sum(-1)


def grain_of(name, level, w=1536, h=864, seed=1, **k):
    """Grain seul (sortie - entree) d'un gris uni, en niveaux sur 255."""
    x = torch.full((h, w, 3), level / 255.0)
    k = dict(dict(strength=1.0), **k)
    return (grain_frame(x, name, gen=torch.Generator().manual_seed(seed), **k) - x).double() * 255


def corr(a, b):
    return float(np.corrcoef(a.flatten().numpy(), b.flatten().numpy())[0, 1])


@pytest.mark.parametrize("name,expected", [
    ("Kodak Vision3 500T", 4.6), ("Kodak Tri-X 400", 8.8), ("Fuji Velvia 100", 2.0), ("Blender Super 35", 2.3)])
def test_strength_at_mid_grey(name, expected):
    """Force 1 en 3072 de large, gris 110 : valeurs de reference montrees a Victor (2026-12-29)."""
    assert luma(grain_of(name, 110, 3072, 1728)).std().item() == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize("name", NAMES)
def test_same_look_at_any_resolution(name):
    """Rendre en petit = rendre en grand puis reduire (moyenne des pixels)."""
    big = luma(grain_of(name, 110, 3072, 1728))
    for k in (2, 4, 6):
        reduced = big.reshape(1728 // k, k, 3072 // k, k).mean((1, 3))
        direct = luma(grain_of(name, 110, 3072 // k, 1728 // k))
        assert direct.std().item() == pytest.approx(reduced.std().item(), rel=0.04)
        # et pas seulement la force : la finesse aussi (ressemblance entre pixels voisins)
        assert corr(direct[:, 1:], direct[:, :-1]) == pytest.approx(corr(reduced[:, 1:], reduced[:, :-1]), abs=0.05)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("level", [4, 20, 60, 110, 180, 235])
def test_no_brightness_shift(name, level):
    assert abs(grain_of(name, level).mean().item()) < 0.35


@pytest.mark.parametrize("name", NAMES)
def test_pure_black_and_white_untouched(name):
    for level in (0, 255):
        assert grain_of(name, level, 256, 256, strength=3.0).abs().max().item() < 1e-3


def test_blender_measures():
    """Force de chaque canal = releve dans Blender (film_grain_blender.csv) x 1,075, sur des gris et des couleurs."""
    levels = (0, 8, 20, 40, 70, 110, 160, 210, 255)
    table = np.loadtxt(os.path.join(ROOT, "nodes", "film_grain_blender.csv"), delimiter=",").reshape(9, 9, 9, 6) / 100
    for r, g, b in ((2, 2, 2), (3, 3, 3), (5, 5, 5), (6, 6, 6), (7, 7, 7), (6, 4, 3), (3, 4, 6)):
        x = torch.tensor([levels[r], levels[g], levels[b]]).expand(864, 1536, 3) / 255.0
        d = grain_frame(x, "Blender Super 35", size=2.0, gen=torch.Generator().manual_seed(3)) - x      # size 2 en 1536 : echelle de la mesure
        want = np.hypot(table[r, g, b, :3], table[r, g, b, 3:]) * 1.075
        assert (d.double() * 255).std((0, 1)).numpy() == pytest.approx(want, rel=0.08)


def test_blender_grain_is_almost_grey_and_new_every_frame():
    a, b = grain_of("Blender Super 35", 110, seed=1), grain_of("Blender Super 35", 110, seed=2)
    assert 0.90 < corr(a[..., 0], a[..., 1]) < 0.97                                    # mesure dans Blender : 0,94
    assert abs(corr(a, b)) < 0.01                                                      # mesure sur les images 101 et 102 : 0,002


@pytest.mark.parametrize("name", COLOR_FILMS)
def test_color_keeps_visible_strength(name):
    grey, full = grain_of(name, 110, color=0.0), grain_of(name, 110, color=2.0)
    assert (grey[..., 0] - grey[..., 2]).abs().max().item() < 0.1                  # gris : canaux egaux
    assert (full[..., 0] - full[..., 2]).std().item() > 0.3
    slack = 0.12 if name == "Blender Super 35" else 0.03                            # Blender : dessins propres a chaque canal, comme l'original
    assert luma(full).std().item() == pytest.approx(luma(grey).std().item(), rel=slack)


def test_tri_x_is_grey():
    g = grain_of("Kodak Tri-X 400", 110, color=2.0)
    assert (g[..., 0] - g[..., 1]).abs().max().item() < 1e-3


def test_strength_and_size():
    n = "Kodak Vision3 500T"
    half, one = luma(grain_of(n, 110, strength=0.5)), luma(grain_of(n, 110))
    assert half.std().item() == pytest.approx(one.std().item() / 2, rel=0.03)
    small, large = luma(grain_of(n, 110, size=0.5)), luma(grain_of(n, 110, size=2.0))
    assert corr(large[:, 1:], large[:, :-1]) > corr(small[:, 1:], small[:, :-1]) + 0.2


def test_every_frame_differs():
    clip = torch.full((3, 96, 128, 3), 0.4)
    out = add_grain(clip, NAMES[0], strength=1.0, seed=5) - clip
    for a, b in ((0, 1), (1, 2), (0, 2)):
        assert abs(corr(out[a], out[b])) < 0.05
    assert torch.equal(out, add_grain(clip, NAMES[0], strength=1.0, seed=5) - clip)   # reproductible
    assert abs(corr(out, add_grain(clip, NAMES[0], strength=1.0, seed=6) - clip)) < 0.05


def test_two_chunks_of_a_film_get_different_grain():
    torch.manual_seed(0)
    a, b = torch.rand(1, 64, 64, 3), torch.rand(1, 64, 64, 3)
    assert frame_seed(0, 0, a[0]) != frame_seed(0, 0, b[0])
    assert 0 <= frame_seed(2 ** 31 - 1, 10 ** 6, a[0]) < 2 ** 63


def test_batch_alpha_dtype_and_input_untouched():
    x = torch.rand(2, 40, 56, 4)
    keep = x.clone()
    seen = []
    out = add_grain(x, NAMES[0], 1.0, on_frame=lambda i, n: seen.append((i, n)))
    assert torch.equal(x, keep) and out.shape == x.shape and torch.equal(out[..., 3], x[..., 3])
    assert seen == [(1, 2), (2, 2)] and 0 <= out.min() and out.max() <= 1
    assert add_grain(x.half(), NAMES[0], 1.0).dtype == torch.float16
    assert add_grain(x, NAMES[0], 0.0) is x                                          # force 0 : image rendue telle quelle


@pytest.mark.parametrize("name", NAMES)
def test_extremes(name):
    for shape in ((1, 1), (3, 200), (17, 9)):                                       # plus petit que le noyau
        for size in (0.3, 5.0):
            out = add_grain(torch.rand(1, *shape, 3) * 1.4 - 0.2, name, 3.0, size, 2.0)
            assert torch.isfinite(out).all() and 0 <= out.min() and out.max() <= 1


def test_orientation_and_unknown_film():
    assert equivalent_width(3072, 1728) == pytest.approx(3072) and equivalent_width(1728, 3072) == pytest.approx(3072)
    with pytest.raises(ValueError):
        add_grain(torch.rand(1, 8, 8, 3), "Polaroid", 1.0)
