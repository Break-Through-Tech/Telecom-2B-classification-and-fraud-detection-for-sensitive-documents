"""
Names and plain-language descriptions for the 295 features, plus the top features behind one verdict.

The order matches the `parts` dict in fraud_features.extract_features():
global 8, noise_profile 4, lbp 160, color 48, anomaly 36, anomaly_fine 36, jpeg_grid 1, copymove 2.

Each feature has two descriptions:
  tech : for developers and data people (what is computed)
  user : for end users (what looks unusual on the document). It never guesses a cause.
"""
import numpy as np

STATS = [("max", "highest area value"), ("min", "lowest area value"), ("spread", "spread across areas"),
         ("range", "gap between highest and lowest area"), ("zmax", "how much the most unusual area stands out"),
         ("ztop3", "how much the 3 most unusual areas stand out")]

# measurement -> (tech text, user text)
MAPS = {
    "noise":    ("noise level (image minus a smoothed copy)",
                 "the fine grain in one part of the card does not match the rest of the card"),
    "ela":      ("ELA at JPEG quality 90 (change when re-saved)",
                 "one part of the card reacts differently to re-compression than the rest, "
                 "which can happen when an area was edited and saved separately"),
    "ela75":    ("ELA at JPEG quality 75 (change when re-saved)",
                 "one part of the card reacts differently to strong re-compression than the rest"),
    "sharp":    ("sharpness (Laplacian variance)",
                 "one part of the card is sharper or blurrier than the rest"),
    "sharpdn":  ("sharpness with noise removed",
                 "one part of the card is sharper or blurrier than the rest"),
    "lbpdist":  ("texture difference from the card's average (LBP)",
                 "the surface texture in one part of the card differs from the rest"),
    "hogdist":  ("edge-direction difference from the card's average (HOG)",
                 "lines and edges in one part of the card point in unusual directions"),
    "colordev": ("color difference from the card's average (LAB)",
                 "the color in one part of the card differs from the rest"),
    "block":    ("JPEG 8x8 block strength",
                 "one part of the card shows a different compression pattern than the rest"),
}


def _build():
    names, tech, user = [], [], []

    def add(n, t, u):
        names.append(n); tech.append(t); user.append(u)

    for n, t, u in [
        ("global_noise", "overall noise level", "the overall grain of the image is unusual"),
        ("global_noise_fine_median", "typical noise in small areas", "the overall grain of the image is unusual"),
        ("global_ela90", "overall ELA at quality 90", "the whole image reacts unusually to re-compression"),
        ("global_ela75", "overall ELA at quality 75", "the whole image reacts unusually to re-compression"),
        ("global_sharp", "overall sharpness", "the image is unusually sharp or blurry overall"),
        ("global_sharp_fine_median", "typical sharpness in small areas", "the image is unusually sharp or blurry overall"),
        ("global_sharpdn", "overall sharpness without noise", "the image is unusually sharp or blurry overall"),
        ("global_sharpdn_fine_median", "typical sharpness without noise in small areas",
         "the image is unusually sharp or blurry overall"),
    ]:
        add(n, t, u)

    for n, t in [("dark", "noise in dark areas"), ("mid", "noise in mid-tone areas"),
                 ("bright", "noise in bright areas"), ("bright_dark_ratio", "noise ratio bright/dark")]:
        add(f"noiseprof_{n}", t, "the grain does not change with brightness the way a camera photo does")

    for i in range(4):                     # lbp: 4x4 grid x 10 bins
        for j in range(4):
            for b in range(10):
                add(f"lbp_r{i}c{j}_bin{b}", f"LBP texture bin {b}, area row {i} col {j} (4x4 grid)",
                    "the surface texture in one part of the card is unusual")

    for i in range(4):                     # color: 4x4 grid x L, A, B
        for j in range(4):
            for ch in "LAB":
                add(f"color_r{i}c{j}_{ch}", f"average color {ch}, area row {i} col {j} (4x4 grid)",
                    "the color in one part of the card is unusual")

    for m in ["noise", "ela", "sharp", "lbpdist", "hogdist", "colordev"]:          # anomaly, 8x8
        for s, st in STATS:
            add(f"anom_{m}_{s}", f"{MAPS[m][0]}, 8x8 grid: {st}", MAPS[m][1])

    for m, key in [("noise", "noise"), ("ela90", "ela"), ("ela75", "ela75"), ("sharp", "sharp"),
                   ("sharpdn", "sharpdn"), ("block", "block")]:                     # anomaly_fine, 16x16
        for s, st in STATS:
            add(f"anomfine_{m}_{s}", f"{MAPS[key][0]}, 16x16 grid: {st}", MAPS[key][1])

    add("jpeg_grid_mismatch", "share of 16x16 areas whose JPEG block grid is shifted",
        "part of the card carries a compression pattern that is out of line with the rest")
    add("copymove_count", "number of matching points far apart on the card",
        "some content appears to be repeated in two places on the card")
    add("copymove_ratio", "share of matching points far apart on the card",
        "some content appears to be repeated in two places on the card")
    return names, tech, user


FEATURE_NAMES, FEATURE_TECH, FEATURE_USER = _build()
assert len(FEATURE_NAMES) == 295, len(FEATURE_NAMES)


def top_features(model, feats, k=3):
    """The k features that pushed THIS document most toward 'fake' (LightGBM's per-document contributions).
    Returns a list of dicts: name, value, contribution, tech, user."""
    contrib = model.booster_.predict(np.asarray(feats, dtype=np.float64), pred_contrib=True)[0][:-1]  # last = bias
    order = np.argsort(contrib)[::-1][:k]
    return [{"name": FEATURE_NAMES[i], "value": round(float(feats[0, i]), 4),
             "contribution": round(float(contrib[i]), 4),
             "tech": FEATURE_TECH[i], "user": FEATURE_USER[i]}
            for i in order if contrib[i] > 0]