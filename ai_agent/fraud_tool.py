"""
The inference tool: image path in -> APPROVE / HUMAN_REVIEW / REJECT out.

Loads the model bundle saved from the Colab notebook (section 10) and applies
the thresholds chosen there. The agent calls infer(); you can also run it alone:

    python fraud_tool.py path/to/document.jpg
"""
import hashlib
import json
import os
import random
import sys
import tempfile

import cv2
import joblib
import numpy as np

from fraud_features import extract_features

BUNDLE_PATH = os.environ.get("FRAUD_MODEL", "fraud_model_v2.joblib")
_bundle = None

# Every training image (genuine and fake) had camera-style noise added (notebook section 4.1),
# so the model expects that noise. Clean uploads are scored as fake without it.
# Set ADD_TRAINING_NOISE=0 only for files that already have it (e.g. images from final_sample/).
ADD_TRAINING_NOISE = os.environ.get("ADD_TRAINING_NOISE", "1") == "1"
SEED = 42


def apply_capture_variation(image, source_id, seed=SEED):
    """Same noise rule as notebook section 4.1: Gaussian (sigma 2-6) or Poisson (scale 60-120),
    chosen and seeded by the image's pixel hash, so the same upload always gets the same noise."""
    key = hashlib.sha256(f"capture:{seed}:{source_id}".encode()).digest()
    rng = random.Random(int.from_bytes(key[:16], "big"))
    nrng = np.random.default_rng(int.from_bytes(key[16:], "big"))
    if rng.random() < 0.5:
        sigma = rng.uniform(2.0, 6.0)
        return np.clip(image.astype(np.float32) + nrng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)
    scale = rng.uniform(60.0, 120.0)
    values = np.clip(image.astype(np.float32) / 255.0 * scale, 0, None)
    return np.clip(nrng.poisson(values) / scale * 255.0, 0, 255).astype(np.uint8)


def load_bundle(path=BUNDLE_PATH):
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(path)
    return _bundle


# STEP 6 (DJ's flow): probability of fake -> business decision.
# Thresholds come from the notebook export cell (at most 1% of genuine docs auto-rejected).
def decide(p_fake, t_approve, t_reject):
    if p_fake > t_reject:
        return "REJECT"
    if p_fake < t_approve:
        return "APPROVE"
    return "HUMAN_REVIEW"


# STEP 5a (DJ's flow): extract the same 295 features the model was trained on.
# The GUI calls this BEFORE the agent (DJ's synchronous flow); infer() calls it for CLI use.
def features_from_path(path):
    """Return (features, error). features is a 1 x 295 array, or None if the file can't be used."""
    if not os.path.isfile(path):
        return None, "File not found."
    img = cv2.imread(path)
    if img is None:
        return None, "Could not read the image. Upload a clear JPG or PNG."
    if min(img.shape[:2]) < 256:
        return None, "Image too small. Both sides must be at least 256 pixels."
    if ADD_TRAINING_NOISE:
        # match training conditions: add the same noise, save losslessly, extract from that copy
        sid = hashlib.sha256(str(img.shape).encode("ascii") + img.tobytes()).hexdigest()
        fd, noisy_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(noisy_path, apply_capture_variation(img, sid))
            feats = extract_features(noisy_path)[0].reshape(1, -1)
        finally:
            os.remove(noisy_path)
    else:
        feats = extract_features(path)[0].reshape(1, -1)
    if not np.isfinite(feats).all():   # the notebook stops on bad values instead of hiding them
        return None, "Feature extraction failed for this image. Upload a clearer JPG or PNG."
    return feats, None


# STEP 5b + 6 (DJ's flow): invoke the team's trained classifier on extracted features,
# then turn the probability into a decision.
def classify_features(feats, name="document"):
    b = load_bundle()   # the model + thresholds saved by the notebook export cell
    if feats.shape[1] != b["n_features"]:
        return {"file": name, "error": f"Expected {b['n_features']} features, got {feats.shape[1]}. "
                                       "fraud_features.py does not match the notebook."}
    p_fake = float(b["model"].predict_proba(feats)[0, 1])
    return {
        "file": name,
        "decision": decide(p_fake, b["t_approve"], b["t_reject"]),
        "probability_fake": round(p_fake, 3),
        "thresholds": {"approve_below": round(b["t_approve"], 3), "reject_above": round(b["t_reject"], 3)},
        "model": b["model_name"],
    }


# STEP 5 (DJ's flow): the full "infer" method, image path in -> decision out.
# DJ: "take the path of that particular file, extract the necessary features,
#      and then invoke ... your model".
def infer(path):
    """Return a dict with the decision and probability of fake for one document image."""
    feats, err = features_from_path(path)
    if err:
        return {"file": path, "error": err}
    return classify_features(feats, os.path.basename(path))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python fraud_tool.py path/to/document.jpg")
    for p in sys.argv[1:]:
        print(json.dumps(infer(p), indent=2))