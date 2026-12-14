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
import time
from datetime import datetime, timedelta

import cv2
import joblib
import numpy as np

from fraud_features import extract_features
from feature_info import top_features

# Paths are relative to this folder, so the agent works from any working directory
# (e.g. `streamlit run ai_agent/app.py` from the repo root).
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.environ.get("FRAUD_MODEL", os.path.join(HERE, "fraud_model_v2.joblib"))
_bundle = None

# Every training image (genuine and fake) had camera-style noise added (notebook section 4.1),
# so the model expects that noise. Clean uploads are scored as fake without it.
# Set ADD_TRAINING_NOISE=0 only for files that already have it (e.g. images from final_sample/).
ADD_TRAINING_NOISE = os.environ.get("ADD_TRAINING_NOISE", "1") == "1"
SEED = 42
USAGE_LOG = os.environ.get("USAGE_LOG", os.path.join(HERE, "usage_log.csv"))   # one row per checked document (item 5)
DETAIL_LOG = os.environ.get("DETAIL_LOG", os.path.join(HERE, "results_log.jsonl"))  # full result per document, kept across conversations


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
def classify_features(feats, name="document", k=3):
    b = load_bundle()   # the model + thresholds saved by the notebook export cell
    if feats.shape[1] != b["n_features"]:
        return {"file": name, "error": f"Expected {b['n_features']} features, got {feats.shape[1]}. "
                                       "fraud_features.py does not match the notebook."}
    t0 = time.perf_counter()
    p_fake = float(b["model"].predict_proba(feats)[0, 1])
    model_s = time.perf_counter() - t0
    return {
        "file": name,
        "decision": decide(p_fake, b["t_approve"], b["t_reject"]),   # the code's decision (used as a check)
        "probability_fake": round(p_fake, 3),
        "thresholds": {"approve_below": round(b["t_approve"], 3), "reject_above": round(b["t_reject"], 3)},
        "top_features": top_features(b["model"], feats, k),          # item 6: why this score
        "model": b["model_name"],
        "timing_s": {"model": round(model_s, 4)},
    }


# Item 5: our own usage log. Ollama only reports per-request timing and tokens, not documents processed.
def log_result(result, timing_s=None):
    new_file = not os.path.isfile(USAGE_LOG) or os.path.getsize(USAGE_LOG) == 0   # write the header once
    with open(USAGE_LOG, "a", encoding="utf-8") as f:
        if new_file:
            f.write("timestamp,file,decision,probability_fake,total_s\n")
        total = round(sum((timing_s or {}).values()), 3)
        name = str(result.get("file", "")).replace(",", " ")
        f.write(f"{datetime.now().isoformat(timespec='seconds')},{name},"
                f"{result.get('decision', 'ERROR')},{result.get('probability_fake', '')},{total}\n")
    # long-term memory: the full result, so later conversations can explain an earlier document
    keep = {k: result.get(k) for k in ("file", "decision", "probability_fake", "thresholds", "reason_user",
                                       "reason_technical")}
    keep["top_features"] = [{"user": t["user"], "name": t["name"], "contribution": t["contribution"]}
                            for t in result.get("top_features", [])]
    keep["time"] = datetime.now().isoformat(timespec="seconds")
    with open(DETAIL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(keep) + "\n")


def document_details(name_part, limit=3):
    """Earlier results whose file name contains `name_part` (case-insensitive), newest first."""
    if not os.path.isfile(DETAIL_LOG):
        return []
    with open(DETAIL_LOG, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    hits = [r for r in rows if name_part.lower() in str(r.get("file", "")).lower()]
    return hits[::-1][:limit]


def usage_summary(minutes=60):
    """Documents checked in the last `minutes`, by decision, plus average processing time."""
    if not os.path.isfile(USAGE_LOG):
        return {"minutes": minutes, "documents": 0}
    since = datetime.now() - timedelta(minutes=minutes)
    rows = []
    with open(USAGE_LOG, encoding="utf-8") as f:
        next(f, None)                               # header (an empty file has none)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != 5:                     # skip a damaged line instead of crashing the chat
                continue
            ts, name, decision, p, total = parts
            if datetime.fromisoformat(ts) >= since:
                rows.append((decision, float(total or 0), ts, name, p))
    by = {}
    for r in rows:
        by[r[0]] = by.get(r[0], 0) + 1
    avg = sum(r[1] for r in rows) / len(rows) if rows else None
    return {"minutes": minutes, "documents": len(rows), "by_decision": by,
            "avg_seconds_per_document": round(avg, 2) if avg else None,     # latency (DJ item 2)
            "documents_per_minute": round(60 / avg, 2) if avg else None,     # throughput (DJ item 2)
            "list": [{"time": r[2], "file": r[3], "decision": r[0], "probability_fake": r[4]}
                     for r in rows[-20:]]}       # the 20 most recent, so the agent can name them


# STEP 5 (DJ's flow): the full "infer" method, image path in -> decision out.
# DJ: "take the path of that particular file, extract the necessary features,
#      and then invoke ... your model".
def infer(path):
    """Return a dict with the decision and probability of fake for one document image."""
    t0 = time.perf_counter()
    feats, err = features_from_path(path)
    if err:
        return {"file": path, "error": err}
    result = classify_features(feats, os.path.basename(path))
    result.setdefault("timing_s", {})["features"] = round(time.perf_counter() - t0, 3)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python fraud_tool.py path/to/document.jpg")
    for p in sys.argv[1:]:
        print(json.dumps(infer(p), indent=2))