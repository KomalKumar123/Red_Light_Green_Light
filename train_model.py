#!/usr/bin/env python3
"""Train the movement-class Random Forest and write an honest evaluation.

    python train_model.py

Evaluation (both are reported; deploy decisions should use the second):
  1. clip-wise hold-out   - no clip appears in both train and test
  2. volunteer-wise CV    - whole volunteers held out (person-independent)

Outputs: models/movement_classifier.joblib, .json and training_report.md
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from rlgl.config import CLASSES, MODELS, PROCESSED, SETTLING
from rlgl.mlkit import (ExtraTreesLite, accuracy, confusion_matrix, group_kfold,
                        group_shuffle_split, precision_recall_f1)
from rlgl.features import train_columns

SMOOTH = 5   # frames of majority vote used for alert / latency metrics


def load(path, include_settling=False):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} is empty")
    if not include_settling:
        rows = [r for r in rows if r["label"] != SETTLING]
    cols = train_columns()
    X = np.array([[float(r[c]) for c in cols] for r in rows], np.float32)
    y = np.array([r["label"] for r in rows])
    meta = {k: np.array([r[k] for r in rows]) for k in ("clip_id", "volunteer_id", "scenario")}
    meta["time_s"] = np.array([float(r["time_s"]) for r in rows])
    return X, y, meta, cols


def _sklearn_rf():
    """Decided once: a failed import can leave sklearn half-loaded, and a
    second attempt would then appear to succeed with a broken module."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier, ""
    except Exception as e:   # ImportError, or a DLL blocked by Smart App Control
        return None, (f"scikit-learn unavailable ({str(e).splitlines()[0][:70]}); "
                      "using built-in ExtraTreesLite")


RF, FALLBACK_NOTE = _sklearn_rf()


def make_model(seed=0):
    """scikit-learn Random Forest if available, else the built-in NumPy
    extra-trees ensemble (same family, no compiled dependencies)."""
    if RF is not None:
        return RF(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    return ExtraTreesLite(n_estimators=150, random_state=seed)


def smooth_labels(pred, clip_ids):
    """Majority vote over the last SMOOTH frames within each clip."""
    out = pred.copy()
    for c in np.unique(clip_ids):
        idx = np.where(clip_ids == c)[0]
        for j, i in enumerate(idx):
            win = pred[idx[max(0, j - SMOOTH + 1):j + 1]]
            out[i] = Counter(win).most_common(1)[0][0]
    return out


def game_metrics(y, pred, meta):
    """What matters for the game: false alarms on still people and how
    quickly real movement is noticed."""
    sm = smooth_labels(pred, meta["clip_id"])
    still = y == "still"
    res = {"still_frames_false_alarm_rate": float((sm[still] != "still").mean()) if still.any() else None,
           "moving_frames_missed_rate": float((sm[~still] == "still").mean()) if (~still).any() else None}
    clip_alarm, latency, freeze_lat = [], [], []
    for c in np.unique(meta["clip_id"]):
        i = np.where(meta["clip_id"] == c)[0]
        scen, t = meta["scenario"][i[0]], meta["time_s"][i]
        moving = sm[i] != "still"
        if scen == "still":
            clip_alarm.append(bool(moving.any()))
        elif scen in ("micro_movement", "limb_movement", "locomotion"):
            if moving.any():
                latency.append(float(t[np.argmax(moving)] - t[0]))
        elif scen == "freeze_cue":
            # after the cue, how long until the model agrees the person froze
            post = y[i] == "still"
            if post.any():
                j0 = np.argmax(post)
                ok = ~moving[j0:]
                if ok.any():
                    freeze_lat.append(float(t[j0 + np.argmax(ok)] - t[j0]))
    res["still_clips_with_any_false_alarm"] = (float(np.mean(clip_alarm)) if clip_alarm else None)
    res["median_time_to_detect_movement_s"] = float(np.median(latency)) if latency else None
    res["median_time_to_confirm_freeze_s"] = float(np.median(freeze_lat)) if freeze_lat else None
    return res


def evaluate(X, y, meta, train_idx, test_idx, labels):
    m = make_model()
    m.fit(X[train_idx], y[train_idx])
    pred = m.predict(X[test_idx])
    yt = y[test_idx]
    p, r, f, s = precision_recall_f1(yt, pred, labels)
    sub = {k: v[test_idx] for k, v in meta.items()}
    return {
        "accuracy": accuracy(yt, pred),
        "macro_f1": float(np.mean(f[s > 0])) if (s > 0).any() else 0.0,
        "per_class": {c: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                          "support": int(s[k])} for k, c in enumerate(labels)},
        "confusion_matrix": confusion_matrix(yt, pred, labels).tolist(),
        "game": game_metrics(yt, pred, sub),
    }, yt, pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(PROCESSED / "movement_features.csv"))
    ap.add_argument("--include-settling", action="store_true")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--out-dir", default=str(MODELS))
    args = ap.parse_args()

    import joblib

    X, y, meta, cols = load(args.csv, args.include_settling)
    labels = [c for c in CLASSES + [SETTLING] if c in set(y)]
    vols = np.unique(meta["volunteer_id"])
    clips = np.unique(meta["clip_id"])
    print(f"[train] {len(y)} frames, {len(clips)} clips, {len(vols)} volunteers")
    print("[train] frames per class:", dict(Counter(y.tolist())))
    report = {"created": datetime.now().isoformat(timespec="seconds"), "csv": args.csv,
              "frames": int(len(y)), "clips": int(len(clips)), "volunteers": vols.tolist(),
              "class_counts": dict(Counter(y.tolist())), "labels": labels}

    # 1) clip-wise hold-out
    tr, te = group_shuffle_split(meta["clip_id"], args.test_size)
    report["clipwise_holdout"], _, _ = evaluate(X, y, meta, tr, te, labels)
    print(f"[train] clip-wise hold-out accuracy {report['clipwise_holdout']['accuracy']:.3f}")

    # 2) volunteer-wise cross-validation
    if len(vols) >= 2:
        k = min(5, len(vols))
        yt_all, pr_all, folds = [], [], []
        for fi, (tr, te) in enumerate(group_kfold(meta["volunteer_id"], k)):
            r, yt, pr = evaluate(X, y, meta, tr, te, labels)
            folds.append({"held_out": sorted(set(meta["volunteer_id"][te])), "accuracy": r["accuracy"],
                          "macro_f1": r["macro_f1"], "game": r["game"]})
            yt_all.append(yt)
            pr_all.append(pr)
        yt_all, pr_all = np.concatenate(yt_all), np.concatenate(pr_all)
        report["volunteerwise_cv"] = {
            "folds": folds,
            "accuracy": accuracy(yt_all, pr_all),
            "confusion_matrix": confusion_matrix(yt_all, pr_all, labels).tolist(),
        }
        print(f"[train] volunteer-wise CV accuracy {report['volunteerwise_cv']['accuracy']:.3f} ({k} folds)")
    else:
        print("[train] only one volunteer - person-independent evaluation not possible yet")

    # final model on everything
    model = make_model()
    model.fit(X, y)
    report["model"] = type(model).__name__
    if FALLBACK_NOTE:
        report["model_note"] = FALLBACK_NOTE
        print(f"[train] {FALLBACK_NOTE}")
    imp = sorted(zip(cols, model.feature_importances_), key=lambda x: -x[1])[:15]
    report["top_features"] = [(c, float(v)) for c, v in imp]
    from pathlib import Path
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": cols, "taxonomy": "v2"}, out / "movement_classifier.joblib")
    report["columns"] = cols
    (out / "movement_classifier.json").write_text(json.dumps(report, indent=2))
    (out / "training_report.md").write_text(markdown(report), encoding="utf-8")
    print(f"[train] saved {out / 'movement_classifier.joblib'}  (report: {out / 'training_report.md'})")


def markdown(r):
    L = [f"# Movement classifier report", "", f"Created {r['created']} from `{r['csv']}`", "",
         f"- Model: {r.get('model', '?')} {r.get('model_note', '')}",
         f"- Frames: {r['frames']}, clips: {r['clips']}, volunteers: {len(r['volunteers'])}",
         f"- Class counts: " + ", ".join(f"{k} {v}" for k, v in r["class_counts"].items()), ""]

    def cm(title, m, labels):
        out = [f"**{title}** (rows = true, columns = predicted)", "",
               "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        out += [f"| {labels[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(m)]
        return out + [""]

    h = r["clipwise_holdout"]
    L += ["## 1. Clip-wise hold-out (development baseline)", "",
          f"Accuracy {h['accuracy']:.3f}, macro F1 {h['macro_f1']:.3f}", "",
          "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    L += [f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
          for c, v in h["per_class"].items()]
    L += [""] + cm("Confusion matrix", h["confusion_matrix"], r["labels"])
    L += ["Game metrics: " + ", ".join(f"{k} = {v if v is None else round(v, 3)}"
                                       for k, v in h["game"].items()), ""]
    v = r.get("volunteerwise_cv")
    L += ["## 2. Volunteer-wise cross-validation (use this for deployment decisions)", ""]
    if v:
        L += [f"Pooled accuracy {v['accuracy']:.3f}", "", "| held-out volunteers | accuracy | macro F1 | still false-alarm rate |",
              "|---|---|---|---|"]
        for fo in v["folds"]:
            fa = fo["game"]["still_frames_false_alarm_rate"]
            L.append(f"| {', '.join(fo['held_out'])} | {fo['accuracy']:.3f} | {fo['macro_f1']:.3f} | "
                     f"{'-' if fa is None else f'{fa:.3f}'} |")
        L += [""] + cm("Pooled confusion matrix", v["confusion_matrix"], r["labels"])
    else:
        L += ["Not available: record at least two volunteers.", ""]
    L += ["## Most important features", ""] + [f"- {c}: {w:.3f}" for c, w in r["top_features"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
