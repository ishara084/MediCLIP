"""
[added, not in original code]
Update the experiment tracker. You never edit the CSVs by hand: just run this after training.

    C:\\Users\\ishar\\anaconda3\\envs\\mediclip\\python.exe tools/collect_results.py

What it does
1. Scans results/*/logger.log for FINISHED runs of experiment configs (configs that have an
   `exp_name` label, see config/experiments/). Ignored: runs started with --epochs (smoke tests),
   unfinished runs, and configs without `exp_name`.
2. Adds new runs to experiments/runs.csv (one row per run) and recomputes all metrics.
3. Writes experiments/curves.csv (AUROC + training loss per validation epoch) for figures.
4. Regenerates the results table in experiments/EXPERIMENTS.md.

To remove a run from the tracker, delete its row from runs.csv AND its results/<timestamp>/ folder.
"""
import csv
import glob
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
RUNS_CSV = os.path.join(EXP, "runs.csv")

VAL_RE = re.compile(r"\((\w+)\): Epoch: (\d+), image auroc: ([0-9.]+)(?:, pixel_auroc: ([0-9.]+))?")
LOSS_RE = re.compile(r"Epoch: \[(\d+)/\d+\]\s+Iter: \[\d+/\d+\]\s+Loss [0-9.]+ \(([0-9.]+)\)")
TYPE_ORDER = {"baseline": 0, "major": 1, "variation": 2}

META_FIELDS = ["run_id", "dataset", "type", "change", "description", "seed", "config", "log", "date"]
METRIC_FIELDS = ["mean_last3", "last", "best", "best_epoch", "delta_vs_baseline", "pixel_mean_last3"]


def find(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def parse_log(path, dataset):
    """Validation AUROC per epoch and the training loss logged closest before each validation."""
    vals, loss = [], {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = VAL_RE.search(line)
            if m and m.group(1) == dataset:
                vals.append((int(m.group(2)), float(m.group(3)), float(m.group(4)) if m.group(4) else None))
                continue
            m = LOSS_RE.search(line)
            if m:
                loss[int(m.group(1))] = float(m.group(2))  # running average reported at that epoch
    return vals, loss


def discover_new_runs(known_logs):
    new = []
    for log in sorted(glob.glob(os.path.join(ROOT, "results", "*", "logger.log"))):
        rel = os.path.relpath(log, ROOT).replace("\\", "/")
        if rel in known_logs:
            continue
        with open(log, encoding="utf-8", errors="replace") as f:
            head = f.read(20000)
        name = find(r"'exp_name': '([^']+)'", head)
        if name is None:                                   # not an experiment config
            continue
        if find(r"epochs=(\w+)", head) not in (None, "None"):  # smoke test (--epochs override)
            continue
        dataset = find(r"'train_dataset': '(\w+)'", head)
        n_epochs = int(find(r"'epoch': (\d+)", head))
        vals, _ = parse_log(log, dataset)
        if not vals or vals[-1][0] < n_epochs:              # unfinished / crashed
            continue
        seed = find(r"seed=(\w+)", head)
        new.append({
            "run_id": f"{name}_s{seed}",
            "dataset": dataset,
            "type": find(r"'exp_type': '([^']+)'", head),
            "change": find(r"'exp_change': '([^']+)'", head),
            "description": find(r"'exp_description': ['\"](.+?)['\"](?:,|\})", head),
            "seed": seed,
            "config": find(r"config_path='([^']+)'", head),
            "log": rel,
            "date": find(r"^\[(\d{4}-\d\d-\d\d)", head),
        })
    return new


def main():
    rows = []
    if os.path.exists(RUNS_CSV):
        with open(RUNS_CSV, newline="", encoding="utf-8") as f:
            rows = [{k: r[k] for k in META_FIELDS} for r in csv.DictReader(f)]
    new = discover_new_runs({r["log"] for r in rows})
    rows += new

    curves = []
    for r in rows:
        vals, loss = parse_log(os.path.join(ROOT, r["log"]), r["dataset"])
        imgs = [v[1] for v in vals]
        b = max(range(len(imgs)), key=imgs.__getitem__)
        r.update(mean_last3=round(100 * statistics.mean(imgs[-3:]), 2), last=round(100 * imgs[-1], 2),
                 best=round(100 * imgs[b], 2), best_epoch=vals[b][0])
        pix = [v[2] for v in vals if v[2] is not None]   # pixel AUROC (BUSI only)
        r["pixel_mean_last3"] = round(100 * statistics.mean(pix[-3:]), 2) if pix else ""
        for ep, img, pix in vals:
            curves.append({"run_id": r["run_id"], "dataset": r["dataset"], "seed": r["seed"], "epoch": ep,
                           "image_auroc": img, "pixel_auroc": "" if pix is None else pix,
                           "train_loss": loss.get(ep, "")})

    # delta vs the baseline run of the same dataset and seed
    base = {(r["dataset"], r["seed"]): r["mean_last3"] for r in rows if r["type"] == "baseline"}
    for r in rows:
        b = base.get((r["dataset"], r["seed"]))
        r["delta_vs_baseline"] = "" if r["type"] == "baseline" or b is None else round(r["mean_last3"] - b, 2)

    rows.sort(key=lambda r: (r["dataset"], TYPE_ORDER.get(r["type"], 9), r["change"], r["run_id"]))
    write_csv(RUNS_CSV, rows, META_FIELDS[:6] + METRIC_FIELDS + META_FIELDS[6:])
    write_csv(os.path.join(EXP, "curves.csv"), curves,
              ["run_id", "dataset", "seed", "epoch", "image_auroc", "pixel_auroc", "train_loss"])
    update_markdown(rows)
    print(f"{len(rows)} runs in experiments/runs.csv ({len(new)} new); curves.csv and EXPERIMENTS.md updated")
    for r in new:
        print("  added:", r["run_id"])


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def update_markdown(rows):
    """One table per dataset; runs of the same experiment (different seeds) are averaged."""
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        groups = {}
        for r in rows:
            if r["dataset"] == ds:
                groups.setdefault(r["run_id"].rsplit("_s", 1)[0], []).append(r)
        base = [g for g in groups.values() if g[0]["type"] == "baseline"]
        base_mean = statistics.mean(r["mean_last3"] for r in base[0]) if base else None
        has_pix = any(r["pixel_mean_last3"] != "" for g in groups.values() for r in g)
        out.append(f"\n### {ds}\n")
        out.append("| Experiment | Type | Change | Description | Seeds | AUROC (mean last 3) | Δ vs baseline | Last | Best (epoch) |"
                   + (" Pixel AUROC (mean last 3) |" if has_pix else ""))
        out.append("|---|---|---|---|---|---|---|---|---|" + ("---|" if has_pix else ""))
        for name, g in groups.items():
            m = [r["mean_last3"] for r in g]
            auroc = f"{statistics.mean(m):.1f}" + (f" ± {statistics.stdev(m):.1f}" if len(m) > 1 else "")
            delta = "—" if g[0]["type"] == "baseline" or base_mean is None else f"{statistics.mean(m) - base_mean:+.1f}"
            last = statistics.mean(r["last"] for r in g)
            best = f"{statistics.mean(r['best'] for r in g):.1f}" + (f" ({g[0]['best_epoch']})" if len(g) == 1 else "")
            out.append(f"| {name} | {g[0]['type']} | {g[0]['change']} | {g[0]['description']} | "
                       f"{', '.join(r['seed'] for r in g)} | **{auroc}** | {delta} | {last:.1f} | {best} |"
                       + (f" {statistics.mean(r['pixel_mean_last3'] for r in g if r['pixel_mean_last3'] != ''):.1f} |"
                          if has_pix else ""))
    path = os.path.join(EXP, "EXPERIMENTS.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    s, e = "<!-- AUTO-RESULTS:START -->", "<!-- AUTO-RESULTS:END -->"
    i, j = text.index(s) + len(s), text.index(e)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text[:i] + "\n" + "\n".join(out) + "\n" + text[j:])


if __name__ == "__main__":
    main()
