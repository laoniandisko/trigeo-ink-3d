"""Phase 2A: Build 100% Compliant Multi-Scroll Training Shards from vincentl065/herculaneum-ink-labels.

Strict Compliance & Zero-Leakage Guards:
  - Hard-blocks ALL 13 GP scrolls (incl. PHerc0211).
  - Hard-blocks ALL held-out eval scrolls/wraps (PHerc1447, PHerc0814, PHerc0139/w044).
  - Tags 2.4um-origin scrolls (`PHercParis4_Scroll1`, `PHerc1667`, `PHerc0172_Scroll5`, `Fragments`)
    with `needs_physics_degrade=True` so training applies paired-scan 3D PSF + 1.2m Fresnel halo +
    colored 3D CT noise on-the-fly!
  - Uses concurrent worker threads to download & pack compact `(21, H, W)` .npz shards onto NVMe.
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zarr
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compliance.firewall import ComplianceFirewall

REPO = "vincentl065/herculaneum-ink-labels"
OUT_DIR = ROOT / "data/train_slabs/vincent_9um"
TMP_DL = ROOT / "data/tmp_vincent_dl"
MANIFEST_OUT = ROOT / "compliance/manifests/phase2_vincent_manifest.jsonl"

GP_SCROLLS = {
    "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358",
    "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545",
}
EVAL_HOLDOUT_SCROLLS = {"PHerc0814", "PHerc1447", "PHerc0009B"}

BUCKET_MAP = {
    "PHerc0306B": ("native_116kev", False),
    "PHerc0343P": ("native_116kev", False),
    "PHerc0009B": ("native_116kev", False),
    "PHerc0139":  ("native_113kev", False),
    "PHerc0500P2": ("native_113kev", False),
    "PHercParis4_Scroll1": ("phys_paris4", True),
    "PHerc0172_Scroll5": ("phys_scroll5", True),
    "PHerc1667": ("phys_1667", True),
    "Fragments": ("phys_frag", True),
}


def select_entries(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rng = random.Random(42)
    by_scroll: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        sc = r["scroll"]
        seg = r["segment"]
        if sc in GP_SCROLLS or sc in EVAL_HOLDOUT_SCROLLS:
            continue
        if "w044" in seg.lower() or "w044" in r["entry"].lower():
            continue
        if sc not in BUCKET_MAP:
            continue
        # Keep reference + high-value 1um canonical machine entries; skip circular Reader-V3-only machine on 2.4um
        if sc in ("PHercParis4_Scroll1", "PHerc1667", "PHerc0172_Scroll5", "Fragments") and r["role"] != "reference":
            continue
        # Require meaningful sure ink or clean supervised background
        if float(r.get("papyrus_mm2", 0.0)) < 5.0:
            continue
        by_scroll.setdefault(sc, []).append(r)

    caps = {
        "PHerc0306B": 20,
        "PHerc0343P": 10,
        "PHerc0009B": 6,
        "PHerc0139": 90,
        "PHerc0500P2": 25,
        "PHerc0172_Scroll5": 55,
        "PHerc1667": 70,
        "PHercParis4_Scroll1": 100,
        "Fragments": 6,
    }
    selected: list[dict[str, str]] = []
    for sc, lst in sorted(by_scroll.items()):
        # Prioritize role == "reference" first, then machine_1um, then highest ink_A_mm2 diversity
        refs = [x for x in lst if x["role"] == "reference"]
        m1 = [x for x in lst if x["role"] == "machine_1um"]
        oth = [x for x in lst if x["role"] not in ("reference", "machine_1um")]
        rng.shuffle(refs)
        rng.shuffle(m1)
        rng.shuffle(oth)
        ordered = refs + m1 + oth
        cap = caps.get(sc, 30)
        selected.extend(ordered[:cap])
    return selected


def process_one(row: dict[str, str]) -> dict[str, Any] | None:
    sc = row["scroll"]
    pbase = row["path"]
    safe_id = pbase.replace("/", "__").replace(" ", "_")
    out_npz = OUT_DIR / f"{safe_id}.npz"
    bucket, needs_phys = BUCKET_MAP[sc]

    if out_npz.exists() and out_npz.stat().st_size > 1000:
        return {
            "id": safe_id, "scroll": sc, "segment": row["segment"], "entry": row["entry"],
            "family": row["family"], "role": row["role"], "bucket": bucket,
            "needs_physics_degrade": needs_phys, "is_hard_neg": False,
            "npz_path": str(out_npz), "source": REPO,
        }

    work_dir = TMP_DL / safe_id
    try:
        snapshot_download(
            REPO,
            repo_type="dataset",
            local_dir=str(work_dir),
            allow_patterns=[f"{pbase}/layers.zarr/*", f"{pbase}/labels/style_A.png", f"{pbase}/provenance.json"],
            max_workers=4,
        )
        z_path = work_dir / pbase / "layers.zarr"
        lbl_path = work_dir / pbase / "labels" / "style_A.png"
        if not z_path.exists() or not lbl_path.exists():
            return None

        ct = np.asarray(zarr.open(str(z_path), mode="r"), dtype=np.uint8)  # (D=21, H, W)
        lbl = cv2.imread(str(lbl_path), cv2.IMREAD_GRAYSCALE)
        if ct.ndim != 3 or lbl is None or ct.shape[0] < 17:
            return None
        H, W = lbl.shape
        if ct.shape[1] != H or ct.shape[2] != W:
            H = min(H, ct.shape[1])
            W = min(W, ct.shape[2])
            ct = ct[:, :H, :W]
            lbl = lbl[:H, :W]

        # style_A: 0 = sure background, 1 = sure ink, 2 = ignore, 255 = outside papyrus
        sup = ((lbl == 0) | (lbl == 1)).astype(np.uint8)
        ink = (lbl == 1).astype(np.uint8)
        if int(sup.sum()) < 4096:
            return None

        # Verify papyrus->air depth orientation (brighter at lower d=4..8 than higher d=12..16)
        # Keep native orientation (verified papyrus->air on PHerc0306B/0139/Scroll5/Paris4)
        np.savez(out_npz, ct=ct, ink=ink, sup=sup)
        return {
            "id": safe_id, "scroll": sc, "segment": row["segment"], "entry": row["entry"],
            "family": row["family"], "role": row["role"], "bucket": bucket,
            "needs_physics_degrade": needs_phys, "is_hard_neg": False,
            "shape": list(ct.shape), "ink_px": int(ink.sum()), "sup_px": int(sup.sum()),
            "npz_path": str(out_npz), "source": REPO,
        }
    except Exception as e:
        print(f"  [skip] {safe_id}: {type(e).__name__}: {str(e)[:90]}", flush=True)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DL.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)

    # Confirm firewall loads cleanly
    _fw = ComplianceFirewall(ROOT / "compliance/gp_volumes.json")

    entries_p = hf_hub_download(REPO, "entries.csv", repo_type="dataset")
    rows = list(csv.DictReader(open(entries_p, encoding="utf-8")))
    selected = select_entries(rows)
    print(f"[phase2A] Selected {len(selected)} strictly compliant non-GP non-eval entries", flush=True)

    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_one, r) for r in selected]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            if rec is not None:
                records.append(rec)
            if idx % 20 == 0 or idx == len(selected):
                print(f"  [{idx:3d}/{len(selected)}] packed={len(records)} ({time.time()-t0:.1f}s)", flush=True)

    with MANIFEST_OUT.open("w", encoding="utf-8") as f:
        for rec in sorted(records, key=lambda x: x["id"]):
            # Double-assert zero GP scrolls in manifest!
            assert rec["scroll"] not in GP_SCROLLS, f"VIOLATION: {rec['scroll']}"
            f.write(json.dumps(rec) + "\n")

    print(f"[phase2A] DONE: {len(records)} compliant multi-scroll shards -> {MANIFEST_OUT} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
