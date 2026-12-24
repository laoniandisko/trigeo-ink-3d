"""Automated Compliance, Locality (<=2.50mm), and Zero-Leak Audit Suite for TriGeoInk3D."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GP_VOLS = ROOT / "compliance/gp_volumes.json"
MANIFEST_DIR = ROOT / "compliance/manifests"

FORBIDDEN_EVAL_SCROLLS = {
    "PHerc1447", "PHerc0814", "PHerc0009B",
    "PHerc0211", "PHerc0358", "PHerc1218", "PHerc0191", "PHerc0813",
    "PHerc0846A",
}


def test_compliance_firewall_blocks_reserved_gp_top_third():
    from compliance.firewall import ComplianceFirewall

    fw = ComplianceFirewall(GP_VOLS)
    gp = json.loads(GP_VOLS.read_text(encoding="utf-8"))["volumes"]

    for scroll, info in gp.items():
        rz0, rz1 = info["reserved_z_range"]
        vid = info["volume_id"]
        # Training inside reserved top-1/3 MUST raise
        with pytest.raises(Exception):
            fw.check_region(scroll, vid, (rz0, rz0 + 256), mode="train", dataset_tag="pytest")
        # Training inside safety margin (within 256 vox below reserved Z) MUST raise
        with pytest.raises(Exception):
            fw.check_region(scroll, vid, (rz0 - 200, rz0 + 56), mode="train", dataset_tag="pytest")
        # Training strictly below safe_train_z_range MUST pass
        safe_hi = info["safe_train_z_range"][1]
        if safe_hi >= 512:
            fw.check_region(scroll, vid, (100, 356), mode="train", dataset_tag="pytest")


def test_training_manifests_zero_reserved_and_zero_eval_leak():
    from compliance.firewall import ComplianceFirewall

    fw = ComplianceFirewall(GP_VOLS)
    gp = json.loads(GP_VOLS.read_text(encoding="utf-8"))["volumes"]

    for mf_name in ("phase2_master_train_manifest.jsonl", "phase4_refiner_cubes.jsonl"):
        mp = MANIFEST_DIR / mf_name
        if not mp.exists():
            continue
        lines = [l for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) > 0
        for line in lines:
            rec = json.loads(line)
            sc = rec["scroll"]
            assert sc not in FORBIDDEN_EVAL_SCROLLS, f"Eval scroll leaked into {mf_name}: {rec}"
            assert "w044" not in str(rec.get("id", "")).lower(), f"w044 leaked into {mf_name}: {rec}"
            if sc in gp and "z_range" in rec:
                z0, z1 = int(rec["z_range"][0]), int(rec["z_range"][1])
                fw.check_region(sc, gp[sc]["volume_id"], (z0, z1), mode="train", dataset_tag="pytest_manifest")
                if sc == "PHerc0800":
                    assert not (9600 <= z0 <= 11200), f"PHerc0800 eval crop overlap: {rec}"


    # Also audit portable compliance/training_regions.csv shipped in release
    csv_p = ROOT / "compliance/training_regions.csv"
    if csv_p.exists():
        import csv
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0
        for row in rows:
            sc = row["scroll"]
            assert sc not in FORBIDDEN_EVAL_SCROLLS, f"Eval scroll leaked into training_regions.csv: {row}"
            assert "w044" not in row["sample_id"].lower(), f"w044 leaked into training_regions.csv: {row}"
            if sc in gp and row.get("z_min") and row.get("z_max"):
                z0, z1 = int(row["z_min"]), int(row["z_max"])
                fw.check_region(sc, gp[sc]["volume_id"], (z0, z1), mode="train", dataset_tag="pytest_csv")
                if sc == "PHerc0800":
                    assert not (9600 <= z0 <= 11200), f"PHerc0800 eval crop overlap: {row}"


def test_crop_size_within_2p5mm_rule_all_gp_scrolls():
    gp = json.loads(GP_VOLS.read_text(encoding="utf-8"))["volumes"]
    side = 256
    for scroll, info in gp.items():
        vox_um = float(info["voxel_size_um"])
        crop_mm = side * vox_um / 1000.0
        assert crop_mm <= 2.50, f"{scroll}: 256 vox * {vox_um} um = {crop_mm:.3f} mm > 2.50 mm!"


def test_zero_private_v28_weights_and_standalone_imports():
    forbidden_tokens = ("v2p8_weights", "argus_peel_v7", "reader_v3_peel_v7", "sf3_ckpt", "sign_head_sf3", "reader-v5.pt")
    check_files = list((ROOT / "atlas_ink_3d").rglob("*.py")) + list((ROOT / "tools").rglob("*.py")) + [ROOT / "predict_volume.py", ROOT / "open_reader_v5_mit.py"]
    for py_path in check_files:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                assert "v2p8" not in mod and "sf3" not in mod, f"Forbidden import {mod} in {py_path.name}"
                assert not mod.startswith("ink3d"), f"Non-standalone external import '{mod}' in {py_path}"
        for tok in forbidden_tokens:
            assert tok not in src, f"Forbidden private reference '{tok}' found in {py_path.name}"


def test_v2_config_and_vol3d_mit_architecture():
    import torch
    from atlas_ink_3d.models.reader_v5_mit import AtlasReaderV5MIT, LAYERS

    for cfg_name in ("configs/trigeo_ink_3d_v2.json", "configs/atlas_ink_3d_v2.json"):
        v2_cfg = json.loads((ROOT / cfg_name).read_text(encoding="utf-8"))
        assert v2_cfg["hf_repo"] == "LeeXiangNO1/trigeo-ink-3d"
        assert v2_cfg["geometry_mode"] == "trigeo"
        assert abs(sum(v2_cfg["trigeo_weights"].values()) - 1.0) < 1e-6
        assert abs(sum(v2_cfg["dual_weights"].values()) - 1.0) < 1e-6
        assert v2_cfg["vol3d_reader_ckpt"].endswith("atlas_reader_v5_mit_v2.pth")
    m = AtlasReaderV5MIT(widths=(8, 16, 32, 64, 96, 128), w_plain=0.45).eval()
    with torch.no_grad():
        lg, dz, pol = m(torch.zeros((1, 1, LAYERS, 32, 32)))
    assert lg.shape == (1, 1, 32, 32)
    assert dz.shape == (1, 1, 32, 32)
    assert pol.shape == (1,)


def test_v3_dual_physics_and_open_reader_mit_architectures():
    import torch
    from atlas_ink_3d.models.dual_physics_v5_mit import DualPhysicsReaderV5MIT
    from atlas_ink_3d.models.ssr_restorer import UNet3DRestorer, build_input

    # 1. OpenReaderV5-MIT (1-ch universal MIT replacement for CC-BY-NC Reader V5)
    m1 = DualPhysicsReaderV5MIT(in_ch=1, widths=(8, 16, 32, 64, 96, 128)).eval()
    with torch.no_grad():
        lg1, dz1, pol1 = m1(torch.zeros((1, 1, 21, 32, 32)))
    assert lg1.shape == (1, 1, 32, 32)
    assert dz1.shape == (1, 1, 32, 32)
    assert pol1.shape == (1,)

    # 2. DualPhysicsReaderV5-MIT (2-ch [Native CT, SSR CT] + Physics-Gating Stem + Fiber-Polarity Head)
    m2 = DualPhysicsReaderV5MIT(in_ch=2, widths=(8, 16, 32, 64, 96, 128)).eval()
    with torch.no_grad():
        lg2, dz2, pol2 = m2(torch.zeros((1, 2, 21, 32, 32)))
    assert lg2.shape == (1, 1, 32, 32)
    assert dz2.shape == (1, 1, 32, 32)
    assert pol2.shape == (1,)

    # 3. Pure-local MIT SSR Fresnel Deconvolution restorer
    ssr = UNet3DRestorer(in_ch=2, base_ch=8, scale=2).eval()
    with torch.no_grad():
        inp = build_input(torch.zeros((16, 16, 16)), use_dog=True)[None]
        out = ssr(inp)
    assert out.shape == (1, 1, 32, 32, 32)


def test_v3_zero_leak_manifest_and_config():
    import csv
    from compliance.firewall import ComplianceFirewall

    # 1. Audit v3 zero-leak training corpus (ZERO PHerc0841, PHerc0846A, GP eval holdouts + firewall Z-range checks!)
    fw = ComplianceFirewall(GP_VOLS)
    gp = json.loads(GP_VOLS.read_text(encoding="utf-8"))["volumes"]
    csv_v3 = ROOT / "compliance/training_regions_v3_zeroleak.csv"
    assert csv_v3.exists(), "Missing compliance/training_regions_v3_zeroleak.csv"
    with csv_v3.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 488
    forbidden_v3 = FORBIDDEN_EVAL_SCROLLS | {"PHerc0841"}
    gp_checked = 0
    for row in rows:
        sc = row["scroll"]
        assert sc not in forbidden_v3, f"V3 zero-leak violation: {sc} in {row}"
        assert "0841" not in json.dumps(row).lower(), f"0841 token in {row}"
        assert "0846a" not in json.dumps(row).lower(), f"0846a token in {row}"
        assert "w044" not in json.dumps(row).lower(), f"w044 token in {row}"
        if sc in gp:
            z0, z1 = int(row["z_min"]), int(row["z_max"])
            marg = int(row["margin_below_reserved_vox"])
            assert marg >= 1742, f"Insufficient GP Z safety margin ({marg}) on {row}"
            fw.check_region(sc, gp[sc]["volume_id"], (z0, z1), mode="train", dataset_tag="pytest_v3_csv")
            if sc == "PHerc0800":
                assert not (9600 <= z0 <= 11200), f"PHerc0800_blank overlap: {row}"
            gp_checked += 1
    assert gp_checked == 132, f"Expected 132 GP hard-neg rows checked, got {gp_checked}"

    # 2. Audit configs/trigeo_ink_3d_v3.json schema & normalized weights
    cfg = json.loads((ROOT / "configs/trigeo_ink_3d_v3.json").read_text(encoding="utf-8"))
    assert cfg["license"] == "MIT"
    assert cfg["hf_repo"] == "LeeXiangNO1/trigeo-ink-3d"
    assert cfg["auto_orient_polarity"] is True
    assert abs(sum(cfg["trigeo_v3_weights"].values()) - 1.0) < 1e-6
    assert abs(sum(r["weight"] for r in cfg["native_readers"]) - 1.0) < 1e-6
    assert abs(sum(r["weight"] for r in cfg["readers"]) - 1.0) < 1e-6
    assert cfg["ssr_tile"] == 132

    # 3. Verify v3_engine parses cleanly and exposes TriGeoInk3Dv3Predictor + requirements include einops & Pillow
    tree = ast.parse((ROOT / "atlas_ink_3d/v3_engine.py").read_text(encoding="utf-8"))
    cls_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    assert "TriGeoInk3Dv3Predictor" in cls_names
    req_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "einops" in req_txt and "pillow" in req_txt

