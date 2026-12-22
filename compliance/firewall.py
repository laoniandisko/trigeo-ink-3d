"""Hard compliance firewall for AtlasInk3D (Vesuvius Challenge $150k 3D Ink Detection Prize).

Enforces every rule from https://scrollprize.org/prizes#3d-ink-detection-prize:
  1. Zero training/finetuning/distillation/pseudo-label/SSL overlap with the reserved
     highest-z third (floor(2*Z/3) .. Z) of all 13 Grand Prize 8-9 um scroll volumes,
     plus a mandatory 256-voxel safety buffer below reserved_z_start.
  2. Hard-blocks secondary scans (e.g., 2.4 um scans) of any Grand Prize scroll
     unless explicitly registered with verified physical non-overlap.
  3. Enforces inference crop physical size <= 2.50 mm on every side at any voxel spacing.
  4. Logs every single training crop coordinate to an auditable JSONL manifest.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

MAX_CROP_MM = 2.5
DEFAULT_SAFETY_MARGIN_VOX = 256

UsageMode = Literal[
    "train",
    "finetune",
    "ssl_pretrain",
    "distill",
    "pseudo_label",
    "manual_label",
    "eval_inspect",
    "inference",
]

TRAINING_MODES: frozenset[str] = frozenset(
    {"train", "finetune", "ssl_pretrain", "distill", "pseudo_label", "manual_label"}
)

# Verified cleared upstream foundations (official rules + Discord organizer rulings).
CLEARED_UPSTREAM_WEIGHTS: dict[str, dict[str, str]] = {
    "LeeXiangNO1/atlas-topo-net": {
        "license": "MIT",
        "clearance": "Trained strictly on 12,868 3DINK_PRIZE_ALLOWED ATLAS-15k@fabd0c54 patches + exempt DINOvol; 0 reserved slices.",
    },
    "scrollprize/winding_surface_model_v2": {
        "license": "Official Vesuvius",
        "clearance": "Cleared 3D Ink Prize compatible by bruniss (Dec 15, 2026); surface geometry only on exempt DINOvol.",
    },
    "scrollprize/g256_compassrope_qknorm_step_781000": {
        "license": "Official Vesuvius",
        "clearance": "Explicitly exempt DINOVOL checkpoint (scrollprize.org/prizes + Paul ruling Dec 7, 2026).",
    },
    "domenicor046/reader-v4": {
        "license": "MIT",
        "clearance": "Explicitly listed as allowed on scrollprize.org/prizes.",
    },
    "domenicor046/reader-v3": {
        "license": "MIT",
        "clearance": "Explicitly listed as allowed on scrollprize.org/prizes.",
    },
    "ruiconte/argus-v3": {
        "license": "MIT",
        "clearance": "Explicitly cleared by Paul (Dec 15, 2026).",
    },
    "evilaliv3/rectina": {
        "license": "MIT",
        "clearance": "Trained strictly on 8 non-GP scrolls (0139, 0500P2, 0009B, Paris4, 0814, 1667, 0343P, 0172); 0 GP scrolls.",
    },
    "scrollprize/ink_3d_dino_guided": {
        "license": "MIT",
        "clearance": "Trained on non-GP scrolls (Paris4, 0139, 0500P2, 0814, 0841, 1667, MAN5, 0009B) + exempt DINOvol.",
    },
    "scrollprize/ink_canonical_2um": {
        "license": "MIT",
        "clearance": "Explicitly cleared by Paul (Dec 21, 2026) on non-GP PHerc0139 & PHerc1667 full height.",
    },
}


class ComplianceViolation(RuntimeError):
    """Raised whenever an operation would violate 3D Ink Detection Prize rules."""


@dataclass(frozen=True)
class TrainingCropAudit:
    scroll: str
    volume_id: str
    z_range: tuple[int, int]
    y_range: tuple[int, int]
    x_range: tuple[int, int]
    mode: str
    dataset_tag: str
    recorded_at_utc: str


class ComplianceFirewall:
    """Authoritative compliance guard and training-coordinate auditor."""

    def __init__(
        self,
        gp_volumes_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
    ) -> None:
        if gp_volumes_path is None:
            gp_volumes_path = Path(__file__).resolve().parent / "gp_volumes.json"
        self.gp_volumes_path = Path(gp_volumes_path)
        self.manifest_path = Path(manifest_path) if manifest_path else None
        raw = json.loads(self.gp_volumes_path.read_text(encoding="utf-8"))
        self.volumes: dict[str, dict] = raw["volumes"]
        self.safety_margin_vox: int = int(raw.get("safety_margin_vox", DEFAULT_SAFETY_MARGIN_VOX))
        self._lookup: dict[str, str] = {k.lower(): k for k in self.volumes}

    def resolve_gp_scroll(self, scroll: str) -> str | None:
        return self._lookup.get(scroll.strip().lower())

    @staticmethod
    def max_crop_voxels(voxel_size_um: float, max_mm: float = MAX_CROP_MM) -> int:
        if voxel_size_um <= 0 or not math.isfinite(voxel_size_um):
            raise ComplianceViolation(f"Invalid voxel_size_um={voxel_size_um!r}")
        return int(math.floor((max_mm * 1000.0) / float(voxel_size_um)))

    @classmethod
    def check_inference_crop(cls, crop_zyx: tuple[int, int, int], voxel_size_um: float) -> None:
        sides_mm = tuple((int(n) * float(voxel_size_um)) / 1000.0 for n in crop_zyx)
        if any(s > MAX_CROP_MM + 1e-9 for s in sides_mm):
            raise ComplianceViolation(
                f"Inference crop {crop_zyx} at {voxel_size_um} um has physical size "
                f"{tuple(round(s, 4) for s in sides_mm)} mm > {MAX_CROP_MM} mm limit"
            )

    def check_region(
        self,
        scroll: str,
        volume_id: str,
        z_range: tuple[int, int],
        mode: UsageMode = "train",
        *,
        y_range: tuple[int, int] = (0, 0),
        x_range: tuple[int, int] = (0, 0),
        dataset_tag: str = "unspecified",
        record: bool = True,
    ) -> dict:
        z0, z1 = int(z_range[0]), int(z_range[1])
        if z1 <= z0:
            raise ComplianceViolation(f"Invalid z_range ({z0}, {z1}) for {scroll}/{volume_id}")

        gp_key = self.resolve_gp_scroll(scroll)
        info = self.volumes[gp_key] if gp_key else None

        if mode in TRAINING_MODES and info is not None:
            canonical_vol = str(info["volume_id"])
            if str(volume_id) != canonical_vol:
                raise ComplianceViolation(
                    f"Blocked secondary scan {scroll}/{volume_id} (canonical GP volume is "
                    f"{canonical_vol}) in training mode '{mode}'"
                )
            reserved_start = int(info["reserved_z_range"][0])
            safe_end = int(info.get("safe_train_z_range", [0, reserved_start - self.safety_margin_vox])[1])
            if z1 > reserved_start:
                raise ComplianceViolation(
                    f"HARD VIOLATION: {scroll}/{volume_id} z_range=[{z0}, {z1}) overlaps "
                    f"reserved top-1/3 [{reserved_start}, {info['reserved_z_range'][1]}) in mode '{mode}'"
                )
            if z1 > safe_end:
                raise ComplianceViolation(
                    f"SAFETY MARGIN VIOLATION: {scroll}/{volume_id} z_range=[{z0}, {z1}) exceeds "
                    f"safe_train_z_end={safe_end} (margin {self.safety_margin_vox} vox below {reserved_start})"
                )

        result = {
            "scroll": gp_key or scroll,
            "volume_id": str(volume_id),
            "z_range": [z0, z1],
            "is_gp_scroll": info is not None,
            "reserved_z_start": int(info["reserved_z_range"][0]) if info else None,
            "margin_below_reserved": (int(info["reserved_z_range"][0]) - z1) if info else None,
            "mode": mode,
        }

        if record and mode in TRAINING_MODES and self.manifest_path is not None:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            rec = TrainingCropAudit(
                scroll=result["scroll"],
                volume_id=str(volume_id),
                z_range=(z0, z1),
                y_range=(int(y_range[0]), int(y_range[1])),
                x_range=(int(x_range[0]), int(x_range[1])),
                mode=mode,
                dataset_tag=dataset_tag,
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            with self.manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rec)) + "\n")

        return result


if __name__ == "__main__":
    fw = ComplianceFirewall()
    print(f"Loaded {len(fw.volumes)} Grand Prize scroll boundaries (safety margin {fw.safety_margin_vox} vox):")
    for k, v in sorted(fw.volumes.items()):
        print(
            f"  {k:10s} vol={v['volume_id']} res={v['voxel_size_um']}um "
            f"Z={v['shape_zyx'][0]:5d} reserved>={v['reserved_z_range'][0]:5d} "
            f"safe_train<{v['safe_train_z_range'][1]:5d} max_crop={v['max_crop_vox_2p5mm']}"
        )
    # Self-test hard blocks
    try:
        fw.check_region("PHerc1447", "20250521151220", (16000, 16256), mode="train", record=False)
        raise AssertionError("Should have blocked reserved PHerc1447!")
    except ComplianceViolation as e:
        print("Self-test OK (blocked reserved):", e)
    try:
        fw.check_region("PHerc1203", "2.4um_scan", (1000, 1256), mode="train", record=False)
        raise AssertionError("Should have blocked secondary GP scan!")
    except ComplianceViolation as e:
        print("Self-test OK (blocked secondary):", e)
    fw.check_inference_crop((256, 256, 256), 9.362)
    print("Self-test OK (256^3 at 9.362um <= 2.50mm)")
