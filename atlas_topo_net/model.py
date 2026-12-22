"""AtlasTopoNet: Topology-Aware Anti-Merge 3D Recto Surface Model for Herculaneum Scrolls.

Built on the compliant ScrollPrize DINOvol backbone (scrollprize/g256_compassrope_qknorm_step_781000)
with four principled upgrades targeting crushed-sheet Merge VOI and surface Dice:
  1. Anti-aliased trilinear + Conv3d multi-scale decoder (eliminates ConvTranspose3d checkerboard aliasing).
  2. Parallel multi-scale dilated 3D context (d=1, d=2) + Squeeze-Excitation at /2 and /1 full resolution.
  3. Unfrozen high-resolution convolutional stem (`deeper_embed`) + deep ViT blocks with Layer-Wise LR Decay.
  4. Multi-task 26-connectivity sheet-separation affinity head (13 undirected 3D neighbor edges) + Voronoi
     valley-crease head + deep supervision at /2.

Drop-in compatible with `atlas-mini-h` inference API: returns `(band_logits, normals)` by default, or
full dict with `aff_logits` & `valley_logits` when `return_aux=True`.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

# Use standalone vendored MIT DINOvol backbone directly (zero external villa repo required!)
try:
    from atlas_ink_3d.models.dinovol.vendor_model import DinoVitStudentTeacher as _VendorDino
    from atlas_ink_3d.models.atlas_blocks import ensure_compass_backbone_weights as _ensure_compass_bb
    def build_backbone(cfg):
        return _VendorDino._build_backbone(cfg)
    _HAS_VENDOR_DINO = True
except Exception:
    _HAS_VENDOR_DINO = False
    for _p in (
        os.environ.get("DINOVOL_PATH"),
        str(Path(__file__).resolve().parent.parent / "villa" / "dinovol"),
        "/data2/lx/vesuvius_next/upstream/villa/dinovol",
    ):
        if _p and Path(_p).exists() and _p not in sys.path:
            sys.path.insert(0, _p)
    from dinovol_2.model.backbone import build_backbone

BASE_REPO = "scrollprize/g256_compassrope_qknorm_step_781000"
BASE_REVISION = "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae"
BASE_FILE = "g256_compass_qknorm_checkpoint_step_781000.pt"
STRIDE = 8
BACKBONE = {
    "attention_type": "full", "input_channels": 1, "global_crops_size": (256, 256, 256),
    "local_crops_size": (96, 96, 96), "embed_dim": 480, "patch_size": (8, 8, 8), "embedding_type": "deeper",
    "deeper_embed_batch_chunk_size": None, "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2], "deeper_embed_stem_channels": 32, "deeper_embed_stem_type": "conv",
    "deeper_embed_depth_per_level": [1, 2, 2, 1], "deeper_embed_use_stem": True, "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": True, "depth": 10, "num_heads": 10, "qkv_bias": False, "qkv_fused": True,
    "qk_norm": True, "mlp_ratio": 7.2, "swiglu_mlp": True, "scale_mlp": False, "scale_attn_inner": False,
    "proj_drop_rate": 0.0, "attn_drop_rate": 0.0, "drop_path_rate": 0.3, "drop_path_uniform": False,
    "init_values": 1e-05, "use_abs_pos_emb": False, "use_rot_pos_emb": True, "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False, "untie_global_and_local_cls_norm": True, "block_chunks": 0,
    "rope_type": "compass",
    "rope_kwargs": {"shift_coords": 1.5, "jitter_coords": 1.5, "rescale_coords": 2.5, "base": 100.0,
                    "normalize_coords": "separate"},
    "attention_backend": "flash", "checkpoint_save_attention": False, "deeper_embed_norm_backend": "torch",
}

def standardise(ct):
    x = ct.float()
    x = x[:, None] if x.ndim == 4 else x
    return (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True).clamp(min=1.)




LOCAL_BACKBONE_CKPT = Path(os.environ.get("DINOVOL_CKPT", "/data2/lx/vesuvius_next/weights/" + BASE_FILE))

# 13 undirected 3D neighbor offsets covering ALL 26-connectivity edges of scipy.ndimage.label(ones(3,3,3))
# Each offset (dz, dy, dx) is paired with its symmetric negative; together they span all 26 neighbors!
AFF26_OFFSETS = (
    # 3 axial (6-connectivity)
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    # 6 face-diagonals (18-connectivity)
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
    # 4 space-diagonals (26-connectivity)
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
)


class SE3d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, mid, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True):
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, out_ch)
        self.se = SE3d(out_ch) if use_se else nn.Identity()
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        y = F.silu(self.norm1(self.conv1(x)))
        y = self.se(self.norm2(self.conv2(y)))
        return F.silu(y + self.skip(x))


class MultiScaleContext3d(nn.Module):
    """Parallel local (d=1) + wider sheet-spacing (d=2) residual context block at full/half resolution."""
    def __init__(self, ch: int):
        super().__init__()
        half = ch // 2
        g = 8 if ch % 8 == 0 else 4
        self.b1 = nn.Conv3d(ch, half, 3, padding=1, dilation=1, bias=False)
        self.b2 = nn.Conv3d(ch, ch - half, 3, padding=2, dilation=2, bias=False)
        self.norm1 = nn.GroupNorm(g, ch)
        self.fuse = nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, ch)
        self.se = SE3d(ch)

    def forward(self, x):
        y = torch.cat((self.b1(x), self.b2(x)), dim=1)
        y = F.silu(self.norm1(y))
        y = self.se(self.norm2(self.fuse(y)))
        return F.silu(y + x)


def reduce_block(in_ch: int, out_ch: int):
    g = 8 if out_ch % 8 == 0 else 4
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 1, bias=False),
        nn.GroupNorm(g, out_ch),
        nn.SiLU(inplace=True),
    )


class UpConv3d(nn.Module):
    """Anti-aliased trilinear upsampling + 3x3x3 conv (no ConvTranspose3d checkerboard)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        return self.conv(x)


class TopoDecoder(nn.Module):
    def __init__(self, widths=(192, 128, 80, 48), n_aff=len(AFF26_OFFSETS)):
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens = reduce_block(480, c3)
        self.bottom = ResBlock3d(c3, c3)

        self.skip2 = reduce_block(128, c2)
        self.up2 = UpConv3d(c3, c2)
        self.block2 = ResBlock3d(2 * c2, c2)

        self.skip1 = reduce_block(64, c1)
        self.up1 = UpConv3d(c2, c1)
        self.block1 = ResBlock3d(2 * c1, c1)
        self.ctx1 = MultiScaleContext3d(c1)
        self.band_ds1 = nn.Conv3d(c1, 1, 1)  # /2 deep supervision

        self.skip0 = reduce_block(32, c0)
        self.up0 = UpConv3d(c1, c0)
        self.block0 = ResBlock3d(2 * c0 + 1, c0)
        self.ctx0 = MultiScaleContext3d(c0)
        self.refine = ResBlock3d(c0, c0)

        # Primary heads (exact AtlasMiniH contract)
        self.band = nn.Conv3d(c0, 1, 1)
        self.normal = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0, 3, 1),
        )
        # Auxiliary topology heads
        self.aff = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0, n_aff, 1),
        )
        self.valley = nn.Sequential(
            nn.Conv3d(c0, c0 // 2, 3, padding=1, bias=False),
            nn.GroupNorm(8 if (c0 // 2) % 8 == 0 else 4, c0 // 2),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0 // 2, 1, 1),
        )

    def _stage1(self, x, s1):
        return self.ctx1(self.block1(torch.cat((self.up1(x), self.skip1(s1)), dim=1)))

    def _stage0(self, x1, s0, ct):
        x0 = self.block0(torch.cat((self.up0(x1), self.skip0(s0), ct.to(x1.dtype)), dim=1))
        return self.refine(self.ctx0(x0))

    def forward(self, ct, tokens, skips, return_aux: bool = False):
        x = self.bottom(self.tokens(tokens))
        x = self.block2(torch.cat((self.up2(x), self.skip2(skips[2])), dim=1))
        if self.training:
            x1 = _ckpt(self._stage1, x, skips[1], use_reentrant=False)
            x0 = _ckpt(self._stage0, x1, skips[0], ct, use_reentrant=False)
        else:
            x1 = self._stage1(x, skips[1])
            x0 = self._stage0(x1, skips[0], ct)
        band = self.band(x0).float()
        normal = F.normalize(self.normal(x0).float(), dim=1, eps=1e-6)
        if not return_aux:
            return band, normal
        return dict(
            band=band,
            normal=normal,
            aff=self.aff(x0).float(),
            valley=self.valley(x0).float(),
            band_ds1=self.band_ds1(x1).float(),
        )


def _extract_teacher_backbone_state(ckpt: dict) -> dict[str, torch.Tensor]:
    """Pure-PyTorch extractor for `g256_compass_qknorm_checkpoint_step_781000.pt` or range-fetched backbone."""
    if isinstance(ckpt, dict) and "method" in ckpt and isinstance(ckpt["method"], dict):
        teacher = ckpt["method"]["state"]["teacher"]
        return {k[len("backbone.") :]: v for k, v in teacher.items() if k.startswith("backbone.")}
    if isinstance(ckpt, dict) and any(k.startswith("backbone.") for k in ckpt):
        return {k[len("backbone.") :]: v for k, v in ckpt.items() if k.startswith("backbone.")}
    return ckpt


def load_base_backbone_state(ckpt_path: Path = LOCAL_BACKBONE_CKPT):
    p = Path(ckpt_path)
    if p.exists():
        return _extract_teacher_backbone_state(torch.load(str(p), map_location="cpu", weights_only=False))
    if _HAS_VENDOR_DINO:
        bb_cache = Path(__file__).resolve().parent.parent / "weights/dinovol_g256_compass_781k_backbone.pt"
        dl = _ensure_compass_bb(bb_cache)
        return torch.load(str(dl), map_location="cpu", weights_only=True)
    from huggingface_hub import hf_hub_download
    dl = Path(hf_hub_download(BASE_REPO, BASE_FILE, revision=BASE_REVISION))
    return _extract_teacher_backbone_state(torch.load(str(dl), map_location="cpu", weights_only=False))


class AtlasTopoNet(nn.Module):
    def __init__(self, widths=(192, 128, 80, 48), grad_checkpointing=False, load_base=True, ckpt_path=LOCAL_BACKBONE_CKPT):
        super().__init__()
        self.widths = tuple(widths)
        self.backbone = build_backbone(dict(BACKBONE, grad_checkpointing=grad_checkpointing))
        if load_base:
            self.backbone.load_state_dict(load_base_backbone_state(Path(ckpt_path)), strict=True)
        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0
        self.decoder = TopoDecoder(widths=widths)
        self.unfrozen_blocks = 0
        self.unfrozen_embed = False
        self.set_trainable(blocks=0, unfreeze_embed=False)

    def set_trainable(self, blocks: int = 0, unfreeze_embed: bool = False):
        self.unfrozen_blocks = int(blocks)
        self.unfrozen_embed = bool(unfreeze_embed)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if blocks > 0:
            for block in self.backbone.blocks[-blocks:]:
                for p in block.parameters():
                    p.requires_grad_(True)
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)
        if unfreeze_embed:
            for p in self.backbone.down_projection.parameters():
                p.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # keep deterministic RoPE & disable drop_path for voxel-aligned skips
        return self

    def forward(self, ct, return_aux: bool = False):
        x = standardise(ct)
        b, _, d, h, w = x.shape
        tuned = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(tuned and torch.is_grad_enabled()):
            features = self.backbone.forward_features(x)
        tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
        return self.decoder(x, tokens, features["embed_skips"][:3], return_aux=return_aux)

    def released_state(self):
        """Save all trainable/modified weights (decoder + unfrozen backbone blocks + norm + down_projection)."""
        n_tot = len(self.backbone.blocks)
        block_prefixes = tuple(f"backbone.blocks.{i}." for i in range(n_tot - self.unfrozen_blocks, n_tot))
        out = {}
        for k, v in self.named_parameters():
            keep = (
                k.startswith("decoder.")
                or (self.unfrozen_blocks > 0 and (k.startswith("backbone.norm.") or k.startswith(block_prefixes)))
                or (self.unfrozen_embed and k.startswith("backbone.down_projection."))
            )
            if keep:
                out[k] = v.detach().float().cpu().contiguous()
        return out

    @classmethod
    def from_pretrained(cls, path, widths=(192, 128, 80, 48), ckpt_path=LOCAL_BACKBONE_CKPT):
        from safetensors.torch import load_file
        model = cls(widths=widths, load_base=True, ckpt_path=ckpt_path)
        state = load_file(str(path))
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and not any(k.startswith("decoder.") for k in missing), (missing, unexpected)
        return model.eval()


@torch.inference_mode()
def predict_topo(model, ct, return_aux: bool = False, tta: bool = False):
    """Inference for uint8 CT (Z, Y, X). Supports optional 4x dihedral TTA."""
    shape = ct.shape
    padded = np.pad(ct, [(0, (-s) % STRIDE) for s in shape], mode="edge")
    device = next(model.decoder.parameters()).device
    inside = tuple(slice(0, s) for s in shape)

    def run_single(arr):
        t = torch.from_numpy(np.ascontiguousarray(arr))[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(t, return_aux=return_aux)
        if not return_aux:
            band, normal = out
            return band[0, 0][inside].float().sigmoid().cpu().numpy(), normal[0][(slice(None), *inside)].float().cpu().numpy()
        return (
            out["band"][0, 0][inside].float().sigmoid().cpu().numpy(),
            out["normal"][0][(slice(None), *inside)].float().cpu().numpy(),
            out["aff"][0][(slice(None), *inside)].float().sigmoid().cpu().numpy(),
            out["valley"][0, 0][inside].float().sigmoid().cpu().numpy(),
        )

    if not tta:
        return run_single(padded)

    # 4x XY flip TTA (only averages band & valley; normals aligned)
    transforms = [
        (lambda a: a, lambda a: a, (1, 1, 1)),
        (lambda a: np.flip(a, 1), lambda a: np.flip(a, 1), (1, -1, 1)),
        (lambda a: np.flip(a, 2), lambda a: np.flip(a, 2), (-1, 1, 1)),
        (lambda a: np.flip(np.flip(a, 1), 2), lambda a: np.flip(np.flip(a, 1), 2), (-1, -1, 1)),
    ]
    b_sum = np.zeros(shape, dtype=np.float32)
    n_sum = np.zeros((3, *shape), dtype=np.float32)
    v_sum = np.zeros(shape, dtype=np.float32) if return_aux else None
    aff_0 = None
    for idx, (fwd, inv, nsgn) in enumerate(transforms):
        res = run_single(fwd(padded))
        b_sum += inv(res[0])
        n_inv = np.stack([inv(res[1][c]) * nsgn[c] for c in range(3)], axis=0)
        if idx == 0:
            n_ref = n_inv
            n_sum += n_inv
            if return_aux:
                aff_0 = res[2]
                v_sum += inv(res[3])
        else:
            # Align sign of undirected normal to n_ref before averaging
            sign = np.where((n_inv * n_ref).sum(0, keepdims=True) < 0, -1.0, 1.0)
            n_sum += n_inv * sign
            if return_aux:
                v_sum += inv(res[3])
    b_avg = b_sum / len(transforms)
    n_avg = n_sum / np.maximum(np.linalg.norm(n_sum, axis=0, keepdims=True), 1e-6)
    if not return_aux:
        return b_avg, n_avg
    return b_avg, n_avg, aff_0, v_sum / len(transforms)


if __name__ == "__main__":
    # Quick synthetic self-test on GPU (without loading backbone ckpt)
    device = "cuda:6" if torch.cuda.is_available() and torch.cuda.device_count() > 6 else "cuda:0"
    m = AtlasTopoNet(load_base=False, grad_checkpointing=True).to(device)
    m.set_trainable(blocks=6, unfreeze_embed=True)
    n_tot = sum(p.numel() for p in m.parameters())
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_dec = sum(p.numel() for p in m.decoder.parameters())
    x = torch.randint(0, 255, (2, 128, 128, 128), dtype=torch.uint8, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(x, return_aux=True)
    loss = out["band"].mean() + out["normal"].mean() + out["aff"].mean() + out["valley"].mean() + out["band_ds1"].mean()
    loss.backward()
    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
    print(f"AtlasTopoNet self-test OK! total={n_tot/1e6:.2f}M trainable={n_tr/1e6:.2f}M decoder={n_dec/1e6:.2f}M "
          f"BS=2 peak_vram={mem_gb:.2f}GB shapes={{k: tuple(v.shape) for k, v in out.items()}}")


predict = predict_topo
