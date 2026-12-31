"""
runCoCADose.py
==============

Self-contained training and application driver for CoCADose, a contrastive
cross-attention dose-correction network for real-time MRI-guided adaptive
radiotherapy (MRgRT).

The script supports two modes, selected by the RUN_MODE switch below:

  * "train": trains the network on triplet units and validates on pair units.
             Each input sample's own Monte Carlo dose is the regression label,
             while the shared reference dose is the strong prior that the
             predicted correction matrix is applied to. Training stops exactly
             as described in the manuscript: at most MAX_EPOCHS epochs, with
             early stopping when the validation L1 loss does not improve for
             EARLY_STOP_PATIENCE consecutive epochs. The best model and the
             final model are both saved locally.

  * "apply": loads a saved checkpoint and runs inference on the pair units of
             APPLY_SPLIT (validation or test). The predicted dose of every
             unit is written to disk as MetaImage (.mhd/.raw) volumes.

All inputs are MetaImage volumes on a common grid (864 x 864 x 417, float32).
The network consumes fixed PATCH_SIZE cubic patches (128^3 in the paper);
training samples random patches, while application uses a weighted sliding
window that covers the whole volume. No command-line arguments are used: every
setting is grouped in the CONFIGURATION section below.
"""

import os
import json
import math
import time
import csv

import numpy as np
import SimpleITK as sitk

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# CONFIGURATION
# ============================================================================

# Select the run mode: "train" or "apply".
RUN_MODE = "train"

# Data roots. The generated triplet/pair units live under these split folders.
DATA_ROOT = r"D:\Dose\Data1"
TRAIN_SPLIT = "training"      # triplet units
VALIDATION_SPLIT = "validation"  # pair units
TEST_SPLIT = "test"           # pair units

# Local outputs (checkpoints, logs, predicted doses).
OUTPUT_ROOT = r"D:\Dose\TrainingOutput"
CHECKPOINT_DIR = os.path.join(OUTPUT_ROOT, "checkpoints")
BEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "cocadose_best.pth")
FINAL_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "cocadose_final.pth")
LOG_FILE = os.path.join(OUTPUT_ROOT, "training_log.csv")
APPLY_PREDICTION_ROOT = os.path.join(OUTPUT_ROOT, "predicted_dose")

# Checkpoint used by the apply mode (defaults to the best training checkpoint).
APPLY_CHECKPOINT = BEST_CHECKPOINT
# Split whose pair units are processed in apply mode.
APPLY_SPLIT = TEST_SPLIT

# Network geometry.
PATCH_SIZE = 128              # cubic patch side length fed to the network
DIMS = [32, 64, 128, 256]     # channel widths at the four encoder levels
NUM_LATENTS = 8               # learnable latents per modality in E-CA
ECA_PATCH = 8                 # non-overlapping token patch size inside E-CA
DROP_PATH_RATE = 0.1

# Optimisation / training (Section 2.6 of the manuscript).
MAX_EPOCHS = 200              # hard upper bound on the number of epochs
EARLY_STOP_PATIENCE = 5       # stop after this many epochs without val improvement
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 1.0
BATCH_SIZE = 4                # number of input samples per optimizer step (even)
LAMBDA_RACOT = 0.3            # weight of the RACOT regularizer (lambda_1)
RACOT_MARGIN = 0.01           # RACOT margin (alpha)

# Number of random patches sampled from each triplet in every epoch.
PATCHES_PER_TRIPLET = 4
# Deterministic validation patches per pair unit, used to drive early stopping.
VAL_PATCHES_PER_UNIT = 16
# Sliding-window stride for application (half the patch => overlap).
SLIDING_STRIDE = PATCH_SIZE // 2

# Volume cache: keep the full decoded volumes in CPU RAM and reuse them.
CACHE_VOLUMES = True

# MetaImage file names used inside each unit sample folder.
ED_FILE = "ED.mhd"
SEG_FILE = "Seg.mhd"
DOSE_FILE = "dose.mhd"
# ============================================================================


# ============================================================================
# GENERIC UTILITIES
# ============================================================================

def ensure_dir(path):
    """Create a directory (and parents) if it does not already exist."""
    os.makedirs(path, exist_ok=True)
    return path


def list_subdirectories(path):
    """Return the names of the immediate subdirectories of a path."""
    if not os.path.isdir(path):
        return []
    return sorted(
        name for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
    )


def read_mhd_as_array(path):
    """Read a MetaImage volume into a float32 numpy array.

    Returns the array with the SimpleITK (z, y, x) axis order, which matches the
    on-disk grid used throughout the project.
    """
    image = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(image).astype(np.float32, copy=False)


def read_mhd_image(path):
    """Read a MetaImage as a SimpleITK image (kept for geometry reuse)."""
    return sitk.ReadImage(path)


def write_mhd_array(path, array, reference_image):
    """Write a float32 numpy array as MetaImage, copying a reference geometry.

    The output inherits the spacing, origin and direction of reference_image so
    that predicted doses stay physically aligned with the input data.
    """
    ensure_dir(os.path.dirname(path))
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32))
    image.CopyInformation(reference_image)
    sitk.WriteImage(image, path, useCompression=False)


# ============================================================================
# UNIT INDEXING
# ============================================================================

def _load_unit_json(unit_dir):
    """Locate and parse the single manifest JSON inside a generated unit."""
    for name in os.listdir(unit_dir):
        if name.endswith(".json"):
            with open(os.path.join(unit_dir, name), "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("no manifest json in %s" % unit_dir)


def index_triplet_units(split_dir):
    """Index every triplet unit under a training split.

    Each record describes the three sample folders (reference, input1, input2)
    together with their fraction and the common beam/control-point identifiers.
    """
    units = []
    for patient in list_subdirectories(split_dir):
        patient_dir = os.path.join(split_dir, patient)
        for unit_name in list_subdirectories(patient_dir):
            unit_dir = os.path.join(patient_dir, unit_name)
            meta = _load_unit_json(unit_dir)
            samples = meta["samples"]
            units.append({
                "kind": "triplet",
                "patient": patient,
                "unit": unit_name,
                "unit_dir": unit_dir,
                "beam": meta["anchor_segment"]["beam"],
                "cp": meta["anchor_segment"]["cp"],
                "reference": {
                    "fraction": samples["reference"]["fraction"],
                    "folder": samples["reference"]["folder"],
                },
                "input1": {
                    "fraction": samples["input1"]["fraction"],
                    "folder": samples["input1"]["folder"],
                },
                "input2": {
                    "fraction": samples["input2"]["fraction"],
                    "folder": samples["input2"]["folder"],
                },
            })
    return units


def index_pair_units(split_dir):
    """Index every pair unit under a validation/test split.

    Each record describes the reference sample and the current sample; the
    current sample's dose is the ground-truth label.
    """
    units = []
    for patient in list_subdirectories(split_dir):
        patient_dir = os.path.join(split_dir, patient)
        for unit_name in list_subdirectories(patient_dir):
            unit_dir = os.path.join(patient_dir, unit_name)
            meta = _load_unit_json(unit_dir)
            samples = meta["samples"]
            units.append({
                "kind": "pair",
                "patient": patient,
                "unit": unit_name,
                "unit_dir": unit_dir,
                "beam": meta["current_segment"]["beam"],
                "cp": meta["current_segment"]["cp"],
                "reference": {
                    "fraction": samples["reference"]["fraction"],
                    "folder": samples["reference"]["folder"],
                },
                "current": {
                    "fraction": samples["current"]["fraction"],
                    "folder": samples["current"]["folder"],
                },
            })
    return units


def sample_path(unit_dir, folder, file_name):
    """Absolute path of a modality file inside a unit sample folder."""
    return os.path.join(unit_dir, folder, file_name)


# ============================================================================
# VOLUME CACHE
# ============================================================================

class VolumeCache:
    """Lazy, content-deduplicated cache of full MetaImage volumes.

    Volumes are keyed by (modality, fraction, beam) rather than by file path:
    the electron-density map depends only on the fraction and is identical for
    every beam unit, while the segment/dose volumes additionally depend on the
    beam. This keeps only the physically distinct volumes in memory.
    """

    def __init__(self, enabled=True):
        self.enabled = enabled
        self._store = {}

    @staticmethod
    def key(modality, fraction, beam):
        if modality == "ED":
            return ("ED", fraction, None)
        return (modality, fraction, beam)

    def get(self, modality, fraction, beam, path):
        key = self.key(modality, fraction, beam)
        if key in self._store:
            return self._store[key]
        volume = read_mhd_as_array(path)
        if self.enabled:
            self._store[key] = volume
            return volume
        return volume

    def __len__(self):
        return len(self._store)


# ============================================================================
# NETWORK BUILDING BLOCKS
# ============================================================================

def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """In-place truncated-normal initializer (replacement for timm's helper)."""
    with torch.no_grad():
        nn.init.normal_(tensor, mean=mean, std=std)
        while True:
            mask = (tensor < a) | (tensor > b)
            if not mask.any():
                break
            tensor[mask] = torch.empty(
                mask.sum(), dtype=tensor.dtype, device=tensor.device
            ).normal_(mean=mean, std=std)
    return tensor


class DropPath(nn.Module):
    """Stochastic depth: drop whole residual paths during training."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * mask


class Mlp(nn.Module):
    """Two-layer feed-forward network with GELU activation."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DecomposedConv3D(nn.Module):
    """Large-kernel convolution split into two depthwise-separable layers.

    At encoder level i, a depthwise kernel of size 2i+1 (dilation 1) is followed
    by a 3x3x3 pointwise convolution with dilation i, giving an equivalent
    receptive field of 4i+1 at lower cost.
    """

    def __init__(self, in_channels, out_channels, level):
        super().__init__()
        kernel_size = 2 * level + 1
        self.conv1 = nn.Conv3d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=in_channels, bias=False
        )
        self.conv2 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3,
            padding=level, dilation=level, bias=False
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class SparseConv3D(nn.Module):
    """Segment-map convolution restricted to the active voxel cluster.

    The active region is the bounding box of non-zero voxels; convolution is run
    only inside that box and the result is placed back into a zero tensor. When
    the active mask covers essentially the whole input (the common case for an
    in-body patch), a direct dense convolution is used to avoid per-sample
    looping.
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(
            in_channels, out_channels, kernel_size=kernel_size,
            padding=padding, bias=False
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.GELU()

    def forward(self, x, mask=None):
        if mask is None:
            mask = (x != 0).any(dim=1, keepdim=True)
        # Dense fast path: the active mask fills the whole volume.
        if bool(mask.all()):
            return self.act(self.bn(self.conv(x)))

        b = x.shape[0]
        outputs = []
        for k in range(b):
            coords = torch.nonzero(mask[k, 0], as_tuple=False)
            if coords.numel() == 0:
                # No active voxels: return a zero tensor with the output channels.
                outputs.append(torch.zeros(
                    1, self.conv.out_channels,
                    x.shape[2], x.shape[3], x.shape[4],
                    dtype=x.dtype, device=x.device))
                continue
            d_min, h_min, w_min = coords.min(dim=0).values.tolist()
            d_max, h_max, w_max = coords.max(dim=0).values.tolist()
            d_min = max(0, d_min - 1)
            h_min = max(0, h_min - 1)
            w_min = max(0, w_min - 1)
            d_max = min(x.shape[2], d_max + 2)
            h_max = min(x.shape[3], h_max + 2)
            w_max = min(x.shape[4], w_max + 2)
            crop = x[k:k + 1, :, d_min:d_max, h_min:h_max, w_min:w_max]
            crop = self.act(self.bn(self.conv(crop)))
            out = torch.zeros(
                1, self.conv.out_channels, x.shape[2], x.shape[3], x.shape[4],
                dtype=x.dtype, device=x.device
            )
            out[:, :, d_min:d_max, h_min:h_max, w_min:w_max] = crop
            outputs.append(out)
        return torch.cat(outputs, dim=0)


class Patchify3D(nn.Module):
    """Partition a 3D feature map into non-overlapping projected patches."""

    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            embed_dim, embed_dim, kernel_size=patch_size,
            stride=patch_size, bias=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        b, c, d, h, w = x.shape
        p = self.patch_size
        pad_d = (p - d % p) % p
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))
            d, h, w = d + pad_d, h + pad_h, w + pad_w
        x = self.proj(x)
        grid = (d // p, h // p, w // p)
        tokens = x.flatten(2).transpose(1, 2)
        return self.norm(tokens), grid

    def unpatchify(self, tokens, grid):
        b, n, c = tokens.shape
        dg, hg, wg = grid
        p = self.patch_size
        x = tokens.transpose(1, 2).reshape(b, c, dg, hg, wg)
        x = x.repeat_interleave(p, dim=2)
        x = x.repeat_interleave(p, dim=3)
        x = x.repeat_interleave(p, dim=4)
        return x


class FourierPosition3D(nn.Module):
    """Fourier (sin/cos) positional encoding on the normalized token grid."""

    def __init__(self, hidden_dim, dim):
        super().__init__()
        self.proj_in = nn.Linear(6, hidden_dim)
        self.act = nn.GELU()
        self.proj_out = nn.Linear(hidden_dim, dim)

    def forward(self, grid):
        dg, hg, wg = grid
        device = self.proj_in.weight.device
        d = torch.linspace(-1.0, 1.0, dg, device=device)
        h = torch.linspace(-1.0, 1.0, hg, device=device)
        w = torch.linspace(-1.0, 1.0, wg, device=device)
        dd, hh, ww = torch.meshgrid(d, h, w, indexing="ij")
        coord = torch.stack([dd, hh, ww], dim=-1)
        fourier = torch.cat(
            [torch.sin(math.pi * coord), torch.cos(math.pi * coord)], dim=-1
        )
        fourier = fourier.reshape(-1, 6)
        x = self.proj_out(self.act(self.proj_in(fourier)))
        return x[None]

    def add(self, tokens, grid):
        pos = self.forward(grid).to(dtype=tokens.dtype, device=tokens.device)
        return tokens + pos


class EfficientCrossAttention(nn.Module):
    """Four-step efficient cross-attention between two modality-exclusive sets.

    Steps: (1) intra-modal compression of tokens into latents; (2) cross-modal
    interaction in the compact latent space; (3) attention modulation that
    broadcasts the fused latents back to tokens; (4) concatenation and MLP
    refinement. All expensive cross-modal work happens between L latents rather
    than N tokens.
    """

    def __init__(self, dim, num_latents, mlp_ratio=4.0,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.scale = dim ** -0.5
        self.num_latents = num_latents

        # Step 1: intra-modal reference/value projections.
        self.r_lat_ed_intra = nn.Linear(dim, dim, bias=False)
        self.r_lat_seg_intra = nn.Linear(dim, dim, bias=False)
        self.rv_tok_ed = nn.Linear(dim, dim * 2, bias=False)
        self.rv_tok_seg = nn.Linear(dim, dim * 2, bias=False)

        # Step 2: cross-modal latent reference/value projections.
        self.rv_lat_ed_cross = nn.Linear(dim, dim * 2, bias=False)
        self.rv_lat_seg_cross = nn.Linear(dim, dim * 2, bias=False)

        # Step 3: learnable modulation weights (omega in Eq. (6)).
        self.omega_ed = nn.Parameter(torch.ones(num_latents))
        self.omega_seg = nn.Parameter(torch.ones(num_latents))

        # Layer normalization at every residual boundary.
        self.ln_lat_ed_in = nn.LayerNorm(dim)
        self.ln_lat_seg_in = nn.LayerNorm(dim)
        self.ln_tok_ed_in = nn.LayerNorm(dim)
        self.ln_tok_seg_in = nn.LayerNorm(dim)
        self.ln_intra_lat_ed = nn.LayerNorm(dim)
        self.ln_intra_lat_seg = nn.LayerNorm(dim)
        self.ln_cross_lat_ed = nn.LayerNorm(dim)
        self.ln_cross_lat_seg = nn.LayerNorm(dim)
        self.ln_tok_ed_out = nn.LayerNorm(dim)
        self.ln_tok_seg_out = nn.LayerNorm(dim)

        # Step 4: fused refinement.
        self.ln_fusion_in = nn.LayerNorm(dim * 2)
        self.ln_fusion_out = nn.LayerNorm(dim)
        self.fusion_mlp = Mlp(dim * 2, int(dim * mlp_ratio), dim, proj_drop)
        self.fusion_res_proj = nn.Linear(dim * 2, dim, bias=False)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.proj_lat_ed = nn.Linear(dim, dim)
        self.proj_lat_seg = nn.Linear(dim, dim)

    def forward(self, lat_ed, lat_seg, tok_ed, tok_seg):
        b = tok_ed.shape[0]
        lat_ed_0 = lat_ed.expand(b, -1, -1)
        lat_seg_0 = lat_seg.expand(b, -1, -1)

        # Step 1: intra-modal compression.
        lat_ed_in = self.ln_lat_ed_in(lat_ed_0)
        lat_seg_in = self.ln_lat_seg_in(lat_seg_0)
        r_lat_ed = self.r_lat_ed_intra(lat_ed_in)
        r_lat_seg = self.r_lat_seg_intra(lat_seg_in)
        r_tok_ed, v_tok_ed = self.rv_tok_ed(
            self.ln_tok_ed_in(tok_ed)).chunk(2, dim=-1)
        r_tok_seg, v_tok_seg = self.rv_tok_seg(
            self.ln_tok_seg_in(tok_seg)).chunk(2, dim=-1)

        attn_intra_ed = self.attn_drop(
            (r_lat_ed @ r_tok_ed.transpose(-2, -1) * self.scale).softmax(-1))
        attn_intra_seg = self.attn_drop(
            (r_lat_seg @ r_tok_seg.transpose(-2, -1) * self.scale).softmax(-1))

        intra_lat_ed = self.ln_intra_lat_ed(
            lat_ed_0 + self.proj_lat_ed(attn_intra_ed @ v_tok_ed))
        intra_lat_seg = self.ln_intra_lat_seg(
            lat_seg_0 + self.proj_lat_seg(attn_intra_seg @ v_tok_seg))

        # Step 2: cross-modal latent interaction.
        r_ed, v_ed = self.rv_lat_ed_cross(intra_lat_ed).chunk(2, dim=-1)
        r_seg, v_seg = self.rv_lat_seg_cross(intra_lat_seg).chunk(2, dim=-1)
        attn_cross = self.attn_drop(
            (r_ed @ r_seg.transpose(-2, -1) * self.scale).softmax(-1))
        attn_cross_t = attn_cross.transpose(-2, -1)

        cross_lat_ed = self.ln_cross_lat_ed(
            intra_lat_ed + self.proj_lat_ed(attn_cross @ v_seg))
        cross_lat_seg = self.ln_cross_lat_seg(
            intra_lat_seg + self.proj_lat_seg(attn_cross_t @ v_ed))

        # Step 3: modulation and broadcasting back to tokens.
        mod_ed = (attn_cross @ self.omega_seg.unsqueeze(-1)).squeeze(-1)
        mod_seg = (attn_cross_t @ self.omega_ed.unsqueeze(-1)).squeeze(-1)
        modulated_ed = attn_intra_ed * mod_ed.unsqueeze(-1)
        modulated_seg = attn_intra_seg * mod_seg.unsqueeze(-1)

        _, v_ed_f = self.rv_lat_ed_cross(cross_lat_ed).chunk(2, dim=-1)
        _, v_seg_f = self.rv_lat_seg_cross(cross_lat_seg).chunk(2, dim=-1)

        updated_ed = self.ln_tok_ed_out(
            tok_ed + (modulated_ed.transpose(-2, -1) @ v_ed_f))
        updated_seg = self.ln_tok_seg_out(
            tok_seg + (modulated_seg.transpose(-2, -1) @ v_seg_f))

        # Step 4: fused refinement.
        concat = torch.cat([updated_ed, updated_seg], dim=-1)
        fused = self.ln_fusion_out(
            self.fusion_res_proj(concat) + self.fusion_mlp(
                self.ln_fusion_in(concat)))
        return fused


class EfficientCrossAttentionBlock(nn.Module):
    """Patchify, add positional encoding, run E-CA and unpatchify."""

    def __init__(self, dim, num_latents, token_patch, drop_path=0.0):
        super().__init__()
        self.patchify_ed = Patchify3D(token_patch, dim)
        self.patchify_seg = Patchify3D(token_patch, dim)
        self.pos_ed = FourierPosition3D(32, dim)
        self.pos_seg = FourierPosition3D(32, dim)
        self.attn = EfficientCrossAttention(dim, num_latents)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, lat_ed, lat_seg, ed_diff, seg_diff):
        tok_ed, grid_ed = self.patchify_ed(ed_diff)
        tok_seg, grid_seg = self.patchify_seg(seg_diff)
        tok_ed = self.pos_ed.add(tok_ed, grid_ed)
        tok_seg = self.pos_seg.add(tok_seg, grid_seg)
        fused = self.attn(lat_ed, lat_seg, tok_ed, tok_seg)
        fused = self.drop_path(fused)
        return self.patchify_ed.unpatchify(fused, grid_ed)


class EncoderLevel(nn.Module):
    """One encoder level: optional stride-2 pooling followed by modality convs."""

    def __init__(self, in_dim, out_dim, level, use_pool):
        super().__init__()
        self.ed_conv = DecomposedConv3D(in_dim, out_dim, level)
        self.seg_conv = SparseConv3D(in_dim, out_dim, 2 * level + 1)
        self.pool = nn.MaxPool3d(2, stride=2) if use_pool else nn.Identity()

    def forward(self, ed, seg):
        ed = self.pool(ed)
        seg = self.pool(seg)
        return self.ed_conv(ed), self.seg_conv(seg)


class DecoderLevel(nn.Module):
    """One decoder level: optional up-sampling, skip concatenation, conv block."""

    def __init__(self, in_dim, skip_dim, out_dim, use_upsample, decomposed):
        super().__init__()
        self.use_upsample = use_upsample
        self.up = nn.ConvTranspose3d(in_dim, in_dim, kernel_size=2, stride=2)
        if decomposed:
            self.conv = DecomposedConv3D(in_dim + skip_dim, out_dim, level=1)
        else:
            self.conv = nn.Sequential(
                nn.Conv3d(in_dim + skip_dim, out_dim, kernel_size=3, padding=1),
                nn.BatchNorm3d(out_dim),
                nn.GELU(),
            )

    def forward(self, x, skip):
        if self.use_upsample:
            x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CoCaDose(nn.Module):
    """Contrastive cross-attention dose-correction network.

    The reference volume can be encoded once and shared across both inputs of a
    triplet via encode() + decode_correction(); forward() provides the simple
    single-input path. The output is the raw correction matrix; ReLU and the
    multiplication by the reference dose are applied by the caller.
    """

    def __init__(self, dims, num_latents, token_patch, drop_path_rate):
        super().__init__()
        self.dims = dims
        self.encoders = nn.ModuleList([
            EncoderLevel(1 if i == 0 else dims[i - 1], dims[i],
                         level=i + 1, use_pool=i >= 1)
            for i in range(4)
        ])

        self.ed_latents = nn.ParameterList()
        self.seg_latents = nn.ParameterList()
        for dim in dims:
            ed_lat = nn.Parameter(torch.empty(1, num_latents, dim))
            seg_lat = nn.Parameter(torch.empty(1, num_latents, dim))
            trunc_normal_(ed_lat, std=0.02)
            trunc_normal_(seg_lat, std=0.02)
            self.ed_latents.append(ed_lat)
            self.seg_latents.append(seg_lat)

        dpr = torch.linspace(0.0, drop_path_rate, len(dims)).tolist()
        self.fusions = nn.ModuleList([
            EfficientCrossAttentionBlock(
                dims[i], num_latents, token_patch, drop_path=dpr[i])
            for i in range(4)
        ])

        self.decoders = nn.ModuleList([
            DecoderLevel(256, 0, 128, use_upsample=False, decomposed=True),
            DecoderLevel(128, 128, 64, use_upsample=True, decomposed=True),
            DecoderLevel(64, 64, 32, use_upsample=True, decomposed=False),
            DecoderLevel(32, 32, 32, use_upsample=True, decomposed=False),
        ])
        self.out_head = nn.Conv3d(32, 1, kernel_size=1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv3d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm3d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode(self, ed, seg):
        """Run the four encoder levels and return multi-scale modality features."""
        ed_feats, seg_feats = [], []
        cur_ed, cur_seg = ed, seg
        for encoder in self.encoders:
            cur_ed, cur_seg = encoder(cur_ed, cur_seg)
            ed_feats.append(cur_ed)
            seg_feats.append(cur_seg)
        return ed_feats, seg_feats

    def decode_correction(self, in_ed_feats, in_seg_feats,
                          ref_ed_feats, ref_seg_feats):
        """Fuse input-reference differential features and decode the correction."""
        skips = []
        for i in range(4):
            ed_diff = in_ed_feats[i] - ref_ed_feats[i]
            seg_diff = in_seg_feats[i] - ref_seg_feats[i]
            fused = self.fusions[i](
                self.ed_latents[i], self.seg_latents[i], ed_diff, seg_diff)
            if i < 3:
                skips.append(fused)
            else:
                bottleneck = fused

        feat = self.decoders[0](bottleneck, None)
        feat = self.decoders[1](feat, skips[2])
        feat = self.decoders[2](feat, skips[1])
        feat = self.decoders[3](feat, skips[0])
        return self.out_head(feat)

    def forward(self, ed_in, ed_ref, seg_in, seg_ref):
        """Single-input forward returning the raw correction and encoded features."""
        in_ed, in_seg = self.encode(ed_in, seg_in)
        ref_ed, ref_seg = self.encode(ed_ref, seg_ref)
        correction = self.decode_correction(in_ed, in_seg, ref_ed, ref_seg)
        return correction, in_ed, ref_ed, in_seg, ref_seg


def apply_correction(correction, ref_dose):
    """Non-negative voxel-wise correction applied to the reference dose."""
    return F.relu(correction) * ref_dose


# ============================================================================
# LOSSES
# ============================================================================

def l1_dose_loss(pred_dose, gt_dose):
    """Mean absolute error between predicted and ground-truth dose (Eq. (13))."""
    return torch.mean(torch.abs(pred_dose - gt_dose))


def _cosine_volume(a, b):
    """Cosine similarity between two single-group feature volumes.

    eps is passed explicitly to guard against division by zero when a
    flattened volume has zero norm.
    """
    return F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1, eps=1e-8)


def _ordering_term(delta_input, delta_feature, margin):
    """SCOREQ-style ordinal hinge for one modality/level.

    The term is zero when the feature-side ordering has the same sign as the
    input-side ordering and exceeds the margin; it is undefined (zero) when the
    input-side ordering vanishes, since no ordering can then be enforced.
    """
    if float(torch.abs(delta_input)) < 1e-6:
        return torch.zeros_like(delta_feature)
    return F.relu(margin - torch.sign(delta_input) * delta_feature)


def racot_loss(in1_ed_feats, in2_ed_feats, ref_ed_feats,
               in1_seg_feats, in2_seg_feats, ref_seg_feats,
               ed_in1, ed_in2, ed_ref,
               seg_in1, seg_in2, seg_ref,
               margin=RACOT_MARGIN):
    """Reference-anchored continuous ordinal triplet regularizer (Eq. (14)).

    The input-side ordering is the difference in cosine similarity to the
    reference between the two inputs on the raw ED/Seg patches; the
    feature-side ordering is the analogous difference at every encoder level.
    Disagreement (or weak agreement) between the two orderings is penalized.
    """
    delta_in_ed = _cosine_volume(ed_in1, ed_ref) - _cosine_volume(ed_in2, ed_ref)
    delta_in_seg = (_cosine_volume(seg_in1, seg_ref)
                    - _cosine_volume(seg_in2, seg_ref))

    terms = []
    for level in range(4):
        delta_ed = (_cosine_volume(in1_ed_feats[level], ref_ed_feats[level])
                    - _cosine_volume(in2_ed_feats[level], ref_ed_feats[level]))
        delta_seg = (_cosine_volume(in1_seg_feats[level], ref_seg_feats[level])
                     - _cosine_volume(in2_seg_feats[level], ref_seg_feats[level]))
        terms.append(_ordering_term(delta_in_ed, delta_ed, margin))
        terms.append(_ordering_term(delta_in_seg, delta_seg, margin))
    return torch.stack(terms).mean()


# ============================================================================
# VOLUME ACCESS AND PATCH SAMPLING
# ============================================================================

_MODALITY_FILES = {"ED": ED_FILE, "Seg": SEG_FILE, "dose": DOSE_FILE}


def load_sample_volume(cache, unit, role, modality):
    """Fetch one full modality volume for a sample role through the cache."""
    sample = unit[role]
    path = sample_path(unit["unit_dir"], sample["folder"],
                       _MODALITY_FILES[modality])
    return cache.get(modality, sample["fraction"], unit["beam"], path)


def crop_patch(volume, origin, patch=PATCH_SIZE):
    """Extract a cubic patch from a volume at the given (d,h,w) origin."""
    d, h, w = origin
    return volume[d:d + patch, h:h + patch, w:w + patch]


def random_patch_origins(shape, focus, patch, count, rng):
    """Sample random origins biased toward the active (non-zero) focus region."""
    # Support both np.random.Generator (integers) and RandomState (randint).
    draw_int = getattr(rng, "integers", None)
    if draw_int is None:
        draw_int = rng.randint
    coords = np.nonzero(focus)
    mins = [int(c.min()) for c in coords]
    maxs = [int(c.max()) for c in coords]
    origins = []
    for _ in range(count):
        origin = []
        for axis in range(3):
            low = max(0, mins[axis] - patch // 2)
            high = min(shape[axis] - patch, maxs[axis] - patch // 2)
            if high < low:
                high = low
            origin.append(int(draw_int(low, high + 1)))
        origins.append(tuple(origin))
    return origins


def _axis_origins(n, patch, stride):
    if n <= patch:
        return [0]
    out = list(range(0, n - patch + 1, stride))
    if out[-1] != n - patch:
        out.append(n - patch)
    return sorted(set(out))


def sliding_origins(shape, patch, stride):
    """All patch origins covering a volume, with the final window edge-aligned."""
    per_axis = [_axis_origins(n, patch, stride) for n in shape]
    return [
        (d, h, w)
        for d in per_axis[0]
        for h in per_axis[1]
        for w in per_axis[2]
    ]


def blend_window(patch):
    """3D smooth blending window (outer product of raised Hann windows)."""
    w1 = np.hanning(patch) + 1e-3
    w1 = w1 / w1.max()
    w3 = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :])
    return w3.astype(np.float32)


def to_torch_tensor(patch, device):
    """Wrap a numpy patch as a [1,1,D,H,W] tensor on the target device."""
    return torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0).unsqueeze(0).to(device)


# ============================================================================
# TRAINING
# ============================================================================

def run_training_group(model, unit, origin, cache, device):
    """Forward one triplet at one patch location; the reference is encoded once.

    Returns the combined loss together with its L1 and RACOT components.
    """
    # Reference patches (shared by both inputs).
    ed_ref = to_torch_tensor(
        crop_patch(load_sample_volume(cache, unit, "reference", "ED"), origin),
        device)
    seg_ref = to_torch_tensor(
        crop_patch(load_sample_volume(cache, unit, "reference", "Seg"), origin),
        device)
    dose_ref = to_torch_tensor(
        crop_patch(load_sample_volume(cache, unit, "reference", "dose"), origin),
        device)
    ref_ed_feats, ref_seg_feats = model.encode(ed_ref, seg_ref)

    per_input = {}
    l1_total = 0.0
    for role in ("input1", "input2"):
        ed_x = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, role, "ED"), origin),
            device)
        seg_x = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, role, "Seg"), origin),
            device)
        gt_dose = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, role, "dose"), origin),
            device)
        in_ed_feats, in_seg_feats = model.encode(ed_x, seg_x)
        correction = model.decode_correction(
            in_ed_feats, in_seg_feats, ref_ed_feats, ref_seg_feats)
        pred_dose = apply_correction(correction, dose_ref)
        l1_total = l1_total + l1_dose_loss(pred_dose, gt_dose)
        per_input[role] = (ed_x, seg_x, in_ed_feats, in_seg_feats)

    l1 = l1_total / 2.0
    i1 = per_input["input1"]
    i2 = per_input["input2"]
    rl = racot_loss(
        i1[2], i2[2], ref_ed_feats,
        i1[3], i2[3], ref_seg_feats,
        i1[0], i2[0], ed_ref,
        i1[1], i2[1], seg_ref)
    loss = l1 + LAMBDA_RACOT * rl
    return loss, l1, rl


def train_epoch(model, units, cache, optimizer, device, rng):
    """Train one epoch over all triplets using gradient accumulation."""
    model.train()
    # One group contributes two input samples, so accumulate BATCH_SIZE/2 groups.
    accum_groups = max(1, BATCH_SIZE // 2)
    optimizer.zero_grad()
    pending = 0
    l1_values, racot_values = [], []

    for unit in units:
        focus = load_sample_volume(cache, unit, "reference", "dose")
        origins = random_patch_origins(
            focus.shape, focus, PATCH_SIZE, PATCHES_PER_TRIPLET, rng)
        for origin in origins:
            loss, l1, rl = run_training_group(model, unit, origin, cache, device)
            (loss / accum_groups).backward()
            pending += 1
            l1_values.append(float(l1))
            racot_values.append(float(rl))
            if pending >= accum_groups:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
                optimizer.zero_grad()
                pending = 0

    if pending > 0:
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        optimizer.zero_grad()

    return {
        "train_l1": float(np.mean(l1_values)),
        "train_racot": float(np.mean(racot_values)),
    }


@torch.no_grad()
def validate(model, units, cache, device):
    """Mean validation L1 loss on deterministic patches of the pair units."""
    model.eval()
    rng = np.random.RandomState(1234)  # fixed seed => comparable across epochs
    errors = []
    for unit in units:
        focus = load_sample_volume(cache, unit, "reference", "dose")
        origins = random_patch_origins(
            focus.shape, focus, PATCH_SIZE, VAL_PATCHES_PER_UNIT, rng)
        for origin in origins:
            ed_ref = to_torch_tensor(
                crop_patch(load_sample_volume(cache, unit, "reference", "ED"),
                           origin), device)
            seg_ref = to_torch_tensor(
                crop_patch(load_sample_volume(cache, unit, "reference", "Seg"),
                           origin), device)
            dose_ref = to_torch_tensor(
                crop_patch(load_sample_volume(cache, unit, "reference", "dose"),
                           origin), device)
            ed_cur = to_torch_tensor(
                crop_patch(load_sample_volume(cache, unit, "current", "ED"),
                           origin), device)
            seg_cur = to_torch_tensor(
                crop_patch(load_sample_volume(cache, unit, "current", "Seg"),
                           origin), device)
            gt_dose = to_torch_tensor(
                crop_patch(load_sample_volume(cache, unit, "current", "dose"),
                           origin), device)

            correction, _, _, _, _ = model(
                ed_cur, ed_ref, seg_cur, seg_ref)
            pred_dose = apply_correction(correction, dose_ref)
            errors.append(float(l1_dose_loss(pred_dose, gt_dose)))
    return float(np.mean(errors))


# ============================================================================
# APPLICATION (FULL-VOLUME INFERENCE)
# ============================================================================

@torch.no_grad()
def predict_full_volume(model, unit, cache, device):
    """Run weighted sliding-window inference and return the full predicted dose."""
    model.eval()
    window = blend_window(PATCH_SIZE)
    ref_dose_volume = load_sample_volume(cache, unit, "reference", "dose")
    shape = ref_dose_volume.shape

    pred_acc = np.zeros(shape, dtype=np.float64)
    weight_acc = np.zeros(shape, dtype=np.float64)

    for origin in sliding_origins(shape, PATCH_SIZE, SLIDING_STRIDE):
        ed_ref = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, "reference", "ED"),
                       origin), device)
        seg_ref = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, "reference", "Seg"),
                       origin), device)
        dose_ref = to_torch_tensor(
            crop_patch(ref_dose_volume, origin), device)
        ed_cur = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, "current", "ED"),
                       origin), device)
        seg_cur = to_torch_tensor(
            crop_patch(load_sample_volume(cache, unit, "current", "Seg"),
                       origin), device)

        correction, _, _, _, _ = model(ed_cur, ed_ref, seg_cur, seg_ref)
        pred = apply_correction(correction, dose_ref)
        patch = pred.squeeze(0).squeeze(0).cpu().numpy()

        d, h, w = origin
        pred_acc[d:d + PATCH_SIZE, h:h + PATCH_SIZE, w:w + PATCH_SIZE] += (
            patch * window)
        weight_acc[d:d + PATCH_SIZE, h:h + PATCH_SIZE, w:w + PATCH_SIZE] += (
            window)

    return (pred_acc / np.maximum(weight_acc, 1e-8)).astype(np.float32)


def run_apply(model, cache, device):
    """Apply the model to every pair unit and store predicted doses locally."""
    split_dir = os.path.join(DATA_ROOT, APPLY_SPLIT)
    units = index_pair_units(split_dir)
    ensure_dir(APPLY_PREDICTION_ROOT)
    summary = []

    for unit in units:
        print("applying %s ..." % unit["unit"])
        predicted = predict_full_volume(model, unit, cache, device)
        current_dose_path = sample_path(
            unit["unit_dir"], unit["current"]["folder"], DOSE_FILE)
        reference_image = read_mhd_image(current_dose_path)

        out_dir = os.path.join(
            APPLY_PREDICTION_ROOT, unit["patient"], unit["unit"])
        out_path = os.path.join(out_dir, "pred_dose.mhd")
        write_mhd_array(out_path, predicted, reference_image)

        summary.append({
            "unit": unit["unit"],
            "patient": unit["patient"],
            "pred_dose": out_path,
            "min": float(predicted.min()),
            "max": float(predicted.max()),
            "mean": float(predicted.mean()),
        })
        print("saved %s  range [%.4f, %.4f]"
              % (out_path, predicted.min(), predicted.max()))

    manifest_path = os.path.join(APPLY_PREDICTION_ROOT, "prediction_manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["unit", "patient", "pred_dose", "min", "max", "mean"])
        writer.writeheader()
        writer.writerows(summary)
    print("%d predicted dose unit(s) under %s"
          % (len(summary), APPLY_PREDICTION_ROOT))


# ============================================================================
# TOP-LEVEL TRAINING DRIVER
# ============================================================================

def run_train(device):
    """Build the data/model, train with early stopping and save checkpoints."""
    ensure_dir(CHECKPOINT_DIR)
    train_units = index_triplet_units(os.path.join(DATA_ROOT, TRAIN_SPLIT))
    val_units = index_pair_units(os.path.join(DATA_ROOT, VALIDATION_SPLIT))
    if not train_units:
        raise RuntimeError("no triplet training units found under %s" % DATA_ROOT)
    print("indexed %d triplet unit(s), %d validation pair unit(s)"
          % (len(train_units), len(val_units)))

    cache = VolumeCache(CACHE_VOLUMES)
    model = CoCaDose(
        DIMS, NUM_LATENTS, ECA_PATCH, DROP_PATH_RATE).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    log_rows = []
    best_val_l1 = float("inf")
    patience_left = EARLY_STOP_PATIENCE
    start_time = time.time()
    epoch = 0

    while epoch < MAX_EPOCHS:
        rng = np.random.default_rng(1000 + epoch)
        train_metrics = train_epoch(
            model, train_units, cache, optimizer, device, rng)
        val_l1 = validate(model, val_units, cache, device)
        epoch += 1

        improved = val_l1 < best_val_l1
        if improved:
            best_val_l1 = val_l1
            patience_left = EARLY_STOP_PATIENCE
            torch.save(model.state_dict(), BEST_CHECKPOINT)
        else:
            patience_left -= 1

        elapsed = time.time() - start_time
        log_rows.append({
            "epoch": epoch,
            "train_l1": round(train_metrics["train_l1"], 6),
            "train_racot": round(train_metrics["train_racot"], 6),
            "val_l1": round(val_l1, 6),
            "best_val_l1": round(best_val_l1, 6),
            "patience_left": patience_left,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_sec": round(elapsed, 1),
        })
        print(
            "Epoch %03d/%d | train L1 %.5f | RACOT %.5f | val L1 %.5f "
            "| best %.5f | patience %d"
            % (epoch, MAX_EPOCHS, train_metrics["train_l1"],
               train_metrics["train_racot"], val_l1, best_val_l1,
               patience_left))

        if patience_left <= 0:
            print("Early stopping: validation L1 did not improve for %d "
                  "consecutive epochs." % EARLY_STOP_PATIENCE)
            break

    torch.save(model.state_dict(), FINAL_CHECKPOINT)
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    print("Training finished after %d epoch(s) in %.1f s."
          % (epoch, time.time() - start_time))
    print("Best validation L1: %.6f" % best_val_l1)
    print("Best checkpoint: %s" % BEST_CHECKPOINT)
    print("Final checkpoint: %s" % FINAL_CHECKPOINT)


def build_model(device):
    """Instantiate a fresh CoCaDose model on the target device."""
    return CoCaDose(
        DIMS, NUM_LATENTS, ECA_PATCH, DROP_PATH_RATE).to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: %s" % device)

    if RUN_MODE == "train":
        run_train(device)
    elif RUN_MODE == "apply":
        if not os.path.isfile(APPLY_CHECKPOINT):
            raise FileNotFoundError(
                "checkpoint not found: %s" % APPLY_CHECKPOINT)
        model = build_model(device)
        state = torch.load(APPLY_CHECKPOINT, map_location=device,
                           weights_only=True)
        model.load_state_dict(state)
        cache = VolumeCache(CACHE_VOLUMES)
        run_apply(model, cache, device)
    else:
        raise ValueError("RUN_MODE must be 'train' or 'apply', got %r" % RUN_MODE)


if __name__ == "__main__":
    main()









