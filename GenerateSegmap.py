from __future__ import print_function

import csv
import os
import re
import sys
import time

import numpy as np
import pydicom
import SimpleITK as sitk

from DataAugmentation import rasterize_roi, normalize_roi_name

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# ============================================================================
# CONFIGURATION  --  edit here, no command line arguments
# ============================================================================
DATA_ROOT = r"D:\Dose\Data"
# D: volume is full; compressed output is staged on C: until the stale
# uncompressed files on D: are cleared, then it can be moved back to
# r"D:\Dose\SegOutput".
OUTPUT_ROOT = r"D:\Dose\SegOutput_compressed"
ED_ROOT = r"D:\Dose\EDOutput"
# Augmented anatomy root produced by DataAugmentation.py. Retained for
# reference only; all inputs (original and augmented) are read from DATA_ROOT,
# where augmented folders use the flat "{fraction}_augNN" naming convention.
AUG_ROOT = r"C:\Users\Administrator\source\repos\CECA\AugOutput2"

OFFLINE_DIR_NAME = "Offline"
RTPLAN_FILENAME = "plan.dcm"

# body contour detection (applied after auto-detecting HU vs rED input)
BODY_HU_THRESHOLD = -500.0       # fixed fallback threshold for Hounsfield units
BODY_ED_THRESHOLD = 0.01         # fixed fallback threshold for relative ED

# External body contour from the RTSTRUCT. This is intensity independent and is
# the reliable choice when the volume has no air (background stored as water),
# where every intensity threshold would either swallow the whole FOV or split
# the soft tissue. Names are matched after the same normalisation as the organs.
USE_EXTERNAL_CONTOUR = True
EXTERNAL_ROI_NAMES = ("patient", "body", "external", "external body",
                      "externalbody", "body contour", "skin", "body surface")
RTSTRUCT_FILENAME = "RTs.dcm"

# Adaptive intensity threshold, used only when no external contour is found.
# When genuine air is detected, Otsu's method picks the threshold automatically;
# otherwise the fixed threshold above is used as a safe fallback.
ADAPTIVE_THRESHOLD = True        # use Otsu when air is present
AIR_HU_MAX = -500.0              # HU below this counts as air
AIR_ED_MAX = 0.5                 # rED below this counts as air
AIR_MIN_FRACTION = 0.001         # >=0.1% low voxels required to confirm air

# 2D slice-wise body refinement. Each axial slice is processed independently,
# so a cavity that only leaks to the outside through neighbouring slices is
# still filled within the slice, and the couch cross-section is removed per slice.
BODY_SLICE_WISE = True           # master switch: use the slice-wise pipeline
BODY_MORPH_RADIUS_MM = 2.0       # opening/closing structuring element radius (physical)
BODY_SLICE_KEEP_LARGEST = True   # keep only the largest 2D component of every slice
BODY_SLICE_FILL_HOLES = True     # fill enclosed holes within every axial slice

# Legacy 3D refinement, used only when BODY_SLICE_WISE is False.
BODY_KEEP_LARGEST = True         # keep only the largest connected component (removes couch and noise)
BODY_FILL_HOLES = True           # fill internal cavities enclosed by the body contour
BODY_MIN_COMPONENT_MM3 = 500.0   # alternative small-component filter size, used when keeping all components

# graded segment map intensity values
SEG_VAL_OUTSIDE_BODY = 0
SEG_VAL_JAW_SHIELDED = 0.01
SEG_VAL_MLC_SHIELDED = 0.1
SEG_VAL_OPEN_FIELD = 1.0

# reference segment matching
GANTRY_ANGLE_TOL = 2.0           # degrees; preferred gantry window for matching

# output control
SKIP_EXISTING = True
USE_COMPRESSION = False          # write uncompressed MetaImage pixel data (.raw)
MAX_PATIENTS = 0
SCAN_ONLY = False

# Render the offline fraction's own segment maps. The offline fraction is the
# reference anchor and still needs its own seg maps when training pairs are built.
RENDER_OFFLINE = True
# Per-beam control-point cap for quick code checks. Only the first LIMIT_CP
# control points of every beam are rendered when > 0; 0 renders the full beam.
# The same cap is applied to every fraction and every plan.
LIMIT_CP = 1
# ============================================================================


class Config(object):
    """Plain container for the CONFIGURATION block."""

    def __init__(self):
        self.root = DATA_ROOT
        self.out = OUTPUT_ROOT
        self.ed_root = ED_ROOT
        self.aug_root = AUG_ROOT
        self.offline_dir_name = OFFLINE_DIR_NAME
        self.rtplan_filename = RTPLAN_FILENAME
        self.body_hu_threshold = BODY_HU_THRESHOLD
        self.body_ed_threshold = BODY_ED_THRESHOLD
        self.use_external_contour = USE_EXTERNAL_CONTOUR
        self.external_roi_names = EXTERNAL_ROI_NAMES
        self.rtstruct_filename = RTSTRUCT_FILENAME
        self.adaptive_threshold = ADAPTIVE_THRESHOLD
        self.air_hu_max = AIR_HU_MAX
        self.air_ed_max = AIR_ED_MAX
        self.air_min_fraction = AIR_MIN_FRACTION
        self.body_slice_wise = BODY_SLICE_WISE
        self.body_morph_radius_mm = BODY_MORPH_RADIUS_MM
        self.body_slice_keep_largest = BODY_SLICE_KEEP_LARGEST
        self.body_slice_fill_holes = BODY_SLICE_FILL_HOLES
        self.body_keep_largest = BODY_KEEP_LARGEST
        self.body_fill_holes = BODY_FILL_HOLES
        self.body_min_component_mm3 = BODY_MIN_COMPONENT_MM3
        self.gantry_tol = GANTRY_ANGLE_TOL
        self.skip_existing = SKIP_EXISTING
        self.use_compression = USE_COMPRESSION
        self.max_patients = MAX_PATIENTS
        self.scan_only = SCAN_ONLY
        self.render_offline = RENDER_OFFLINE
        self.limit_cp = LIMIT_CP

    def describe(self):
        print("=" * 78)
        print("Segment Map Generation Configuration")
        print("  patient data root       : %s" % self.root)
        print("  ED grid root           : %s" % self.ed_root)
        print("  output root            : %s" % self.out)
        print("  offline folder name    : %s" % self.offline_dir_name)
        print("  RT plan filename       : %s" % self.rtplan_filename)
        print("  body thresholds        : HU %.1f / ED %.3f"
              % (self.body_hu_threshold, self.body_ed_threshold))
        print("  external contour       : %s, adaptive Otsu %s"
              % (self.use_external_contour, self.adaptive_threshold))
        if self.body_slice_wise:
            print("  body refinement        : 2D slice-wise, morph radius %.1f mm, "
                  "keep-largest %s, fill-holes %s"
                  % (self.body_morph_radius_mm, self.body_slice_keep_largest,
                     self.body_slice_fill_holes))
        else:
            print("  body refinement        : 3D, keep-largest %s, fill-holes %s"
                  % (self.body_keep_largest, self.body_fill_holes))
        print("  gantry match tolerance : %.1f deg" % self.gantry_tol)
        print("  skip existing          : %s" % self.skip_existing)
        print("  zlib compression       : %s" % self.use_compression)
        print("  max patients           : %s" % (self.max_patients or "all"))
        print("  scan only              : %s" % self.scan_only)
        print("  render offline seg     : %s" % self.render_offline)
        print("  control-point cap      : %s" % (self.limit_cp or "all"))
        print("=" * 78)


# ----------------------------------------------------------------------------
# generic helper functions
# ----------------------------------------------------------------------------
def ensure_dir(path):
    if path and not os.path.isdir(path):
        os.makedirs(path)


def list_subdirs(folder, skip_names=()):
    if not os.path.isdir(folder):
        return []
    skip = [s.lower() for s in skip_names]
    result = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isdir(path):
            continue
        if name.startswith(".") or name.startswith("__"):
            continue
        if name.lower() in skip:
            continue
        result.append(path)
    return result


def find_child_folder(parent, wanted_name):
    if not os.path.isdir(parent):
        return None
    target = wanted_name.lower()
    for name in os.listdir(parent):
        path = os.path.join(parent, name)
        if os.path.isdir(path) and name.lower() == target:
            return path
    return None


def find_rtplan_file(folder):
    """Locate the RT Plan DICOM file (plan.dcm) inside the given folder."""
    if not os.path.isdir(folder):
        return None, "folder not found"

    plan_path = os.path.join(folder, RTPLAN_FILENAME)
    if os.path.isfile(plan_path):
        return plan_path, "exact plan.dcm file"

    for name in os.listdir(folder):
        if name.lower() == RTPLAN_FILENAME.lower():
            return os.path.join(folder, name), "case-insensitive plan.dcm match"

    return None, "plan.dcm not found in %s" % folder


_MET_ELEMENT_BYTES = {
    "MET_CHAR": 1, "MET_UCHAR": 1,
    "MET_SHORT": 2, "MET_USHORT": 2,
    "MET_INT": 4, "MET_UINT": 4, "MET_FLOAT": 4,
    "MET_LONG": 8, "MET_DOUBLE": 8,
}


def mhd_raw_is_complete(mhd_path):
    """Validate that the raw pixel file referenced by an mhd header is fully present."""
    if not os.path.isfile(mhd_path):
        return False
    dim_size = None
    element_type = None
    data_file = None
    with open(mhd_path, "r") as handle:
        for line in handle:
            if line.startswith("DimSize"):
                dim_size = [int(x) for x in line.split("=")[1].split()]
            elif line.startswith("ElementType"):
                element_type = line.split("=")[1].strip()
            elif line.startswith("ElementDataFile"):
                data_file = line.split("=")[1].strip()
    if not dim_size or element_type not in _MET_ELEMENT_BYTES:
        return False
    raw_path = os.path.join(os.path.dirname(mhd_path), data_file)
    if not os.path.isfile(raw_path):
        return False
    expected = int(np.prod(dim_size)) * _MET_ELEMENT_BYTES[element_type]
    return os.path.getsize(raw_path) >= expected


def find_reference_grid(patient_id, fraction_id, cfg):
    """Locate the spatial reference grid for a fraction.

    Prefer a complete ED-on-MR grid; fall back to the fraction MR image when
    the ED map is missing or truncated. Segment-map geometry only needs a valid
    image grid, so the MR image itself is a valid reference.
    """
    ed_path = os.path.join(cfg.ed_root, patient_id, "ED_on_MR",
                           "ED_%s_%s.mhd" % (patient_id, fraction_id))
    if mhd_raw_is_complete(ed_path):
        return ed_path, "ED on MR grid"

    mr_path = os.path.join(cfg.root, patient_id, fraction_id, "MR.mhd")
    if os.path.isfile(mr_path):
        return mr_path, "MR image (ED unavailable, using MR grid)"
    return None, "no usable reference grid (ED and MR both missing)"


# ----------------------------------------------------------------------------
# RT Plan parsing
# ----------------------------------------------------------------------------
def load_rt_plan(rtplan_path):
    """Parse a DICOM RT Plan into per-control-point geometric records.

    All leaf/jaw coordinates are DICOM values projected onto the isocenter plane.
    Each record stores the beam-level collimator metadata together with the
    control-point device positions.
    """
    ds = pydicom.dcmread(rtplan_path)
    beams = []

    for beam in ds.BeamSequence:
        # device metadata keyed by RT beam limiting device type
        devices = {}
        for bld in beam.BeamLimitingDeviceSequence:
            dev_type = bld.RTBeamLimitingDeviceType
            devices[dev_type] = {
                "scd": float(getattr(bld, "SourceToBeamLimitingDeviceDistance", 0.0)),
                "num_pairs": int(bld.NumberOfLeafJawPairs),
                "boundaries": np.array(
                    getattr(bld, "LeafPositionBoundaries", []), dtype=np.float32),
            }

        sad = float(getattr(beam, "SourceAxisDistance", 0.0))
        isocenter = np.array(
            beam.ControlPointSequence[0].IsocenterPosition, dtype=np.float32)

        control_points = []
        last_gantry = 0.0
        for cp in beam.ControlPointSequence:
            positions = {}
            for blp in cp.BeamLimitingDevicePositionSequence:
                positions[blp.RTBeamLimitingDeviceType] = np.array(
                    blp.LeafJawPositions, dtype=np.float32)

            # GantryAngle is only recorded on the first CP of a static beam;
            # subsequent control points inherit the preceding value.
            if "GantryAngle" in cp:
                last_gantry = float(cp.GantryAngle)

            control_points.append({
                "gantry": last_gantry,
                "meterset": float(getattr(cp, "CumulativeMetersetWeight", 0.0)),
                "positions": positions,
            })

        beams.append({
            "beam_number": int(beam.BeamNumber),
            "beam_name": str(getattr(beam, "BeamName", "")),
            "sad": sad,
            "isocenter": isocenter,
            "devices": devices,
            "control_points": control_points,
        })

    return beams


# ----------------------------------------------------------------------------
# reference segment selection
# ----------------------------------------------------------------------------
def _find_mlc_device(beam):
    for dev_type, dev in beam["devices"].items():
        if "MLC" in dev_type.upper():
            return dev
    raise ValueError("no MLC device found in beam %s" % beam["beam_name"])


def _find_mlc_type(beam):
    for dev_type in beam["devices"]:
        if "MLC" in dev_type.upper():
            return dev_type
    raise ValueError("no MLC type found in beam %s" % beam["beam_name"])


def _mlc_open_signature(cp, mlc_dev, mlc_type):
    """Return per-track bank positions of an MLC control point."""
    mlc = cp["positions"].get(mlc_type)
    if mlc is None:
        return None
    n = mlc_dev["num_pairs"]
    return mlc[:n].copy(), mlc[n:].copy()


def _jaw_bounds(cp):
    """Return jaw bounds [x_lo, x_hi, y_lo, y_hi]; entries are None if absent."""
    pos = cp["positions"]
    x = pos.get("ASYMX")
    y = pos.get("ASYMY")
    x_lo = float(x[0]) if x is not None else None
    x_hi = float(x[1]) if x is not None else None
    y_lo = float(y[0]) if y is not None else None
    y_hi = float(y[1]) if y is not None else None
    return [x_lo, x_hi, y_lo, y_hi]


def aperture_similarity(input_cp, ref_cp, input_beam, ref_beam):
    """Geometric overlap of MLC open intervals and jaw apertures."""
    in_mlc_type = _find_mlc_type(input_beam)
    ref_mlc_type = _find_mlc_type(ref_beam)
    in_mlc_dev = _find_mlc_device(input_beam)
    ref_mlc_dev = _find_mlc_device(ref_beam)

    in_sig = _mlc_open_signature(input_cp, in_mlc_dev, in_mlc_type)
    ref_sig = _mlc_open_signature(ref_cp, ref_mlc_dev, ref_mlc_type)
    if in_sig is None or ref_sig is None:
        return 0.0

    in_lo, in_hi = in_sig
    ref_lo, ref_hi = ref_sig
    overlap_lo = np.maximum(in_lo, ref_lo)
    overlap_hi = np.minimum(in_hi, ref_hi)
    overlap = np.clip(overlap_hi - overlap_lo, 0.0, None)
    mlc_score = float(overlap.sum()) / max(float((in_hi - in_lo).sum()), 1.0)

    # Compare each jaw axis independently; a missing axis is simply skipped.
    jaw_in = _jaw_bounds(input_cp)
    jaw_ref = _jaw_bounds(ref_cp)
    overlap_len = 0.0
    total_len = 0.0
    for ax in (0, 2):
        lo_in, hi_in = jaw_in[ax], jaw_in[ax + 1]
        lo_ref, hi_ref = jaw_ref[ax], jaw_ref[ax + 1]
        if lo_in is None or lo_ref is None:
            continue
        overlap_len += np.clip(min(hi_in, hi_ref) - max(lo_in, lo_ref), 0.0, None)
        total_len += max(hi_in - lo_in, 0.0)
    jaw_score = float(overlap_len) / max(total_len, 1.0)

    return 0.8 * mlc_score + 0.2 * jaw_score


def select_reference_cp(input_beam, input_cp, ref_beams):
    """Select the reference control point with the closest gantry angle and
    the highest geometric aperture similarity."""
    best = None
    best_key = None

    for ref_beam in ref_beams:
        for ref_cp in ref_beam["control_points"]:
            gantry_diff = abs(ref_cp["gantry"] - input_cp["gantry"])
            sim = aperture_similarity(input_cp, ref_cp, input_beam, ref_beam)
            # minimize gantry difference first, then maximize similarity
            key = (round(gantry_diff, 3), -sim)
            if best_key is None or key < best_key:
                best_key = key
                best = (ref_beam, ref_cp, sim, gantry_diff)

    return best


# ----------------------------------------------------------------------------
# BEV geometry
# ----------------------------------------------------------------------------
def bev_projection_matrices(gantry_deg, direction):
    """Build BEV basis vectors expressed in the patient world frame.

    The gantry rotates around the patient Z axis. The three beam limiting
    device (BLD) axes, at zero collimator angle, are
        bx : BLD X axis (transverse plane; patient X at gantry 0)
        by : BLD Y axis = patient Z (gantry rotation axis)
        bw : beam direction from the source toward the isocenter
    """
    t = np.deg2rad(gantry_deg)
    bx = np.array([np.cos(t), -np.sin(t), 0.0], dtype=np.float32)
    by = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    bw = np.array([np.sin(t), np.cos(t), 0.0], dtype=np.float32)

    dmat = np.array(direction, dtype=np.float32).reshape(3, 3)
    return bx, by, bw, dmat


def mlc_axis_assignment(mlc_type):
    """Map an MLC device type to its motion and arrangement BLD axes.

    DICOM defines MLCX leaf motion along BLD X and MLCY leaf motion along
    BLD Y. Leaf tracks are arranged on the orthogonal axis.
    Returns (motion_axis_name, arrangement_axis_name).
    """
    if mlc_type.upper() == "MLCX":
        return "bx", "by"
    if mlc_type.upper() == "MLCY":
        return "by", "bx"
    raise ValueError("unsupported MLC type: %s" % mlc_type)


def compute_bev_coords(reference_image, isocenter, gantry_deg):
    """Project every voxel of the reference grid onto the BLD axes.

    Returns a dict with bx, by, bw in SimpleITK (x, y, z) array ordering
    where bw is the coordinate along the beam direction, zero at isocenter.
    """
    size = reference_image.GetSize()
    spacing = np.array(reference_image.GetSpacing(), dtype=np.float32)
    origin = np.array(reference_image.GetOrigin(), dtype=np.float32)
    direction = reference_image.GetDirection()

    bx, by, bw, dmat = bev_projection_matrices(gantry_deg, direction)

    ix = np.arange(size[0], dtype=np.float32)
    iy = np.arange(size[1], dtype=np.float32)
    iz = np.arange(size[2], dtype=np.float32)
    gx = ix.reshape(-1, 1, 1)
    gy = iy.reshape(1, -1, 1)
    gz = iz.reshape(1, 1, -1)

    # world_k = origin_k + sum_j D[k,j] * index_j * spacing_j
    # q . (world - iso) is linear in the indices.
    axes = {"bx": bx, "by": by, "bw": bw}
    result = {}

    for name, q in axes.items():
        const = float(np.dot(q, origin - isocenter))
        coeff = np.empty(3, dtype=np.float32)
        for j in range(3):
            coeff[j] = float(np.dot(q, dmat[:, j])) * spacing[j]
        result[name] = const + coeff[0] * gx + coeff[1] * gy + coeff[2] * gz

    return result


# ----------------------------------------------------------------------------
# body mask
# ----------------------------------------------------------------------------
def _keep_largest_component_2d(slice_img):
    """Return a binary image holding only the largest 2D connected component."""
    cc = sitk.ConnectedComponent(slice_img)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    labels = list(stats.GetLabels())
    if not labels:
        return sitk.Cast(slice_img, sitk.sitkUInt8)
    largest = max(labels, key=lambda l: stats.GetNumberOfPixels(l))
    return sitk.Cast(sitk.Equal(cc, largest), sitk.sitkUInt8)


def _refine_body_mask_slice_wise(mask_img, cfg):
    """Refine the body mask independently on every axial (x-y) slice.

    Per-slice order:
      1. morphological opening removes small noise/spikes and couch stubs;
      2. the largest 2D component is kept, dropping the detached couch;
      3. morphological closing seals narrow gaps in the skin contour;
      4. hole filling makes the enclosed patient region solid.

    The structuring-element radius is converted from millimetres to pixels so
    the operation is independent of the in-plane resolution.
    """
    in_plane_spacing = float(mask_img.GetSpacing()[0])
    radius = max(int(round(cfg.body_morph_radius_mm / in_plane_spacing)), 0)
    kernel = [radius, radius]
    n_slices = mask_img.GetSize()[2]

    refined = sitk.Image(mask_img.GetSize(), sitk.sitkUInt8)
    refined.CopyInformation(mask_img)

    for k in range(n_slices):
        slc = mask_img[:, :, k]
        if radius > 0:
            slc = sitk.BinaryMorphologicalOpening(slc, kernel)
        if cfg.body_slice_keep_largest:
            slc = _keep_largest_component_2d(slc)
        if radius > 0:
            slc = sitk.BinaryMorphologicalClosing(slc, kernel)
        if cfg.body_slice_fill_holes:
            slc = sitk.BinaryFillhole(slc)
        refined[:, :, k] = slc
    return refined


def _refine_body_mask_3d(mask_img, cfg):
    """Legacy volumetric refinement: remove components and fill cavities in 3D."""
    if cfg.body_keep_largest:
        cc = sitk.ConnectedComponent(mask_img)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(cc)
        labels = list(stats.GetLabels())
        if labels:
            largest = max(labels, key=lambda l: stats.GetNumberOfPixels(l))
            mask_img = sitk.Equal(cc, largest)
    elif cfg.body_min_component_mm3 > 0.0:
        spacing = np.array(mask_img.GetSpacing(), dtype=np.float64)
        voxel_mm3 = float(np.prod(spacing))
        min_voxels = max(int(round(cfg.body_min_component_mm3 / voxel_mm3)), 1)
        mask_img = sitk.Opening(mask_img, [1, 1, 1])
        cc = sitk.ConnectedComponent(mask_img)
        mask_img = sitk.RelabelComponent(cc, minObjectSize=min_voxels) > 0

    if cfg.body_fill_holes:
        mask_img = sitk.BinaryFillhole(mask_img)
    return mask_img


def _refine_mask_image(mask_img, cfg):
    """Apply the configured slice-wise or 3D refinement to a binary image."""
    if cfg.body_slice_wise:
        return _refine_body_mask_slice_wise(mask_img, cfg)
    return _refine_body_mask_3d(mask_img, cfg)


def _find_external_body_image(rtstruct_path, reference_image, cfg):
    """Rasterize the external body contour from the RTSTRUCT, or return None."""
    if not cfg.use_external_contour or not rtstruct_path \
            or not os.path.isfile(rtstruct_path):
        return None
    ds = pydicom.dcmread(rtstruct_path)
    normalized = {normalize_roi_name(item.ROIName): item.ROIName
                  for item in ds.StructureSetROISequence}
    for wanted in cfg.external_roi_names:
        key = normalize_roi_name(wanted)
        if key not in normalized:
            continue
        label = rasterize_roi(ds, normalized[key], reference_image)
        if label is not None and label.sum() > 0:
            image = sitk.GetImageFromArray(label)
            image.CopyInformation(reference_image)
            return image
    return None


def _adaptive_intensity_image(reference_image, cfg):
    """Build a binary mask from intensities, auto-detecting air and Otsu."""
    arr = sitk.GetArrayFromImage(reference_image)
    is_integer = "int" in reference_image.GetPixelIDTypeAsString()
    has_air_hu = float(arr.min()) < cfg.air_hu_max
    if is_integer or has_air_hu:
        mode, air_cut, fixed = ("HU", cfg.air_hu_max, cfg.body_hu_threshold)
    else:
        mode, air_cut, fixed = ("rED", cfg.air_ed_max, cfg.body_ed_threshold)

    air_fraction = float((arr < air_cut).mean())
    if cfg.adaptive_threshold and air_fraction >= cfg.air_min_fraction:
        # Otsu separates the air and body peaks without a fixed threshold.
        image = sitk.OtsuThreshold(reference_image, 0, 1)
        mode += " Otsu"
    else:
        image = sitk.Greater(reference_image, fixed)
    return image, mode


def build_body_mask(reference_image, cfg, rtstruct_path=None):
    """Build the body mask, preferring the external contour over intensities.

    The external RTSTRUCT contour is intensity independent and is used first;
    otherwise an adaptive Otsu threshold is applied when air is present, with
    the fixed threshold as a fallback. The selected mask is then refined by the
    slice-wise or 3D pipeline. Returns a boolean mask in working (x,y,z) order.
    """
    external = _find_external_body_image(rtstruct_path, reference_image, cfg)
    if external is not None:
        mask_img, mode = external, "external contour"
    else:
        mask_img, mode = _adaptive_intensity_image(reference_image, cfg)

    mask_img.CopyInformation(reference_image)
    mask_img = _refine_mask_image(mask_img, cfg)

    body = np.transpose(
        sitk.GetArrayFromImage(mask_img).astype(bool), (2, 1, 0))
    return body, mode


# ----------------------------------------------------------------------------
# segment map generation
# ----------------------------------------------------------------------------
def prepare_beam_context(beam, reference_image, cfg, body_cache=None,
                         rtstruct_path=None):
    """Pre-compute every grid-level quantity shared by the control points.

    All control points of one beam share the gantry angle, so the BEV
    coordinates, divergence magnification, body mask and per-voxel leaf-track
    indices are computed exactly once and reused. Returns a context dict.

    ``body_cache`` is an optional dict keyed by the reference image id; beams
    sharing the same ED grid reuse one body mask instead of rebuilding it.
    ``rtstruct_path`` locates the external body contour used by build_body_mask.
    """
    mlc_type = _find_mlc_type(beam)
    mlc_dev = beam["devices"][mlc_type]
    sad = beam["sad"]
    isocenter = beam["isocenter"]

    # Use the gantry of the first control point; static beams keep it constant.
    gantry = beam["control_points"][0]["gantry"]
    bev = compute_bev_coords(reference_image, isocenter, gantry)

    # point-source divergence: project BLD coordinates back to isocenter plane
    mag = (sad + bev["bw"]) / sad
    bx_iso = bev["bx"] / mag
    by_iso = bev["by"] / mag
    del bev, mag

    motion_name, arrange_name = mlc_axis_assignment(mlc_type)
    iso_axes = {"bx": bx_iso, "by": by_iso}
    motion_iso = iso_axes[motion_name]
    arrange_iso = iso_axes[arrange_name]

    # Per-voxel track index along the arrangement axis (vectorized, no Python
    # loop over the 80 tracks). Out-of-range voxels get an invalid index.
    boundaries = mlc_dev["boundaries"]
    n_tracks = mlc_dev["num_pairs"]
    track_idx = np.digitize(arrange_iso, boundaries, right=False) - 1
    valid_track = (track_idx >= 0) & (track_idx < n_tracks)

    if body_cache is not None:
        cache_key = id(reference_image)
        if cache_key not in body_cache:
            body_cache[cache_key] = build_body_mask(
                reference_image, cfg, rtstruct_path=rtstruct_path)
        body, body_mode = body_cache[cache_key]
    else:
        body, body_mode = build_body_mask(
            reference_image, cfg, rtstruct_path=rtstruct_path)

    return {
        "mlc_type": mlc_type,
        "n_tracks": n_tracks,
        "bx_iso": bx_iso,
        "by_iso": by_iso,
        "motion_iso": motion_iso,
        "track_idx": track_idx,
        "valid_track": valid_track,
        "body": body,
        "body_mode": body_mode,
        "grid_shape": bx_iso.shape,
    }


def render_segment_map(beam, cp, ctx):
    """Render one control point from the pre-computed beam context.

    Only cheap vectorized table lookups and comparisons are performed per
    control point; the heavy grid quantities come from the shared context.
    """
    pos = cp["positions"]
    mlc_type = ctx["mlc_type"]
    n_tracks = ctx["n_tracks"]

    mlc = pos[mlc_type]
    bank_a = mlc[:n_tracks]
    bank_b = mlc[n_tracks:]

    # Jaw aperture on the isocenter plane. ASMX constrains BLD X and ASMY BLD Y.
    in_jaw = np.ones(ctx["grid_shape"], dtype=bool)
    jaw_x = pos.get("ASYMX")
    jaw_y = pos.get("ASYMY")
    if jaw_x is not None:
        in_jaw &= (ctx["bx_iso"] >= float(jaw_x[0])) & (ctx["bx_iso"] <= float(jaw_x[1]))
    if jaw_y is not None:
        in_jaw &= (ctx["by_iso"] >= float(jaw_y[0])) & (ctx["by_iso"] <= float(jaw_y[1]))

    # Vectorized MLC aperture: look up the leaf banks of each voxel's track and
    # test whether the voxel lies between them. Invalid tracks stay closed.
    leaf_a = bank_a[np.clip(ctx["track_idx"], 0, n_tracks - 1)]
    leaf_b = bank_b[np.clip(ctx["track_idx"], 0, n_tracks - 1)]
    in_mlc_open = ctx["valid_track"] & (
        ctx["motion_iso"] >= leaf_a) & (ctx["motion_iso"] <= leaf_b)

    seg = np.full(ctx["grid_shape"], SEG_VAL_JAW_SHIELDED, dtype=np.float32)
    seg[in_jaw] = SEG_VAL_MLC_SHIELDED
    seg[in_jaw & in_mlc_open] = SEG_VAL_OPEN_FIELD
    seg[~ctx["body"]] = SEG_VAL_OUTSIDE_BODY

    # convert working order (x,y,z) back to SimpleITK order (z,y,x)
    seg_sitk = np.transpose(seg, (2, 1, 0))
    return seg_sitk.astype(np.float32), ctx["body_mode"]


def generate_segment_map(beam, cp, reference_image, cfg):
    """Standalone single-point entry point (builds a one-off beam context)."""
    ctx = prepare_beam_context(beam, reference_image, cfg)
    return render_segment_map(beam, cp, ctx)


# ----------------------------------------------------------------------------
# per-patient processing
# ----------------------------------------------------------------------------
def split_folder_version(folder_name):
    """Split a flat folder name into (base fraction, aug tag).

    'Fx1' -> ('Fx1', '') ; 'Fx1_aug00' -> ('Fx1', 'aug00').
    """
    match = re.match(r"^(.+?)_(aug\d+)$", folder_name)
    if match:
        return match.group(1), match.group(2)
    return folder_name, ""


def discover_versions(patient_id, fraction, cfg):
    """Return all flat versions of one fraction under DATA_ROOT.

    Both the original folder ('{fraction}', NoAug) and the augmented folders
    ('{fraction}_augNN') are read as flat sibling directories; no data is
    read from the separate AugOutput2 root.
    """
    patient_data_dir = os.path.join(cfg.root, patient_id)
    versions = []
    if not os.path.isdir(patient_data_dir):
        return versions

    for name in sorted(os.listdir(patient_data_dir)):
        path = os.path.join(patient_data_dir, name)
        if not os.path.isdir(path):
            continue
        base, tag = split_folder_version(name)
        if base != fraction:
            continue
        if tag:
            versions.append({"tag": tag, "label": tag, "data_dir": path})
        else:
            versions.append({"tag": "", "label": "NoAug", "data_dir": path})

    # NoAug first, then augmented tags in lexical order.
    versions.sort(key=lambda v: (0, "") if not v["tag"] else (1, v["tag"]))
    return versions


def ed_grid_for_version(patient_id, fraction, tag, cfg):
    """Return the ED grid path that matches one fraction version."""
    suffix = ("_" + tag) if tag else ""
    if fraction == cfg.offline_dir_name:
        return os.path.join(cfg.ed_root, patient_id, "ED_CT",
                            "ED_%s_offline%s.mhd" % (patient_id, suffix))
    return os.path.join(cfg.ed_root, patient_id, "ED_on_MR",
                        "ED_%s_%s%s.mhd" % (patient_id, fraction, suffix))


def reference_fraction_for(fraction, cfg):
    """Return the reference fraction id for an online fraction.

    The first fraction (n=1) references the offline plan; fraction n
    references the adaptive plan of fraction n-1.
    """
    match = re.match(r"^[Ff]x(\d+)$", fraction)
    if not match:
        return None
    number = int(match.group(1))
    if number == 1:
        return cfg.offline_dir_name
    return "Fx%d" % (number - 1)


def list_all_fractions(patient_dir, cfg):
    """Enumerate base fraction ids from DATA_ROOT, flattening augmented folders.

    Flat augmented folders ('{fraction}_augNN') are reduced to their base
    fraction; no fractions are pulled from the separate AugOutput2 root.
    """
    fractions = []
    if os.path.isdir(patient_dir):
        for name in sorted(os.listdir(patient_dir)):
            path = os.path.join(patient_dir, name)
            if not os.path.isdir(path) or name.startswith(".") \
                    or name.startswith("__"):
                continue
            base, _tag = split_folder_version(name)
            if base not in fractions:
                fractions.append(base)

    # Offline first, then online fractions by number, then anything else.
    def order_key(name):
        match = re.match(r"^[Ff]x(\d+)$", name)
        if name == cfg.offline_dir_name:
            return (0, 0)
        if match:
            return (1, int(match.group(1)))
        return (2, name)

    return sorted(fractions, key=order_key)


def process_patient(patient_dir, cfg, rows):
    patient_id = os.path.basename(patient_dir)
    offline_dir = find_child_folder(patient_dir, cfg.offline_dir_name)
    if offline_dir is None:
        print('  [SKIP] %s: no "%s" folder' % (patient_id, cfg.offline_dir_name))
        return

    fallback_plan, fallback_note = find_rtplan_file(offline_dir)
    if fallback_plan is None:
        print("  [SKIP] %s: %s" % (patient_id, fallback_note))
        return

    # Cache parsed plans so the reference matching does not re-read the DICOM.
    plan_cache = {}
    # Cache body masks per ED grid; beams of one fraction share one mask.
    body_cache = {}

    def get_beams(plan_path):
        if plan_path not in plan_cache:
            plan_cache[plan_path] = load_rt_plan(plan_path)
        return plan_cache[plan_path]

    fractions = list_all_fractions(patient_dir, cfg)
    if not cfg.render_offline:
        fractions = [f for f in fractions if f != cfg.offline_dir_name]

    # rendered[fraction][version-label] = list of (beam, cp, seg_name).
    rendered = {}

    for fraction in fractions:
        versions = discover_versions(patient_id, fraction, cfg)
        if not versions:
            print("    [SKIP] %s: no usable fraction version" % fraction)
            continue

        fraction_render = {}
        for version in versions:
            tag, label = version["tag"], version["label"]

            plan_path, _note = find_rtplan_file(version["data_dir"])
            if plan_path is None:
                # Augmented folders carry no re-optimised plan; the aperture
                # geometry is unchanged, so reuse the offline plan.
                plan_path = fallback_plan
            if plan_path is None or not os.path.isfile(plan_path):
                print("    [SKIP] %s/%s: no plan" % (fraction, label))
                continue

            ed_path = ed_grid_for_version(patient_id, fraction, tag, cfg)
            if not mhd_raw_is_complete(ed_path):
                print("    [SKIP] %s/%s: ED grid missing/incomplete"
                      % (fraction, label))
                continue

            reference_image = sitk.ReadImage(ed_path)
            rtstruct_path = os.path.join(version["data_dir"],
                                        cfg.rtstruct_filename)
            beams = get_beams(plan_path)

            out_name = fraction + (("_" + tag) if tag else "")
            out_dir = os.path.join(cfg.out, patient_id, out_name)
            ensure_dir(out_dir)

            version_cps = []
            for beam in beams:
                cp_list = beam["control_points"]
                if cfg.limit_cp > 0:
                    cp_list = cp_list[:cfg.limit_cp]

                # One shared beam context per beam; every CP reuses it.
                ctx = prepare_beam_context(beam, reference_image, cfg,
                                           body_cache=body_cache,
                                           rtstruct_path=rtstruct_path)
                for cp_index, cp in enumerate(cp_list):
                    seg_name = "Seg_beam%d_cp%03d" % (beam["beam_number"], cp_index)
                    seg_out = os.path.join(out_dir, seg_name + ".mhd")
                    # Rendered files are enumerated from the directory; the
                    # manifest only records reference matching, so no row here.
                    if not (cfg.skip_existing and os.path.isfile(seg_out)):
                        seg_array, body_mode = render_segment_map(beam, cp, ctx)
                        seg_image = sitk.GetImageFromArray(seg_array)
                        seg_image.CopyInformation(reference_image)
                        sitk.WriteImage(seg_image, seg_out,
                                        useCompression=cfg.use_compression)
                    version_cps.append((beam, cp, seg_name))

            fraction_render[label] = version_cps
            print("    %s/%s: %d seg map(s) -> %s"
                  % (fraction, label, len(version_cps), out_dir))

        rendered[fraction] = fraction_render

    # Cross-version reference matching. Each input control point is matched
    # against every version of the reference fraction (NoAug + k augmented),
    # so k augmentations produce k additional reference matches per CP.
    for fraction in fractions:
        ref_fraction = reference_fraction_for(fraction, cfg)
        if ref_fraction is None or ref_fraction not in rendered:
            continue
        ref_versions = discover_versions(patient_id, ref_fraction, cfg)

        for label, cp_list in rendered[fraction].items():
            for beam, cp, seg_name in cp_list:
                for ref_version in ref_versions:
                    ref_label = ref_version["label"]
                    ref_plan_path, _ = find_rtplan_file(ref_version["data_dir"])
                    if ref_plan_path is None:
                        ref_plan_path = fallback_plan
                    if ref_plan_path is None:
                        continue
                    ref_beams = get_beams(ref_plan_path)
                    match = select_reference_cp(beam, cp, ref_beams)
                    if match is None:
                        ref_name, sim_str = "NONE", "0.0"
                    else:
                        ref_beam, ref_cp, sim, gantry_diff = match
                        ref_cp_index = next(
                            i for i, c in enumerate(ref_beam["control_points"])
                            if c is ref_cp)
                        ref_name = "ref_beam%d_cp%03d" % (
                            ref_beam["beam_number"], ref_cp_index)
                        sim_str = "%.4f" % sim
                    rows.append([patient_id, fraction, label, seg_name,
                                 ref_fraction, ref_label, ref_name,
                                 sim_str])


# ----------------------------------------------------------------------------
# scan-only mode
# ----------------------------------------------------------------------------
def scan_only(cfg):
    patient_dirs = list_subdirs(cfg.root)
    print("%d patient folder(s) under %s" % (len(patient_dirs), cfg.root))
    for patient_dir in patient_dirs:
        pid = os.path.basename(patient_dir)
        offline_dir = find_child_folder(patient_dir, cfg.offline_dir_name)
        if offline_dir:
            rp, note = find_rtplan_file(offline_dir)
        else:
            rp, note = None, "no offline"
        print("- %s" % pid)
        print("    ref plan: %s (%s)"
              % (os.path.basename(rp) if rp else "MISSING", note))
        for frac in list_subdirs(patient_dir, skip_names=(cfg.offline_dir_name,)):
            fp, _ = find_rtplan_file(frac)
            edp, _ = find_reference_grid(pid, os.path.basename(frac), cfg)
            print("    %-12s plan: %-12s ED: %s"
                  % (os.path.basename(frac),
                     os.path.basename(fp) if fp else "MISSING",
                     "ok" if edp else "MISSING"))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    cfg = Config()
    cfg.describe()

    if not os.path.isdir(cfg.root):
        print("[ERROR] DATA_ROOT does not exist: %s" % cfg.root)
        return 2

    if cfg.scan_only:
        scan_only(cfg)
        return 0

    patient_dirs = list_subdirs(cfg.root)
    if not patient_dirs:
        print("[ERROR] no patient folders under %s" % cfg.root)
        return 2
    if cfg.max_patients > 0:
        patient_dirs = patient_dirs[:cfg.max_patients]

    ensure_dir(cfg.out)
    rows = []
    start = time.time()

    for patient_dir in tqdm(patient_dirs, desc="Patients"):
        pid = os.path.basename(patient_dir)
        print("[%s]" % pid)
        try:
            process_patient(patient_dir, cfg, rows)
        except Exception as exc:
            print("  [FAIL] %s: %s" % (pid, str(exc)[:120]))

    manifest_path = os.path.join(cfg.out, "seg_manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "fraction_id", "version", "input_segment",
                         "ref_fraction", "ref_version", "reference_segment",
                         "similarity"])
        writer.writerows(rows)

    print("\nDone in %.1f s" % (time.time() - start))
    print("  patients     : %d" % len(patient_dirs))
    print("  match pairs  : %d" % len(rows))
    print("  manifest     : %s" % manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
