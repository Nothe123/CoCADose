from __future__ import print_function

import csv
import hashlib
import os
import re

import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image, ImageDraw

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# ============================================================================
# CONFIGURATION  --  edit here, no command line arguments
# ============================================================================
DATA_ROOT = r"D:\Dose\Data"
# D: volume is full; augmented packages are staged on C: until space on D:
# is cleared, then they can be moved back to r"D:\Dose\AugOutput".
OUTPUT_ROOT = r"C:\Users\Administrator\source\repos\CECA\AugOutput2"
OFFLINE_DIR_NAME = "Offline"

# anatomy / density image candidates, resolved in this order inside each fraction.
# once true electron-density maps are available, put their filename first so the
# same pipeline deforms ED maps instead of the raw CT/MR images.
ANATOMY_CANDIDATES = ("ED.mhd", "CT.mhd", "MR.mhd")
# binary contour labels (MetaImage) that must be propagated together
MHD_CONTOUR_NAMES = ("bladder", "PTV", "rectum")

# DICOM RT structure set holding the full patient/organ/couch structure list
RTSTRUCT_FILENAME = "RTs.dcm"
# Decimal places kept when writing warped contour coordinates (mm). The source
# TPS export keeps ~0.1 mm, so 3 decimals (1 micron) preserves every meaningful
# digit while avoiding the false precision of a full float64 string and keeps
# the file compact. Set to None to keep full float64 precision.
CONTOUR_DECIMALS = 3

# couch / hardware identification. Any ROI whose name contains one of these
# keywords or starts with one of these prefixes is kept exactly as drawn.
EXCLUDE_KEYWORDS = ("couch", "bridge", "mattress", "hard-plate", "support")
EXCLUDE_PREFIXES = ("z", "yt")

# B-spline free-form deformation (manuscript Section 2.3.4)
GRID_SPACING_MM = 15.0          # uniform control-point spacing in x/y/z (mm)
DISPLACEMENT_MM = 10.0          # each control-point offset sampled from U(-10, 10) mm
BSPLINE_ORDER = 3               # cubic B-spline; dense smooth field, matches ref [25]
N_VARIANTS = 3                 # augmented variants generated per fraction

# Folding guard: a candidate field is accepted only when every voxel has a
# positive Jacobian determinant (no self-intersection, topology preserved).
# A rejected candidate is re-sampled with a different sub-seed until valid.
ENFORCE_NO_FOLDING = True
# Jacobian determinant must stay above this safety margin; 0 would only forbid
# exact folding, a small positive margin also rejects near-singular compression.
MIN_JACOBIAN = 0.02
MAX_FOLD_RETRIES = 50           # re-sample attempts before giving up a variant

# interpolation: continuous anatomy uses smooth interpolation, discrete labels
# must use nearest neighbour so no new label values are introduced
ANATOMY_INTERPOLATOR = sitk.sitkBSpline
CONTOUR_INTERPOLATOR = sitk.sitkNearestNeighbor

# output switches
WRITE_MHD = True                # write warped anatomy + MetaImage contour labels
WRITE_RTSTRUCT = True           # write warped DICOM RT structure set

# verification overlay: when enabled, selected ROIs from the warped RT structure
# set are rasterized onto the reference grid and saved as MetaImage masks, so the
# deformed contours can be visually checked against the warped anatomy.
SAVE_VERIFICATION_MHD = True
# important structures to rasterize; names absent in a given case are skipped.
VERIFICATION_ROI_NAMES = ("patient", "PTV", "Bladder", "GTV",
                          "CTV", "Rectum", "Liver")
# variants to verify; default checks only the first variant to limit disk use.
# set to tuple(range(N_VARIANTS)) to verify every variant.
VERIFICATION_VARIANT_INDICES = (0,)
VERIFICATION_SUBDIR = "verify"

# reproducibility / output control
RANDOM_SEED = 20250101
SKIP_EXISTING = True
USE_COMPRESSION = False         # write uncompressed MetaImage pixel data (.raw)
MAX_PATIENTS = 0
# ============================================================================


class Config(object):
    """Plain container for the CONFIGURATION block."""

    def __init__(self):
        self.root = DATA_ROOT
        self.out = OUTPUT_ROOT
        self.offline_dir_name = OFFLINE_DIR_NAME
        self.anatomy_candidates = ANATOMY_CANDIDATES
        self.mhd_contour_names = MHD_CONTOUR_NAMES
        self.rtstruct_filename = RTSTRUCT_FILENAME
        self.contour_decimals = CONTOUR_DECIMALS
        self.exclude_keywords = EXCLUDE_KEYWORDS
        self.exclude_prefixes = EXCLUDE_PREFIXES
        self.grid_spacing_mm = GRID_SPACING_MM
        self.displacement_mm = DISPLACEMENT_MM
        self.bspline_order = BSPLINE_ORDER
        self.n_variants = N_VARIANTS
        self.enforce_no_folding = ENFORCE_NO_FOLDING
        self.min_jacobian = MIN_JACOBIAN
        self.max_fold_retries = MAX_FOLD_RETRIES
        self.anatomy_interpolator = ANATOMY_INTERPOLATOR
        self.contour_interpolator = CONTOUR_INTERPOLATOR
        self.write_mhd = WRITE_MHD
        self.write_rtstruct = WRITE_RTSTRUCT
        self.save_verification = SAVE_VERIFICATION_MHD
        self.verification_roi_names = VERIFICATION_ROI_NAMES
        self.verification_variant_indices = VERIFICATION_VARIANT_INDICES
        self.verification_subdir = VERIFICATION_SUBDIR
        self.base_seed = RANDOM_SEED
        self.skip_existing = SKIP_EXISTING
        self.use_compression = USE_COMPRESSION
        self.max_patients = MAX_PATIENTS

    def describe(self):
        print("=" * 78)
        print("B-spline Data Augmentation Configuration")
        print("  patient data root       : %s" % self.root)
        print("  output root            : %s" % self.out)
        print("  offline folder name    : %s" % self.offline_dir_name)
        print("  anatomy candidates     : %s" % ", ".join(self.anatomy_candidates))
        print("  mhd contour labels     : %s" % ", ".join(self.mhd_contour_names))
        print("  RT structure file      : %s" % self.rtstruct_filename)
        print("  contour decimals       : %s"
              % ("full float64" if self.contour_decimals is None
                 else self.contour_decimals))
        print("  couch keywords         : %s" % ", ".join(self.exclude_keywords))
        print("  couch prefixes         : %s" % ", ".join(self.exclude_prefixes))
        print("  control-point spacing  : %.1f mm" % self.grid_spacing_mm)
        print("  displacement range     : +/- %.1f mm (uniform)" % self.displacement_mm)
        print("  B-spline order         : %d" % self.bspline_order)
        print("  folding guard          : %s" % self.enforce_no_folding)
        if self.enforce_no_folding:
            print("    min Jacobian margin  : %.3f" % self.min_jacobian)
        print("  variants per fraction  : %d" % self.n_variants)
        print("  write mhd / rtstruct   : %s / %s"
              % (self.write_mhd, self.write_rtstruct))
        print("  verification mhd       : %s" % self.save_verification)
        if self.save_verification:
            print("    verify ROIs          : %s"
                  % ", ".join(self.verification_roi_names))
            print("    verify variants      : %s"
                  % ",".join(str(i) for i in self.verification_variant_indices))
        print("  base random seed       : %d" % self.base_seed)
        print("  skip existing          : %s" % self.skip_existing)
        print("  compression            : %s" % self.use_compression)
        print("  max patients           : %s" % (self.max_patients or "all"))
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


def find_anatomy_image(fraction_dir, cfg):
    """Resolve the continuous anatomy/density image for one fraction."""
    for candidate in cfg.anatomy_candidates:
        path = os.path.join(fraction_dir, candidate)
        if os.path.isfile(path):
            return path
    return None


def derive_seed(base_seed, patient_id, fraction_id, variant):
    """Deterministic, run-independent seed for a single (fraction, variant)."""
    key = "%d|%s|%s|%d" % (base_seed, patient_id, fraction_id, variant)
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def is_deformable_roi(roi_name, cfg):
    """Return True for patient/organ ROIs, False for couch/hardware ROIs."""
    name = roi_name.strip().lower()
    for keyword in cfg.exclude_keywords:
        if keyword in name:
            return False
    for prefix in cfg.exclude_prefixes:
        if name.startswith(prefix):
            return False
    return True


def prepare_inputs(fraction_dir, cfg):
    """Load the anatomy image that defines the reference grid geometry.

    The RT structure set is the authoritative contour source; the standalone
    MetaImage labels in the data folders are stale 2D exports and are not used.
    The anatomy image (MR/CT) therefore supplies the single reference geometry
    on which the B-spline field and every rasterized mask are built.
    """
    anatomy_path = find_anatomy_image(fraction_dir, cfg)
    if anatomy_path is None:
        return None
    anatomy_name = os.path.basename(anatomy_path)
    anatomy = sitk.ReadImage(anatomy_path)
    return anatomy, anatomy_name, anatomy


def field_min_jacobian(transform, reference_image):
    """Return the minimum Jacobian determinant of the transform on the grid."""
    displacement = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, reference_image.GetSize(),
        reference_image.GetOrigin(), reference_image.GetSpacing(),
        reference_image.GetDirection())
    jacobian = sitk.DisplacementFieldJacobianDeterminant(displacement)
    return float(sitk.GetArrayFromImage(jacobian).min())


def build_bspline_transform(reference_image, cfg, rng):
    """Build one random B-spline free-form deformation on the reference grid.

    When folding protection is enabled, candidate fields are rejected until
    their minimum Jacobian determinant clears the safety margin; the supplied
    RNG advances on each retry, so every candidate uses a fresh random field.
    The returned retry count records how many candidates were rejected.
    """
    size = np.array(reference_image.GetSize(), dtype=np.float64)
    spacing = np.array(reference_image.GetSpacing(), dtype=np.float64)
    physical_size = size * spacing
    mesh_size = [max(1, int(round(length / cfg.grid_spacing_mm)))
                 for length in physical_size]

    retries = 0
    while True:
        transform = sitk.BSplineTransformInitializer(
            image1=reference_image,
            transformDomainMeshSize=mesh_size,
            order=cfg.bspline_order,
        )
        n_parameters = len(transform.GetParameters())
        offsets = rng.uniform(-cfg.displacement_mm,
                              cfg.displacement_mm, n_parameters)
        transform.SetParameters(offsets.tolist())

        if not cfg.enforce_no_folding:
            return transform, mesh_size, retries

        min_jac = field_min_jacobian(transform, reference_image)
        if min_jac > cfg.min_jacobian:
            return transform, mesh_size, retries

        retries += 1
        if retries >= cfg.max_fold_retries:
            raise RuntimeError(
                "could not build a fold-free field after %d retries "
                "(min Jacobian %.4f)" % (retries, min_jac))


def apply_deformation(image, transform, interpolator):
    """Warp an image on its own grid using the supplied B-spline transform."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(image)
    resampler.SetTransform(transform)
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(image.GetPixelID())
    return resampler.Execute(image)


def write_warped_anatomy(anatomy, anatomy_name, transform, cfg, out_dir):
    """Warp the anatomy image and write it to the variant folder."""
    warped_anatomy = apply_deformation(
        anatomy, transform, cfg.anatomy_interpolator)
    anatomy_out = os.path.join(out_dir, anatomy_name)
    sitk.WriteImage(warped_anatomy, anatomy_out,
                    useCompression=cfg.use_compression)
    return anatomy_out


def build_original_label_images(rtstruct_ds, roi_names, reference_image):
    """Rasterize the ORIGINAL ROIs on the reference grid, once per fraction.

    The unmodified contours are planar and align one-to-one with the image
    slices, so these labels are continuous in z and have no gaps. They are
    independent of the variant and are reused inside every variant loop.
    """
    label_images = {}
    for wanted_name in roi_names:
        label = rasterize_roi(rtstruct_ds, wanted_name, reference_image)
        if label is None or label.sum() == 0:
            continue
        mask_image = sitk.GetImageFromArray(label)
        mask_image.CopyInformation(reference_image)
        label_images[wanted_name] = mask_image
    return label_images


def write_warped_label_masks(label_images, wanted_names, transform,
                             target_dir, prefix, cfg):
    """Warp binary labels with the shared transform and write MetaImage masks.

    The labels pass through the same B-spline resample framework as the
    anatomy, using nearest-neighbour interpolation so no new values appear;
    this keeps them gap-free and geometrically aligned with the warped image.
    """
    ensure_dir(target_dir)
    saved = []
    for wanted_name in wanted_names:
        if wanted_name not in label_images:
            continue
        warped = apply_deformation(
            label_images[wanted_name], transform, cfg.contour_interpolator)
        stem = normalize_roi_name(wanted_name).replace(" ", "_")
        file_name = ("%s_%s.mhd" % (prefix, stem)) if prefix else (
            "%s.mhd" % stem)
        sitk.WriteImage(warped, os.path.join(target_dir, file_name),
                        useCompression=cfg.use_compression)
        saved.append(normalize_roi_name(wanted_name))
    return saved


def format_contour_data(flat_coords, cfg):
    """Convert warped coordinates to DICOM Decimal String values.

    A fixed number of decimals removes false float64 precision and keeps the
    written token short; pydicom accepts the formatted strings directly. When
    contour_decimals is None the raw Python floats (full precision) are kept.
    """
    if cfg.contour_decimals is None:
        return flat_coords.tolist()
    template = "%." + str(cfg.contour_decimals) + "f"
    return [template % value for value in flat_coords]


def deform_rtstruct(rtstruct_path, transform, cfg, out_path):
    """Warp patient/organ contours; leave couch/hardware contours untouched."""
    ds = pydicom.dcmread(rtstruct_path)
    name_by_number = {item.ROINumber: item.ROIName
                      for item in ds.StructureSetROISequence}

    deformed_rois = 0
    skipped_rois = 0
    for roi_contour in ds.ROIContourSequence:
        roi_name = name_by_number[roi_contour.ReferencedROINumber]
        if not is_deformable_roi(roi_name, cfg):
            # Couch/hardware structure: do not modify any of its points.
            skipped_rois += 1
            continue
        if not hasattr(roi_contour, "ContourSequence"):
            continue
        for contour in roi_contour.ContourSequence:
            points = np.array(contour.ContourData,
                              dtype=np.float64).reshape(-1, 3)
            warped = np.empty_like(points)
            for i, point in enumerate(points):
                warped[i] = transform.TransformPoint(tuple(point))
            contour.ContourData = format_contour_data(
                warped.reshape(-1), cfg)
        deformed_rois += 1

    ds.save_as(out_path)
    return deformed_rois, skipped_rois


def normalize_roi_name(roi_name):
    """Lowercase a ROI name and strip non-alphabetic suffixes/punctuation.

    'Bladder-0.3' and 'Bladder' both normalize to 'bladder', while
    'BladderWall' stays 'bladderwall' and cannot be confused with 'Bladder'.
    """
    return re.sub(r"[^a-z ]", "", roi_name.strip().lower()).strip()


def rasterize_roi(rtstruct_ds, wanted_name, reference_image):
    """Rasterize one ROI from a RT structure set onto the reference grid.

    Contour points are mapped through the reference geometry and each planar
    contour is filled with Pillow; returns a uint8 array in numpy (z, y, x)
    order, or None when the requested ROI is absent or empty.
    """
    target_number = None
    for item in rtstruct_ds.StructureSetROISequence:
        if normalize_roi_name(item.ROIName) == normalize_roi_name(wanted_name):
            target_number = item.ROINumber
            break
    if target_number is None:
        return None

    roi_contour = next(
        item for item in rtstruct_ds.ROIContourSequence
        if item.ReferencedROINumber == target_number)
    if not hasattr(roi_contour, "ContourSequence"):
        return None

    nx, ny, nz = reference_image.GetSize()
    label = np.zeros((nz, ny, nx), dtype=np.uint8)

    for contour in roi_contour.ContourSequence:
        points = np.array(contour.ContourData,
                          dtype=np.float64).reshape(-1, 3)
        indices = np.array([
            reference_image.TransformPhysicalPointToIndex(tuple(point))
            for point in points])
        iz = int(round(indices[:, 2].mean()))
        if iz < 0 or iz >= nz:
            continue
        xy = [(int(round(ix)), int(round(iy)))
              for ix, iy in zip(indices[:, 0], indices[:, 1])]
        plane = Image.new("L", (nx, ny), 0)
        ImageDraw.Draw(plane).polygon(xy, outline=1, fill=1)
        label[iz] = np.maximum(label[iz], np.array(plane, dtype=np.uint8))

    return label


# ----------------------------------------------------------------------------
# per-fraction / per-patient processing
# ----------------------------------------------------------------------------
def process_fraction(patient_id, fraction_dir, cfg, rows):
    fraction_id = os.path.basename(fraction_dir)
    prepared = prepare_inputs(fraction_dir, cfg)
    if prepared is None:
        print("      [SKIP] %s: no anatomy image" % fraction_id)
        rows.append([patient_id, fraction_id, "", "",
                     "skipped: no anatomy image"])
        return

    anatomy, anatomy_name, reference = prepared

    rtstruct_path = os.path.join(fraction_dir, cfg.rtstruct_filename)
    has_rtstruct = os.path.isfile(rtstruct_path)

    # Rasterize the ORIGINAL contours once. They align one-to-one with the
    # reference slices and are gap-free; each variant warps these labels with
    # the same transform applied to the anatomy, instead of re-projecting the
    # warped (non-planar) contours onto averaged slices.
    original_label_images = {}
    if has_rtstruct:
        original_ds = pydicom.dcmread(rtstruct_path)
        needed_names = list(cfg.mhd_contour_names)
        if cfg.save_verification:
            for name in cfg.verification_roi_names:
                if name not in needed_names:
                    needed_names.append(name)
        original_label_images = build_original_label_images(
            original_ds, needed_names, reference)

    for variant in range(cfg.n_variants):
        variant_id = "aug%02d" % variant
        out_dir = os.path.join(cfg.out, patient_id, fraction_id, variant_id)

        anatomy_out = os.path.join(out_dir, anatomy_name)
        rts_out = os.path.join(out_dir, cfg.rtstruct_filename)

        # component (re)build flags, each independently skippable
        run_anatomy = cfg.write_mhd and not (
            cfg.skip_existing and os.path.isfile(anatomy_out))
        run_rts = cfg.write_rtstruct and has_rtstruct and not (
            cfg.skip_existing and os.path.isfile(rts_out))

        mhd_stems = [normalize_roi_name(n).replace(" ", "_") + ".mhd"
                     for n in cfg.mhd_contour_names]
        run_mhd_masks = cfg.write_mhd and not (
            cfg.skip_existing and all(
                os.path.isfile(os.path.join(out_dir, s)) for s in mhd_stems))

        verify_dir = os.path.join(out_dir, cfg.verification_subdir)
        want_verify = (cfg.save_verification
                       and variant in cfg.verification_variant_indices)
        run_verify = want_verify and not (
            cfg.skip_existing and os.path.isdir(verify_dir)
            and any(f.endswith(".mhd") for f in os.listdir(verify_dir)))

        if not any((run_anatomy, run_rts, run_mhd_masks, run_verify)):
            rows.append([patient_id, fraction_id, variant_id, anatomy_name,
                         "ok (existing)"])
            continue

        # The deterministic seed reproduces the identical B-spline field for
        # this variant, so independently skipped components stay aligned.
        seed = derive_seed(cfg.base_seed, patient_id, fraction_id, variant)
        rng = np.random.RandomState(seed)
        transform, mesh_size, retries = build_bspline_transform(
            reference, cfg, rng)
        ensure_dir(out_dir)

        details = []
        if retries:
            details.append("fold retries:%d" % retries)

        # The warped RTSTRUCT is kept for plan re-optimisation in the TPS; it is
        # not used to rasterize the MetaImage masks.
        if run_rts:
            n_deformed, n_skipped = deform_rtstruct(
                rtstruct_path, transform, cfg, rts_out)
            details.append("rtstruct deformed:%d skipped:%d"
                           % (n_deformed, n_skipped))

        if run_anatomy:
            write_warped_anatomy(anatomy, anatomy_name,
                                 transform, cfg, out_dir)
            details.append("anatomy")

        # Masks are the original labels warped through the same transform as
        # the anatomy, so they stay gap-free and aligned with the warped image.
        if run_mhd_masks:
            mhd_saved = write_warped_label_masks(
                original_label_images, cfg.mhd_contour_names, transform,
                out_dir, "", cfg)
            details.append("mhd masks:%s" % ",".join(mhd_saved))

        if run_verify:
            ensure_dir(verify_dir)
            verify_saved = write_warped_label_masks(
                original_label_images, cfg.verification_roi_names, transform,
                verify_dir, "verify", cfg)
            details.append("verify:%s" % ",".join(verify_saved))

        mesh_text = "x".join(str(m) for m in mesh_size)
        rows.append([patient_id, fraction_id, variant_id, anatomy_name,
                     "ok | seed:%d | mesh:%s | %s"
                     % (seed, mesh_text, " | ".join(details))])


def process_patient(patient_dir, cfg, rows):
    patient_id = os.path.basename(patient_dir)
    print("[%s]" % patient_id)

    fraction_dirs = list_subdirs(patient_dir)
    if not fraction_dirs:
        print("  [WARN] no fraction folders")
        rows.append([patient_id, "", "", "", "skipped: no fraction folders"])
        return

    for fraction_dir in fraction_dirs:
        print("    %s" % os.path.basename(fraction_dir))
        process_fraction(patient_id, fraction_dir, cfg, rows)


def write_manifest(cfg, rows):
    manifest_path = os.path.join(cfg.out, "aug_manifest.csv")
    ensure_dir(cfg.out)
    with open(manifest_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient", "fraction", "variant",
                         "anatomy_file", "status"])
        writer.writerows(rows)
    return manifest_path


def main():
    cfg = Config()
    cfg.describe()

    patient_dirs = list_subdirs(cfg.root)
    if cfg.max_patients:
        patient_dirs = patient_dirs[:cfg.max_patients]
    print("%d patient folder(s) under %s" % (len(patient_dirs), cfg.root))

    rows = []
    for patient_dir in tqdm(patient_dirs, desc="Patients"):
        process_patient(patient_dir, cfg, rows)

    manifest_path = write_manifest(cfg, rows)
    print("\n%d manifest row(s) written to %s" % (len(rows), manifest_path))


if __name__ == "__main__":
    main()
