

from __future__ import print_function

import csv
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import SimpleITK as sitk
import ants

try:
    from tqdm import tqdm
except ImportError:                                     # graceful fallback
    def tqdm(iterable, **kwargs):
        return iterable


# ============================================================================
# CONFIGURATION  --  edit here, no command line arguments
# ============================================================================
DATA_ROOT = r"D:\Dose\Data"                   # one sub folder per patient
OUTPUT_ROOT = r"D:\Dose\EDOutput"           # where the ED maps go
DENSITY_TABLE = r"D:\Dose\Data\DensityTable_HU_to_ED.txt"

OFFLINE_DIR_NAME = "Offline"        # offline CT folder name inside each patient folder

HU_COL = 1                          # 1-based column of HU in the density table
ED_COL = 2                          # 1-based column of rED in the density table
HU_SLOPE = 1.0                      # scale applied to stored CT values before lookup
HU_INTERCEPT = 0.0                  # offset applied to stored CT values before lookup

# ---- CT -> MR registration (ANTs) -----------------------------------------
ALIGN = "rigid"                     # 'rigid' | 'affine'  (first stage transform type)
REGISTRATION_DRIVER = "ct"          # 'ct' register the CT volume | 'ed' register the ED map
REGISTRATION_TARGET = "each_fraction"   # 'each_fraction' | 'reference'
REFERENCE_FRACTION = ""             # used by 'reference'; "" -> first fraction alphabetically

# mask settings
USE_BODY_MASK = False               # restrict rigid metric to patient body;
                                    # enable only when volumes have large couch / air artefacts
USE_ORGAN_MASK = True               # use organ contours to guide deformable registration
ORGAN_MASK_STAGE = "deformable"     # 'rigid' | 'deformable' | 'both'
                                    # recommended: deformable only -- rigid uses full FOV for
                                    # global stability, deformable focuses on target/OAR precision

# organ keywords by site (auto-detected from folder / contour names)
ORGAN_KEYWORDS_PROSTATE = ("bladder", "prostate", "rectum", "ctv", "ptv")
ORGAN_KEYWORDS_LIVER = ("liver", "ctv", "ptv", "gtv")

SAVE_TRANSFORMS = True              # keep the transform files for audit

# ---- ANTs deformable parameters (SyNAggro) ---------------------------------
DEFORMABLE = True                   # rigid, then deformable refinement
DEFORMABLE_METRIC = "mi"            # 'mi' = Mutual Information, BEST for cross-modal CT->MR
                                    # 'meansquares' = only for same-modality MR->MR
                                    # 'cc' = cross-correlation, alternative cross-modal
DEFORMABLE_ITERATIONS = (100, 50, 0)
DEFORMABLE_FLOW_SIGMA = 0.5
DEFORMABLE_GRAD_STEP = 2

# ---- output control --------------------------------------------------------
WRITE_MR_GRID = True                # also produce ED maps on the fraction MR grid
SKIP_EXISTING = True                # do not recompute ED maps already on disk
MAX_PATIENTS = 0                    # 0 = all patients, N = first N patients only
SCAN_ONLY = False                   # True = only print the discovered CT/MR pairing
# ============================================================================
IMAGE_EXTS = ('.mhd', '.mha')

# filenames that never correspond to the primary anatomical volume
AUX_KEYWORDS = ('dose', 'rtst', 'rtstruct', 'rtdose', 'mask', 'seg', 'label',
                'contour', 'structure', 'bladder', 'prostate', 'rectum',
                'oar', 'dvf', 'deform', 'dicom', 'rs.', 'plan')

CT_KEYWORDS = ('ct', 'offline', 'planning')
MR_KEYWORDS = ('mr', 'mri', 't2')

# CT body contour threshold in Hounsfield units
CT_BODY_HU = -500.0


class Config(object):
    """Plain container for the CONFIGURATION block, keeps call sites readable."""

    def __init__(self):
        self.root = DATA_ROOT
        self.out = OUTPUT_ROOT
        self.density_table = DENSITY_TABLE
        self.offline_dir_name = OFFLINE_DIR_NAME
        self.hu_col = HU_COL
        self.ed_col = ED_COL
        self.hu_slope = HU_SLOPE
        self.hu_intercept = HU_INTERCEPT
        self.align = ALIGN
        self.driver = REGISTRATION_DRIVER
        self.target = REGISTRATION_TARGET
        self.reference_fraction = REFERENCE_FRACTION
        self.use_body_mask = USE_BODY_MASK
        self.use_organ_mask = USE_ORGAN_MASK
        self.organ_mask_stage = ORGAN_MASK_STAGE
        self.organ_keywords_prostate = ORGAN_KEYWORDS_PROSTATE
        self.organ_keywords_liver = ORGAN_KEYWORDS_LIVER
        self.save_transforms = SAVE_TRANSFORMS
        self.deformable = DEFORMABLE
        self.deformable_metric = DEFORMABLE_METRIC
        self.deformable_iterations = DEFORMABLE_ITERATIONS
        self.deformable_flow_sigma = DEFORMABLE_FLOW_SIGMA
        self.deformable_grad_step = DEFORMABLE_GRAD_STEP
        self.no_mr_grid = not WRITE_MR_GRID
        self.skip_existing = SKIP_EXISTING
        self.max_patients = MAX_PATIENTS
        self.scan_only = SCAN_ONLY

    def describe(self):
        """Print the full configuration summary to stdout."""
        print('=' * 78)
        print('Configuration')
        print('  input  (DATA_ROOT)      : %s' % self.root)
        print('  output (OUTPUT_ROOT)    : %s' % self.out)
        print('  density table           : %s  (HU col %d -> rED col %d)'
              % (self.density_table, self.hu_col, self.ed_col))
        print('  offline CT folder name  : %s' % self.offline_dir_name)
        print('  HU rescale              : slope %.3f, intercept %.3f'
              % (self.hu_slope, self.hu_intercept))
        print('  CT -> MR registration   : %s + %s (ANTs backend, driver=%s, target=%s)'
              % (self.align,
                 'deformable' if self.deformable else 'no deformable',
                 self.driver, self.target))
        print('  deformable metric       : %s' % self.deformable_metric)
        print('  organ mask guidance     : %s (stage=%s)'
              % (self.use_organ_mask, self.organ_mask_stage))
        print('  body mask for metric    : %s' % self.use_body_mask)
        print('  save transforms         : %s' % self.save_transforms)
        print('  write ED on MR grid     : %s' % (not self.no_mr_grid))
        print('  skip existing outputs   : %s' % self.skip_existing)
        print('  max patients            : %s' % (self.max_patients or 'all'))
        print('  scan only               : %s' % self.scan_only)
        print('=' * 78)


# ----------------------------------------------------------------------------
# generic helper functions
# ----------------------------------------------------------------------------
def ensure_dir(path):
    """Create a directory if it does not already exist."""
    if path and not os.path.isdir(path):
        os.makedirs(path)


def list_image_files(folder):
    """Return all image volumes directly inside *folder*, sorted alphabetically."""
    if not os.path.isdir(folder):
        return []
    result = []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(IMAGE_EXTS):
            continue
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            result.append(path)
    return result


def pick_primary_image(folder, include_keywords, exclude_keywords, label):
    """Select the primary anatomical volume inside *folder* using keyword rules.

    Exclusion keywords are applied first to remove auxiliary files; inclusion
    keywords are then used to prefer the most likely candidate.
    """
    files = list_image_files(folder)
    if not files:
        return None, 'no %s image (*.mhd/*.mha) found in %s' % (label, folder)

    def excluded(path):
        low = os.path.basename(path).lower()
        return any(k in low for k in exclude_keywords)

    candidates = [p for p in files if not excluded(p)]
    if not candidates:
        return None, 'all %d image(s) in %s look like auxiliary volumes' % (len(files), folder)

    preferred = [p for p in candidates
                 if any(k in os.path.basename(p).lower() for k in include_keywords)]
    if len(preferred) == 1:
        return preferred[0], 'matched %s keyword' % label
    if len(preferred) > 1:
        preferred.sort(key=lambda p: (len(os.path.basename(p)), p))
        return preferred[0], 'several %s-like candidates, took %s' % (
            label, os.path.basename(preferred[0]))

    if len(candidates) == 1:
        return candidates[0], 'single candidate'
    candidates.sort(key=lambda p: (len(os.path.basename(p)), p))
    return candidates[0], 'several candidates, took %s' % os.path.basename(candidates[0])


def find_fraction_mr(fraction_dir, patient_id, fraction_id):
    """Locate the primary MR volume of one fraction, following the Positioning naming convention.

    First tries exact Positioning_<patient>_<fraction> match; falls back to
    keyword-based selection if not found. Recon and mask volumes are excluded.
    """
    files = list_image_files(fraction_dir)
    if not files:
        return None, 'no MR image (*.mhd/*.mha) found in %s' % fraction_dir

    expected = ('positioning_%s_%s' % (patient_id, fraction_id)).lower()
    exact = [p for p in files
             if os.path.splitext(os.path.basename(p))[0].lower() == expected]
    if len(exact) == 1:
        return exact[0], 'exact Positioning naming'

    def excluded(path):
        low = os.path.basename(path).lower()
        return any(k in low for k in AUX_KEYWORDS) or 'recon' in low

    positioning = [p for p in files
                   if 'positioning' in os.path.basename(p).lower() and not excluded(p)]
    if len(positioning) == 1:
        return positioning[0], 'Positioning volume'
    if len(positioning) > 1:
        positioning.sort(key=lambda p: (len(os.path.basename(p)), p))
        return positioning[0], 'several Positioning volumes, took %s' % (
            os.path.basename(positioning[0]))

    return pick_primary_image(fraction_dir, MR_KEYWORDS + ('positioning', 'recon'),
                              AUX_KEYWORDS, 'MR')


def list_subdirs(folder, skip_names=()):
    """Return immediate subdirectories of *folder*, skipping hidden / auxiliary ones."""
    if not os.path.isdir(folder):
        return []
    skip = [s.lower() for s in skip_names]
    result = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isdir(path):
            continue
        if name.startswith('.') or name.startswith('__'):
            continue
        if name.lower() in skip:
            continue
        result.append(path)
    return result


def find_child_folder(parent, wanted_name):
    """Locate a subfolder by name, case-insensitive."""
    target = wanted_name.lower()
    for name in os.listdir(parent):
        path = os.path.join(parent, name)
        if os.path.isdir(path) and name.lower() == target:
            return path
    return None


def largest_component(mask):
    """Keep only the largest connected component of a binary mask."""
    connected = sitk.ConnectedComponent(sitk.Cast(mask, sitk.sitkUInt8))
    relabeled = sitk.RelabelComponent(connected)
    return sitk.Cast(relabeled == 1, sitk.sitkUInt8)


# ----------------------------------------------------------------------------
# site detection and organ mask utilities
# ----------------------------------------------------------------------------
def detect_patient_site(folder_path, patient_id):
    """Auto-detect tumor site from patient ID (primary) and folder filenames (fallback).

    Primary rule: patient ID contains 'liver' -> liver; contains 'prostate' -> prostate.
    Fallback: scan filenames in the fraction folder if ID match fails.
    """
    low_id = patient_id.lower()

    # primary: match directly from patient ID
    if 'liver' in low_id:
        return 'liver'
    if 'prostate' in low_id:
        return 'prostate'

    # fallback: scan filenames in the fraction folder
    if os.path.isdir(folder_path):
        for name in os.listdir(folder_path):
            low_name = name.lower()
            if 'liver' in low_name:
                return 'liver'
            if 'prostate' in low_name:
                return 'prostate'

    return 'unknown'




def get_organ_keywords(site, cfg):
    """Return the organ keyword list for a detected site."""
    if site == 'prostate':
        return cfg.organ_keywords_prostate
    if site == 'liver':
        return cfg.organ_keywords_liver
    return ()


def find_organ_masks(folder, organ_keywords):
    """Locate organ mask volumes stored next to the MR image.

    Matches files by organ keywords only; no fraction ID restriction.
    """
    found = {}
    for organ in organ_keywords:
        for path in list_image_files(folder):
            low = os.path.basename(path).lower()
            if organ in low:
                found[organ] = path
                break
    return found


def same_physical_geometry(image_a, image_b, tolerance=1e-6):
    """Compare size together with spacing, origin and direction.

    Equal array dimensions alone do not guarantee alignment: stale contour
    exports can share the same voxel grid while carrying a different origin or
    direction cosine matrix, which would otherwise feed a spatially wrong mask
    into the registration.
    """
    if image_a.GetSize() != image_b.GetSize():
        return False
    if not np.allclose(image_a.GetSpacing(), image_b.GetSpacing(),
                       atol=tolerance, rtol=0.0):
        return False
    if not np.allclose(image_a.GetOrigin(), image_b.GetOrigin(),
                       atol=tolerance, rtol=0.0):
        return False
    if not np.allclose(image_a.GetDirection(), image_b.GetDirection(),
                       atol=tolerance, rtol=0.0):
        return False
    return True


def build_organ_union_mask(mr_image, folder, organ_keywords):
    """Build a union mask of target and OAR structures on the MR grid.

    Masks with mismatched grid dimensions are resampled to the MR grid using
    nearest-neighbor interpolation. Returns (union_mask, number_of_organs_used).
    """
    paths = find_organ_masks(folder, organ_keywords)
    if not paths:
        return None, 0

    union = None
    used = 0
    for organ, path in sorted(paths.items()):
        try:
            mask_image = read_image(path)
        except Exception as exc:
            print('    [INFO] %s mask unreadable (%s)' % (organ, exc))
            continue

        # resample onto the MR grid whenever the physical geometry differs,
        # even if the array dimensions happen to be identical
        if not same_physical_geometry(mask_image, mr_image):
            mask_image = sitk.Resample(
                mask_image, mr_image, sitk.Transform(), sitk.sitkNearestNeighbor)

        binary = sitk.Cast(mask_image > 0, sitk.sitkUInt8)
        union = binary if union is None else sitk.Or(union, binary)
        used += 1

    return union, used
# ----------------------------------------------------------------------------
# density table  (HU -> relative electron density)
# ----------------------------------------------------------------------------
def load_density_table(path, hu_col=1, ed_col=2, verbose=True):
    """Read a piecewise-linear HU to rED calibration table from a plain text file.

    Supported separators: comma, space, tab, semicolon.
    Lines starting with #, % or // are treated as comments.
    """
    if not os.path.isfile(path):
        raise IOError('density table not found: %s' % path)

    hu_values = []
    ed_values = []
    skipped = 0

    with open(path, 'r', encoding='utf-8-sig', errors='ignore') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith('#') or line.startswith('%') or line.startswith('//'):
                continue
            tokens = [t for t in re.split(r'[,\s;]+', line) if t]
            if len(tokens) < max(hu_col, ed_col):
                skipped += 1
                continue
            try:
                hu = float(tokens[hu_col - 1])
                ed = float(tokens[ed_col - 1])
            except ValueError:
                skipped += 1
                continue
            hu_values.append(hu)
            ed_values.append(ed)

    if len(hu_values) < 2:
        raise ValueError('density table %s needs at least two HU/rED pairs '
                         '(parsed %d valid rows)' % (path, len(hu_values)))

    # sort by HU and remove duplicate control points
    pairs = sorted(zip(hu_values, ed_values), key=lambda pair: pair[0])
    hu_points = []
    ed_points = []
    for hu, ed in pairs:
        if hu_points and abs(hu - hu_points[-1]) < 1e-9:
            ed_points[-1] = ed
            continue
        hu_points.append(hu)
        ed_points.append(ed)

    if len(hu_points) < 2:
        raise ValueError('density table %s collapsed to a single distinct HU value' % path)

    hu_arr = np.asarray(hu_points, dtype=np.float32)
    ed_arr = np.asarray(ed_points, dtype=np.float32)

    if verbose:
        print('Density table: %s' % path)
        print('  %d control points, HU range [%.1f, %.1f] to rED range [%.3f, %.3f]'
              % (len(hu_arr), hu_arr.min(), hu_arr.max(), ed_arr.min(), ed_arr.max()))
        if skipped:
            print('  %d non-numeric line(s) ignored' % skipped)
    return hu_arr, ed_arr


def hu_to_ed(hu_array, table_hu, table_ed):
    """Piecewise-linear HU to rED conversion, clamped to the table range."""
    return np.interp(hu_array.astype(np.float32), table_hu, table_ed).astype(np.float32)


# ----------------------------------------------------------------------------
# image IO and body mask utilities
# ----------------------------------------------------------------------------
def read_image(path):
    """Read and validate a 3D SimpleITK image volume."""
    image = sitk.ReadImage(path)
    if image.GetDimension() != 3:
        raise ValueError('expected 3D volume, got dimension %d: %s'
                         % (image.GetDimension(), path))
    return image


def build_ed_image(ct_image, table_hu, table_ed, hu_slope, hu_intercept):
    """Convert planning CT (HU) to relative electron density map on the native CT grid."""
    hu = sitk.GetArrayFromImage(ct_image).astype(np.float32)
    if hu_slope != 1.0 or hu_intercept != 0.0:
        hu = hu * np.float32(hu_slope) + np.float32(hu_intercept)

    ed = hu_to_ed(hu, table_hu, table_ed)

    ed_image = sitk.GetImageFromArray(ed.astype(np.float32))
    ed_image.CopyInformation(ct_image)
    return ed_image, hu, ed


def build_ct_body_mask(ct_image, hu_slope, hu_intercept):
    """Generate patient body mask from CT using HU thresholding + morphological cleaning."""
    hu = sitk.GetArrayFromImage(ct_image).astype(np.float32)
    if hu_slope != 1.0 or hu_intercept != 0.0:
        hu = hu * np.float32(hu_slope) + np.float32(hu_intercept)

    mask = sitk.GetImageFromArray((hu > CT_BODY_HU).astype(np.uint8))
    mask.CopyInformation(ct_image)
    mask = sitk.BinaryMorphologicalClosing(mask, [3, 3, 3])
    mask = largest_component(mask)
    mask = sitk.BinaryFillhole(mask)
    return mask


def build_mr_body_mask(mr_image):
    """Generate patient body mask from MR using Otsu thresholding + morphological cleaning."""
    smoothed = sitk.SmoothingRecursiveGaussian(mr_image, 1.0)
    mask = sitk.OtsuThreshold(smoothed, 0, 1, 128)
    mask = sitk.BinaryMorphologicalClosing(mask, [5, 5, 5])
    mask = largest_component(mask)
    mask = sitk.BinaryFillhole(mask)
    return mask


def _mask_is_usable(mask, label):
    """Reject masks that cover almost nothing or almost the entire FOV."""
    if mask is None:
        return False
    fraction = float(sitk.GetArrayViewFromImage(mask).mean())
    if fraction < 0.02 or fraction > 0.98:
        print('    [WARN] %s body mask covers %.1f%% of FOV, ignored'
              % (label, fraction * 100.0))
        return False
    return True
# ----------------------------------------------------------------------------
# ANTs registration functions (matches RegistrationScript.py interface)
# ----------------------------------------------------------------------------
def _write_temp_image(image, tag):
    """Write a SimpleITK image to a temporary MHD file for ANTs reading."""
    path = os.path.join(tempfile.mkdtemp(prefix='ed_ants_'), '%s.mhd' % tag)
    sitk.WriteImage(image, path)
    return path


def perform_rigid_registration(fixed_image, moving_image,mask,movingmask):
    """Perform rigid registration (translation + rotation)"""
    rigid_registration = ants.registration(
        fixed=fixed_image,
        moving=moving_image,
        type_of_transform='Rigid',
        verbose=False,
        mask=mask,
        moving_mask=movingmask,
        mask_all_stages=True
    )
    return rigid_registration


def perform_deformable_registration(fixed_image, moving_image, mask, movingmask, initial_transform=None):
    """Perform deformable registration with optional initial rigid transform.
    
    Uses ANTs native initial_transform support to avoid double interpolation;
    rigid + deformable transforms are applied in one single resampling step.
    """
    tx_list = initial_transform['fwdtransforms'] if initial_transform else None

    deformable_registration = ants.registration(
        fixed=fixed_image,
        moving=moving_image,
        type_of_transform="SyNAggro",
        reg_iterations=(100, 50, 0),
        mask=mask,
        moving_mask=movingmask,
        mask_all_stages=True,
        syn_metric='mi',
        flow_sigma=0.5,
        grad_step=2,
        initial_transform=tx_list
    )
    return deformable_registration



def apply_transform_to_ed(ed_ct_image, mr_image, mr_path, transform_paths):
    """Apply the full transform chain to the ED map and return a SimpleITK image.

    The ED map undergoes only one interpolation step even with rigid + deformable
    stages, preserving density value accuracy.
    """
    ed_path = _write_temp_image(ed_ct_image, 'ed_ct')
    fixed = ants.image_read(mr_path)
    moving = ants.image_read(ed_path)

    warped = ants.apply_transforms(
        fixed=fixed,
        moving=moving,
        transformlist=transform_paths,
        interpolator='linear'
    )

 
    return warped





# ----------------------------------------------------------------------------
# registration dispatch: ED on CT grid -> ED on MR grid
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# registration dispatch: ED on CT grid -> ED on MR grid
# ----------------------------------------------------------------------------
def resample_ed(ed_image, reference_image, transform=None):
    """Resample the ED map onto the reference grid with an optional transform."""
    if transform is None:
        transform = sitk.Transform(3, sitk.sitkIdentity)
    return sitk.Resample(sitk.Cast(ed_image, sitk.sitkFloat32), reference_image,
                         transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)

def align_ed_to_mr(ed_ct_image, ct_image, mr_image, mr_path, fraction_id, cfg,
                   ct_mask=None, mr_mask=None, patient_id=None):
    fraction_dir = os.path.dirname(mr_path)
    patient_dir = os.path.dirname(fraction_dir)
    offline_dir = find_child_folder(patient_dir, cfg.offline_dir_name)
    driver_image = ed_ct_image if cfg.driver == 'ed' else ct_image

    # identity mode: direct resampling with no registration
    if cfg.align == 'identity':
        return resample_ed(ed_ct_image, mr_image), {
            'backend': 'identity', 'metric': float('nan'), 'stages': 'identity'}

    # ==================== mask preparation ====================
    rigid_fixed_mask = None
    deform_fixed_mask = None
    rigid_moving_mask = None
    deform_moving_mask = None

    if cfg.use_organ_mask and cfg.organ_mask_stage in ('rigid', 'both'):
        site = detect_patient_site(fraction_dir, patient_id)
        organ_keys = get_organ_keywords(site, cfg)
        organ_mask, used = build_organ_union_mask(mr_image, fraction_dir, organ_keys)
        if organ_mask is not None and used > 0:
            rigid_fixed_mask = organ_mask
            print('    MR organ mask for rigid stage: %d structures (%s site)' % (used, site))

    if cfg.deformable and cfg.use_organ_mask and cfg.organ_mask_stage in ('deformable', 'both'):
        site = detect_patient_site(fraction_dir, patient_id)
        organ_keys = get_organ_keywords(site, cfg)
        organ_mask, used = build_organ_union_mask(mr_image, fraction_dir, organ_keys)
        if organ_mask is not None and used > 0:
            deform_fixed_mask = organ_mask
            print('    MR organ mask for deformable stage: %d structures (%s site)' % (used, site))

    if cfg.use_organ_mask and offline_dir is not None:
        site = detect_patient_site(offline_dir, patient_id)
        organ_keys = get_organ_keywords(site, cfg)
        ct_organ_mask, used = build_organ_union_mask(ct_image, offline_dir, organ_keys)
        if ct_organ_mask is not None and used > 0:
            if cfg.organ_mask_stage in ('rigid', 'both'):
                rigid_moving_mask = ct_organ_mask
            if cfg.deformable and cfg.organ_mask_stage in ('deformable', 'both'):
                deform_moving_mask = ct_organ_mask
            print('    CT organ mask: %d structures (%s site)' % (used, site))

    # ==================== convert to ANTs format ====================
    driver_path = _write_temp_image(driver_image, 'driver_ct')
    fixed_ants = ants.image_read(mr_path)
    moving_ants = ants.image_read(driver_path)

    def _mask_to_ants(mask_sitk, tag):
        if mask_sitk is None:
            return None
        tmp_path = _write_temp_image(mask_sitk, tag)
        return ants.image_read(tmp_path)

    rigid_fixed_ants = _mask_to_ants(rigid_fixed_mask, 'rigid_mask_fixed')
    rigid_moving_ants = _mask_to_ants(rigid_moving_mask, 'rigid_mask_moving')
    deform_fixed_ants = _mask_to_ants(deform_fixed_mask, 'deform_mask_fixed')
    deform_moving_ants = _mask_to_ants(deform_moving_mask, 'deform_mask_moving')

    # ==================== step 1: rigid registration ====================
    rigid_result = perform_rigid_registration(
        fixed_image=fixed_ants,
        moving_image=moving_ants,
        mask=rigid_fixed_ants,
        movingmask=rigid_moving_ants
    )
    transform_paths = list(rigid_result['fwdtransforms'])
    info = {'backend': 'ants', 'stages': 'rigid'}

    # ==================== step 2: deformable registration ====================
    if cfg.deformable:
        deform_result = perform_deformable_registration(
            fixed_image=fixed_ants,
            moving_image=moving_ants,
            mask=deform_fixed_ants,
            movingmask=deform_moving_ants,
            initial_transform=rigid_result
        )
        transform_paths = list(deform_result['fwdtransforms'])
        info['stages'] = 'rigid+syn'

    # ==================== get final ED on MR grid (ANTS image) ====================
    if cfg.driver == 'ed':
     
        warped_ed_ants = deform_result['warpedmovout'] if cfg.deformable else rigid_result['warpedmovout']
    else:
        
        ed_ct_path = _write_temp_image(ed_ct_image, 'ed_ct')
        ed_ants = ants.image_read(ed_ct_path)
        warped_ed_ants = ants.apply_transforms(
            fixed=fixed_ants,
            moving=ed_ants,
            transformlist=transform_paths,
            interpolator='linear'
        )

   
    temp_dir = tempfile.mkdtemp(prefix='ed_on_mr_')
    temp_mhd_path = os.path.join(temp_dir, 'ED_on_MR_temp.mhd')
    ants.image_write(warped_ed_ants, temp_mhd_path)
    
 
    ed_on_mr = sitk.ReadImage(temp_mhd_path)


    # ==================== save transforms ====================
    if cfg.save_transforms:
        kept = []
        keep_dir = tempfile.mkdtemp(prefix='ed_tx_')
        for path in transform_paths:
            target = os.path.join(keep_dir, os.path.basename(path))
            shutil.copy(path, target)
            kept.append(target)
        info['kept_paths'] = kept

    mask_label = 'organ' if (deform_fixed_mask is not None or rigid_fixed_mask is not None) else 'none'
    info['mask'] = mask_label
    return ed_on_mr, info





# ----------------------------------------------------------------------------
# output helpers / manifest row utilities
# ----------------------------------------------------------------------------
def make_row(patient_id='', fraction_id='', ct_path='', ed_ct_path='', mr_path='',
             ed_mr_path='', backend='', metric='', hu_min='', hu_max='',
             ed_mean='', ed_min='', status=''):
    """Build one CSV manifest row."""
    return [patient_id, fraction_id, ct_path, ed_ct_path, mr_path, ed_mr_path,
            backend, metric, hu_min, hu_max, ed_mean, ed_min, status]


def _fmt_tuple(values):
    return '(' + ', '.join('%.2f' % v for v in values) + ')'


def _fmt_float(value):
    if value is None:
        return ''
    try:
        if np.isnan(value):
            return ''
    except TypeError:
        return ''
    return '%.3f' % value


def _ed_stats(ed_image):
    """Return min, max, mean of the ED volume."""
    array = sitk.GetArrayViewFromImage(ed_image)
    return float(array.min()), float(array.max()), float(array.mean())


def save_ed(image, path):
    """Save ED map to disk, creating parent folders as needed."""
    ensure_dir(os.path.dirname(path))
    sitk.WriteImage(image, path)


def save_transform(transform, path):
    """Save a SimpleITK transform file."""
    if transform is None:
        return
    ensure_dir(os.path.dirname(path))
    sitk.WriteTransform(transform, path)


def _save_registration_transforms(info, transform_dir, tag, cfg):
    """Save the full transform chain to disk for audit.

    ANTs backend: one file per transform, ordered by application stage.
    """
    if not cfg.save_transforms or cfg.align == 'identity':
        return

    for index, source in enumerate(info.get('kept_paths') or info.get('transform_paths') or []):
        ext = os.path.splitext(source)[1] or '.nii.gz'
        ensure_dir(transform_dir)
        target = os.path.join(transform_dir, '%s_tx%d%s' % (tag, index, ext))
        shutil.copy(source, target)
# ----------------------------------------------------------------------------
# per-patient processing
# ----------------------------------------------------------------------------
def process_patient(patient_dir, cfg, table_hu, table_ed, rows):
    """Process one patient: CT -> ED conversion + CT-to-MR registration + ED warping."""
    patient_id = os.path.basename(patient_dir)
    offline_dir = find_child_folder(patient_dir, cfg.offline_dir_name)
    if offline_dir is None:
        print('  [SKIP] %s: no "%s" folder' % (patient_id, cfg.offline_dir_name))
        rows.append(make_row(patient_id=patient_id, status='skipped: no offline folder'))
        return

    ct_path, ct_note = pick_primary_image(offline_dir, CT_KEYWORDS, AUX_KEYWORDS, 'CT')
    if ct_path is None:
        print('  [SKIP] %s: %s' % (patient_id, ct_note))
        rows.append(make_row(patient_id=patient_id, status='skipped: ' + ct_note))
        return
    print('  CT  : %s (%s)' % (os.path.basename(ct_path), ct_note))

    ed_ct_path = os.path.join(cfg.out, patient_id, 'ED_CT',
                              'ED_%s_offline.mhd' % patient_id)
    ct_image = read_image(ct_path)

    if cfg.skip_existing and os.path.isfile(ed_ct_path):
        print('  [SKIP] ED in CT grid already exists: %s' % ed_ct_path)
        ed_ct_image = read_image(ed_ct_path)
        hu_min = hu_max = ed_mean_ct = float('nan')
    else:
        ed_ct_image, hu, ed = build_ed_image(ct_image, table_hu, table_ed,
                                             cfg.hu_slope, cfg.hu_intercept)
        hu_min, hu_max = float(hu.min()), float(hu.max())
        ed_min_ct, ed_max_ct, ed_mean_ct = float(ed.min()), float(ed.max()), float(ed.mean())

        print('    CT  HU range [%.1f, %.1f]  spacing %s  size %s'
              % (hu_min, hu_max, _fmt_tuple(ct_image.GetSpacing()), ct_image.GetSize()))
        print('    ED  range [%.3f, %.3f] mean %.3f  (%d voxels)'
              % (ed_min_ct, ed_max_ct, ed_mean_ct, ed.size))

        if hu_min >= 0 and hu_max > 1000 and cfg.hu_slope == 1.0:
            print('    [WARN] non-negative HU with large max suggests raw CT values; '
                  'check HU_SLOPE / HU_INTERCEPT in configuration')
        if ed_max_ct <= 0:
            print('    [WARN] ED map is all zero, check density table / HU scaling')

        save_ed(ed_ct_image, ed_ct_path)
        print('    saved ED (CT grid): %s' % ed_ct_path)

    if cfg.no_mr_grid:
        rows.append(make_row(patient_id=patient_id, ct_path=ct_path,
                             ed_ct_path=ed_ct_path, hu_min=_fmt_float(hu_min),
                             hu_max=_fmt_float(hu_max), ed_mean=_fmt_float(ed_mean_ct),
                             status='ok: ED in CT grid only'))
        return

    fraction_dirs = list_subdirs(patient_dir, skip_names=(cfg.offline_dir_name,
                                                         'recondvf', 'registration'))
    if not fraction_dirs:
        print('    [WARN] no fraction folders with MR found under %s' % patient_id)
        rows.append(make_row(patient_id=patient_id, ct_path=ct_path,
                             ed_ct_path=ed_ct_path, hu_min=_fmt_float(hu_min),
                             hu_max=_fmt_float(hu_max), ed_mean=_fmt_float(ed_mean_ct),
                             status='ok: no fraction folders'))
        return

    # CT body mask (computed once per patient, used as moving mask)
    ct_mask = None
    if cfg.use_body_mask and cfg.align != 'identity':
        try:
            ct_mask = build_ct_body_mask(ct_image, cfg.hu_slope, cfg.hu_intercept)
            if not _mask_is_usable(ct_mask, 'CT'):
                ct_mask = None
            else:
                print('    CT body mask: %.1f%% of FOV'
                      % (100.0 * float(sitk.GetArrayViewFromImage(ct_mask).mean())))
        except Exception as exc:
            print('    [INFO] CT body mask failed (%s), using full FOV metric' % exc)
            ct_mask = None

    # reference-target mode: register CT once to the reference MR
    reference_ed = None
    reference_info = None
    reference_id = None
    if cfg.align != 'identity' and cfg.target == 'reference':
        ids = [os.path.basename(d) for d in fraction_dirs]
        reference_id = cfg.reference_fraction or ids[0]
        if reference_id not in ids:
            print('    [WARN] REFERENCE_FRACTION "%s" not found, using %s'
                  % (reference_id, ids[0]))
            reference_id = ids[0]

    for fraction_dir in fraction_dirs:
        fraction_id = os.path.basename(fraction_dir)

        # Offline augmentations are warped planning CT volumes on the CT grid,
        # not online MR fractions. Convert them directly HU -> rED and file them
        # under ED_CT, instead of registering them as if they were MR fractions.
        if fraction_id.lower().startswith(cfg.offline_dir_name.lower()):
            aug_ct_path, aug_note = pick_primary_image(
                fraction_dir, CT_KEYWORDS, AUX_KEYWORDS, 'CT')
            if aug_ct_path is None:
                print('    [SKIP] %s/%s: %s' % (patient_id, fraction_id, aug_note))
                rows.append(make_row(patient_id=patient_id, fraction_id=fraction_id,
                                     status='skipped: ' + aug_note))
                continue
            aug_ed_path = os.path.join(
                cfg.out, patient_id, 'ED_CT',
                'ED_%s_%s.mhd' % (patient_id, fraction_id.lower()))
            if cfg.skip_existing and os.path.isfile(aug_ed_path):
                print('    [SKIP] augmented CT ED already exists: %s' % aug_ed_path)
                rows.append(make_row(
                    patient_id=patient_id, fraction_id=fraction_id,
                    ct_path=aug_ct_path, ed_ct_path=aug_ed_path,
                    status='ok (existing)'))
                continue
            aug_ct_image = read_image(aug_ct_path)
            aug_ed_image, _aug_hu, _aug_ed = build_ed_image(
                aug_ct_image, table_hu, table_ed, cfg.hu_slope, cfg.hu_intercept)
            save_ed(aug_ed_image, aug_ed_path)
            _a_min, _a_max, _a_mean = _ed_stats(aug_ed_image)
            print('    saved augmented ED (CT grid): %s  mean %.4f'
                  % (aug_ed_path, _a_mean))
            rows.append(make_row(
                patient_id=patient_id, fraction_id=fraction_id,
                ct_path=aug_ct_path, ed_ct_path=aug_ed_path,
                ed_mean=_fmt_float(_a_mean), ed_min=_fmt_float(_a_min),
                status='ok: augmented CT ED'))
            continue

        mr_path, mr_note = find_fraction_mr(fraction_dir, patient_id, fraction_id)
        if mr_path is None:
            print('    [SKIP] %s/%s: %s' % (patient_id, fraction_id, mr_note))
            rows.append(make_row(patient_id=patient_id, fraction_id=fraction_id,
                                 ct_path=ct_path, ed_ct_path=ed_ct_path,
                                 ed_mean=_fmt_float(ed_mean_ct),
                                 status='skipped: ' + mr_note))
            continue
        print('    MR  : %s/%s -> %s (%s)'
              % (patient_id, fraction_id, os.path.basename(mr_path), mr_note))

        try:
            mr_image = read_image(mr_path)
        except Exception as exc:
            print('    [SKIP] unreadable MR: %s' % exc)
            rows.append(make_row(patient_id=patient_id, fraction_id=fraction_id,
                                 mr_path=mr_path, status='skipped: unreadable MR'))
            continue

        ed_mr_path = os.path.join(cfg.out, patient_id, 'ED_on_MR',
                                  'ED_%s_%s.mhd' % (patient_id, fraction_id))
        if cfg.skip_existing and os.path.isfile(ed_mr_path):
            print('    [SKIP] ED on MR grid already exists: %s' % ed_mr_path)
            rows.append(make_row(patient_id=patient_id, fraction_id=fraction_id,
                                 ct_path=ct_path, ed_ct_path=ed_ct_path,
                                 mr_path=mr_path, ed_mr_path=ed_mr_path,
                                 backend='existing', metric='existing',
                                 status='ok (existing)'))
            continue

        # MR body mask (used only if USE_BODY_MASK is on)
        mr_mask = None
        if cfg.use_body_mask and cfg.align != 'identity':
            try:
                mr_mask = build_mr_body_mask(mr_image)
                if not _mask_is_usable(mr_mask, 'MR'):
                    mr_mask = None
            except Exception as exc:
                print('    [INFO] MR body mask failed (%s), using full FOV' % exc)
                mr_mask = None

        try:
            if cfg.align == 'identity' or cfg.target == 'each_fraction':
                ed_mr_image, info = align_ed_to_mr(
                    ed_ct_image, ct_image, mr_image, mr_path, fraction_id, cfg,
                    ct_mask=ct_mask, mr_mask=mr_mask, patient_id=patient_id)
            else:
                # reference-target mode
                if reference_ed is None:
                    reference_dir = [d for d in fraction_dirs
                                     if os.path.basename(d) == reference_id][0]
                    ref_mr_path, _ = find_fraction_mr(reference_dir, patient_id, reference_id)
                    ref_mr_image = read_image(ref_mr_path)
                    ref_mr_mask = None
                    if cfg.use_body_mask:
                        try:
                            ref_mr_mask = build_mr_body_mask(ref_mr_image)
                            if not _mask_is_usable(ref_mr_mask, 'reference MR'):
                                ref_mr_mask = None
                        except Exception:
                            ref_mr_mask = None

                    reference_ed, reference_info = align_ed_to_mr(
                        ed_ct_image, ct_image, ref_mr_image,
                        ref_mr_path, reference_id, cfg,
                        ct_mask=ct_mask, mr_mask=ref_mr_mask,
                        patient_id=patient_id)
                    _save_registration_transforms(
                        reference_info, os.path.join(cfg.out, patient_id, 'transforms'),
                        'CT_to_refMR_%s' % reference_id, cfg)

                if fraction_id == reference_id:
                    ed_mr_image, info = reference_ed, reference_info
                else:
                    # rigid transfer from reference MR to fraction MR
                    ref_to_frac, metric, stop = perform_rigid_registration(
                        mr_image, ref_mr_image,
                        align_type='Affine' if cfg.align == 'affine' else 'Rigid')
                    ed_mr_image = resample_ed(reference_ed, mr_image, ref_to_frac)
                    info = {'backend': 'ants', 'metric': float(metric),
                            'stages': 'rigid transfer from reference MR',
                            'transform': ref_to_frac, 'mask': 'none'}
                    if cfg.save_transforms:
                        save_transform(ref_to_frac, os.path.join(
                            cfg.out, patient_id, 'transforms',
                            'rigid_refMR_to_%s.txt' % fraction_id))

            # save per-fraction transform files
            if cfg.target == 'each_fraction':
                _save_registration_transforms(
                    info, os.path.join(cfg.out, patient_id, 'transforms'),
                    'CT_to_%s' % fraction_id, cfg)

        except Exception as exc:
            print('    [SKIP] registration failed: %s' % str(exc)[:120])
            rows.append(make_row(patient_id=patient_id, fraction_id=fraction_id,
                                 mr_path=mr_path, status='skipped: ' + str(exc)[:90]))
            continue

        ed_min, ed_max, ed_mean_mr = _ed_stats(ed_mr_image)
        metric = info.get('metric', float('nan'))
        print('    %-15s metric %-12s mask %-9s | ED [%.3f, %.3f] mean %.3f'
              % (info.get('stages', '').upper(),
                 ('%.5f' % metric) if not np.isnan(metric) else 'n/a',
                 info.get('mask', 'none'), ed_min, ed_max, ed_mean_mr))

        save_ed(ed_mr_image, ed_mr_path)
        print('    saved ED (MR grid): %s' % ed_mr_path)

        rows.append(make_row(
            patient_id=patient_id, fraction_id=fraction_id, ct_path=ct_path,
            ed_ct_path=ed_ct_path, mr_path=mr_path, ed_mr_path=ed_mr_path,
            backend='%s|%s' % (info.get('backend', '').upper(), info.get('stages', '')),
            metric=('%.5f' % metric) if not np.isnan(metric) else '',
            hu_min=_fmt_float(hu_min), hu_max=_fmt_float(hu_max),
            ed_mean=_fmt_float(ed_mean_mr), ed_min=_fmt_float(ed_min), status='ok'))


def _report_patient(patient_rows, patient_id):
    """Print one summary line per patient: how many fractions got valid ED maps."""
    if not patient_rows:
        return
    fraction_rows = [row for row in patient_rows if row[1]]
    done = sum(1 for row in fraction_rows if str(row[-1]).startswith('ok'))
    print('  -> %s: %d fraction(s), %d ED map(s) on MR grid'
          % (patient_id, len(fraction_rows), done))
    for row in fraction_rows:
        if not str(row[-1]).startswith('ok'):
            print('     [%s] %s' % (row[1], row[-1]))


# ----------------------------------------------------------------------------
# structure inspection (scan-only mode)
# ----------------------------------------------------------------------------
def scan_only(cfg):
    """Print discovered patient / CT / MR pairing without processing."""
    patient_dirs = list_subdirs(cfg.root)
    print('%d patient folder(s) under %s' % (len(patient_dirs), cfg.root))
    for patient_dir in patient_dirs:
        offline_dir = find_child_folder(patient_dir, cfg.offline_dir_name)
        ct_path, note = (pick_primary_image(offline_dir, CT_KEYWORDS, AUX_KEYWORDS, 'CT')
                         if offline_dir else (None, 'no offline folder'))
        fractions = list_subdirs(patient_dir, skip_names=(cfg.offline_dir_name,
                                                          'recondvf', 'registration'))
        print('- %s' % os.path.basename(patient_dir))
        print('    CT : %s  (%s)'
              % (os.path.basename(ct_path) if ct_path else 'MISSING', note))
        for fraction_dir in fractions:
            mr_path, mr_note = find_fraction_mr(fraction_dir,
                                                os.path.basename(patient_dir),
                                                os.path.basename(fraction_dir))
            print('    %-12s -> %s  (%s)'
                  % (os.path.basename(fraction_dir),
                     os.path.basename(mr_path) if mr_path else 'MISSING', mr_note))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    cfg = Config()
    cfg.describe()

    if not os.path.isdir(cfg.root):
        print('[ERROR] DATA_ROOT does not exist: %s' % cfg.root)
        return 2

    if cfg.scan_only:
        scan_only(cfg)
        return 0

    table_hu, table_ed = load_density_table(cfg.density_table,
                                            hu_col=cfg.hu_col,
                                            ed_col=cfg.ed_col)

    patient_dirs = list_subdirs(cfg.root)
    if not patient_dirs:
        print('[ERROR] no patient folders under %s' % cfg.root)
        return 2
    if cfg.max_patients > 0:
        patient_dirs = patient_dirs[:cfg.max_patients]

    ensure_dir(cfg.out)
    rows = []
    start = time.time()

    for patient_dir in tqdm(patient_dirs, desc='Patients'):
        print('[%s]' % os.path.basename(patient_dir))
        first_row = len(rows)
        try:
            process_patient(patient_dir, cfg, table_hu, table_ed, rows)
        except Exception as exc:
            print('  [FAIL] %s: %s' % (os.path.basename(patient_dir), str(exc)[:120]))
            rows.append(make_row(patient_id=os.path.basename(patient_dir),
                                 status='failed: ' + str(exc)[:120]))
        _report_patient(rows[first_row:], os.path.basename(patient_dir))

    manifest_path = os.path.join(cfg.out, 'ed_manifest.csv')
    with open(manifest_path, 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'fraction_id', 'ct_path', 'ed_ct_path',
                         'mr_path', 'ed_mr_path', 'registration_backend',
                         'registration_metric', 'hu_min', 'hu_max',
                         'ed_mean_on_mr', 'ed_min_on_mr', 'status'])
        writer.writerows(rows)

    ok = sum(1 for row in rows if str(row[-1]).startswith('ok'))
    fractions = [row for row in rows if row[1]]
    print('\nDone in %.1f s' % (time.time() - start))
    print('  patients          : %d' % len(patient_dirs))
    print('  fractions         : %d  (ED on MR grid: %d)' % (len(fractions), ok))
    print('  manifest          : %s' % manifest_path)
    print('  ED in CT grid     : %s' % os.path.join(cfg.out, '<patient>', 'ED_CT'))
    if not cfg.no_mr_grid:
        print('  ED on MR grid     : %s' % os.path.join(cfg.out, '<patient>', 'ED_on_MR'))
    if cfg.save_transforms and cfg.align != 'identity':
        print('  transform files   : %s' % os.path.join(cfg.out, '<patient>', 'transforms'))
    return 0


if __name__ == '__main__':
    sys.exit(main())

