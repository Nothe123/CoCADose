"""Generate both RACOT triplets and application-time pairs for CoCADose.

This single self-contained script produces the two sample organisations used in
the project, each with its own source data root and output folder; the two
source roots may point to the same directory.

Triplets (Section 2.5, latest definition)
-----------------------------------------
For every anchor fraction, the two input samples are taken from the two
fractions nearest in time to the anchor (in both temporal directions). Within
each of these two fractions, the segment at the identical gantry angle whose
aperture is most similar to the anchor segment is selected, using the aperture
similarity of Eq. (1) in Section 2.3. A triplet therefore holds one anchor and
two input samples: {Sample_ref, Sample_input1, Sample_input2}.

Pairs (application logic, Section 2.3.2)
----------------------------------------
Each online fraction is the current sample and its reference is the previous
adaptive fraction, or the offline plan for fraction 1. Within the reference
fraction, the same-gantry segment with the highest Eq. (1) aperture similarity
is selected. A pair therefore holds one reference and one current sample.

Every sample materialises the dual-modal inputs (electron density and segment
maps) and a dose image. ED and Seg are hard-linked on the same volume and copied
across volumes; the coarse uint16 dose is decoded to a 0..1 relative dose and
physically resampled onto the shared ED / Seg grid.

All paths and switches live in the CONFIGURATION block below; there are no
command line arguments.
"""

from __future__ import print_function

import csv
import json
import os
import re
import shutil

import numpy as np
import SimpleITK as sitk

import GenerateSegmap as gs


# ============================================================================
# CONFIGURATION  --  edit here, no command line arguments
# ============================================================================
# Independent source data roots for triplets and pairs. They may be identical.
TRIPLET_DATA_ROOT = r"D:\Dose\Data"
PAIR_DATA_ROOT = r"D:\Dose\Data"

# Shared upstream artefact roots.
ED_ROOT = r"D:\Dose\EDOutput"
SEG_ROOT = r"D:\Dose\SegOutput_compressed"

# Separate output folders.
TRIPLET_OUTPUT_ROOT = r"D:\Dose\SampleOutput\triplets"
PAIR_OUTPUT_ROOT = r"D:\Dose\SampleOutput\pairs"

# Which organisations to generate.
GENERATE_TRIPLETS = True
GENERATE_PAIRS = True

# Fraction naming conventions.
OFFLINE_FRACTION = "Offline"

# Uniform in-sample file names.
ED_BASENAME = "ED"
SEG_BASENAME = "Seg"
DOSE_BASENAME = "dose"

# Source file-name templates.
SEG_NAME_TEMPLATE = "Seg_beam{beam}_cp{cp:03d}.mhd"
DOSE_NAME_TEMPLATE = "Dose_{beam:02d}_{cp:02d}.mhd"

# uint16 dose: full scale encodes relative dose 1.0.
DOSE_MAX_INT = 65535.0
DOSE_INTERPOLATOR = sitk.sitkLinear

# Per-fraction caps: maximum units generated for each anchor fraction
# (triplet) or each current fraction (pair); 0 means generate every segment for
# every fraction. Each fraction is counted independently.
MAX_TRIPLETS = 2
MAX_PAIRS = 2
# ============================================================================


# ----------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------
def ensure_dir(path):
    """Create a directory if it does not already exist."""
    if not os.path.isdir(path):
        os.makedirs(path)


def same_volume(path_a, path_b):
    """Return True when two paths reside on the same drive/volume."""
    return os.path.splitdrive(os.path.abspath(path_a))[0].lower() == \
        os.path.splitdrive(os.path.abspath(path_b))[0].lower()


def _hard_link(src, dst):
    """Create a hard link, replacing an existing destination file."""
    if os.path.lexists(dst):
        os.remove(dst)
    os.link(src, dst)


def write_retargeted_header(src_mhd, dst_mhd, dst_raw_name):
    """Write a fresh header whose ElementDataFile points to dst_raw_name."""
    if os.path.lexists(dst_mhd):
        os.remove(dst_mhd)
    with open(src_mhd, "r") as src:
        lines = src.readlines()
    with open(dst_mhd, "w") as dst:
        for line in lines:
            if line.startswith("ElementDataFile"):
                dst.write("ElementDataFile = %s\n" % dst_raw_name)
            else:
                dst.write(line)


def require_valid_image(src_mhd):
    """Raise a clear error when an mhd or its raw file is missing/empty."""
    src_raw = src_mhd[:-4] + ".raw"
    if not os.path.isfile(src_mhd):
        raise FileNotFoundError("missing header: %s" % src_mhd)
    if not os.path.isfile(src_raw) or os.path.getsize(src_raw) == 0:
        raise FileNotFoundError("missing or empty raw: %s" % src_raw)


def materialise_linked(src_mhd, basename, dst_dir):
    """Hard-link an existing image on the same volume, copy otherwise."""
    require_valid_image(src_mhd)
    src_raw = src_mhd[:-4] + ".raw"
    dst_raw = os.path.join(dst_dir, basename + ".raw")
    dst_mhd = os.path.join(dst_dir, basename + ".mhd")

    method = "copy"
    if same_volume(src_mhd, dst_mhd):
        try:
            _hard_link(src_raw, dst_raw)
            method = "hardlink"
        except OSError:
            # exFAT and other non-NTFS volumes do not support hard links.
            if os.path.lexists(dst_raw):
                os.remove(dst_raw)
            shutil.copy2(src_raw, dst_raw)
    else:
        shutil.copy2(src_raw, dst_raw)
    write_retargeted_header(src_mhd, dst_mhd, basename + ".raw")
    return {"status": "real", "method": method, "source": src_mhd}


def _cfg():
    """Build a GenerateSegmap config sharing the upstream roots."""
    cfg = gs.Config()
    cfg.ed_root = ED_ROOT
    cfg.offline_dir_name = OFFLINE_FRACTION
    return cfg


# ----------------------------------------------------------------------------
# Plan / control-point geometry
# ----------------------------------------------------------------------------
def time_index(fraction):
    """Return the temporal index: Offline is 0, FxN is N."""
    if fraction == OFFLINE_FRACTION:
        return 0
    match = re.match(r"^[Ff]x(\d+)$", fraction)
    return int(match.group(1)) if match else 10 ** 6


def _load_beams(data_root, patient, fraction):
    """Load the RT plan beams of one fraction."""
    fraction_dir = os.path.join(data_root, patient, fraction)
    plan_path, _ = gs.find_rtplan_file(fraction_dir)
    return gs.load_rt_plan(plan_path)


def _find_beam_by_gantry(beams, gantry, tolerance):
    """Return the beam whose gantry matches within the tolerance."""
    for beam in beams:
        if abs(beam["control_points"][0]["gantry"] - gantry) <= tolerance:
            return beam
    return None


def _find_beam_by_number(beams, beam_number):
    """Return the beam with the given beam number."""
    return next((b for b in beams if b["beam_number"] == beam_number), None)


def nearest_fractions(anchor, fractions, count=2):
    """Return the count fractions nearest in time to the anchor.

    Temporal distance is the absolute difference of time indices; ties are
    broken by the earlier fraction so the ordering is deterministic.
    """
    anchor_time = time_index(anchor)
    candidates = [f for f in fractions if f != anchor]
    candidates.sort(key=lambda f: (abs(time_index(f) - anchor_time),
                                   time_index(f)))
    return candidates[:count]


def select_matching_cp(data_root, patient, source_fraction, anchor_beam,
                       anchor_cp, cfg):
    """Select the same-gantry CP in source_fraction most similar to the anchor.

    The source beam is matched by gantry angle; among its control points the
    one with the highest Eq. (1) aperture similarity to the anchor CP is
    returned. Returns None when no same-gantry beam exists.
    """
    beams = _load_beams(data_root, patient, source_fraction)
    gantry = anchor_beam["control_points"][0]["gantry"]
    source_beam = _find_beam_by_gantry(beams, gantry, cfg.gantry_tol)
    if source_beam is None:
        return None

    best = None
    for cp_index, source_cp in enumerate(source_beam["control_points"]):
        similarity = gs.aperture_similarity(source_cp, anchor_cp,
                                            source_beam, anchor_beam)
        if best is None or similarity > best["similarity"]:
            best = {"beam_number": source_beam["beam_number"],
                    "cp": cp_index, "similarity": similarity}
    return best


# ----------------------------------------------------------------------------
# Source path resolution
# ----------------------------------------------------------------------------
def ed_path(patient, fraction):
    """Return the NoAug electron-density path of a fraction."""
    return gs.ed_grid_for_version(patient, fraction, "", _cfg())


def seg_path(patient, fraction, beam, cp):
    """Return the rendered segment-map path."""
    return os.path.join(SEG_ROOT, patient, fraction,
                        SEG_NAME_TEMPLATE.format(beam=beam, cp=cp))


def dose_path(data_root, patient, fraction, beam, cp):
    """Return the exported dose path."""
    return os.path.join(data_root, patient, fraction,
                        DOSE_NAME_TEMPLATE.format(beam=beam, cp=cp))


def resample_dose(data_root, patient, fraction, beam, cp, reference_image):
    """Decode the uint16 dose and resample it onto the reference grid."""
    src_path = dose_path(data_root, patient, fraction, beam, cp)
    require_valid_image(src_path)
    source = sitk.ReadImage(src_path)
    # Scalar division promotes to float64; cast back to float32 explicitly.
    source_f = sitk.Cast(
        sitk.Cast(source, sitk.sitkFloat32) / DOSE_MAX_INT,
        sitk.sitkFloat32)
    resampled = sitk.Resample(
        source_f, reference_image, sitk.Transform(),
        DOSE_INTERPOLATOR, 0.0)
    return sitk.Cast(resampled, sitk.sitkFloat32), src_path


def write_dose_image(dose_image, dst_dir):
    """Write the resampled dose as an uncompressed MetaImage."""
    dst_mhd = os.path.join(dst_dir, DOSE_BASENAME + ".mhd")
    if os.path.lexists(dst_mhd):
        os.remove(dst_mhd)
    sitk.WriteImage(dose_image, dst_mhd, useCompression=False)
    return dst_mhd


def materialise_sample(dst_dir, data_root, patient, fraction, beam, cp,
                       reference_image):
    """Materialise the ED, Seg and resampled dose of one sample."""
    ensure_dir(dst_dir)
    records = {}
    records["ED"] = materialise_linked(
        ed_path(patient, fraction), ED_BASENAME, dst_dir)
    records["Seg"] = materialise_linked(
        seg_path(patient, fraction, beam, cp), SEG_BASENAME, dst_dir)

    dose_image, dose_source = resample_dose(
        data_root, patient, fraction, beam, cp, reference_image)
    dose_mhd = write_dose_image(dose_image, dst_dir)
    dose_array = sitk.GetArrayViewFromImage(dose_image)
    records["dose"] = {
        "status": "real",
        "method": "uint16 decode + physical resample",
        "source": dose_source,
        "output": dose_mhd,
        "min": float(dose_array.min()),
        "max": float(dose_array.max()),
        "mean": float(dose_array.mean()),
    }
    return records


# ----------------------------------------------------------------------------
# Triplet generation
# ----------------------------------------------------------------------------
def list_patients(data_root):
    """Enumerate patient folders under a data root."""
    if not os.path.isdir(data_root):
        return []
    return sorted(d for d in os.listdir(data_root)
                  if os.path.isdir(os.path.join(data_root, d)))


def build_triplet(data_root, patient, anchor, beam, cp, cfg):
    """Build one anchor-driven triplet layout, or None when incomplete."""
    anchor_beams = _load_beams(data_root, patient, anchor)
    anchor_beam = _find_beam_by_number(anchor_beams, beam)
    if anchor_beam is None or cp >= len(anchor_beam["control_points"]):
        return None
    anchor_cp = anchor_beam["control_points"][cp]

    fractions = gs.list_all_fractions(
        os.path.join(data_root, patient), cfg)
    input_fractions = nearest_fractions(anchor, fractions, 2)
    if len(input_fractions) < 2:
        return None

    inputs = []
    for fraction in input_fractions:
        match = select_matching_cp(data_root, patient, fraction,
                                   anchor_beam, anchor_cp, cfg)
        if match is None:
            return None
        inputs.append({"fraction": fraction, "match": match})

    return {"patient": patient, "anchor": anchor,
            "anchor_beam": beam, "anchor_cp": cp, "inputs": inputs}


def generate_triplet(data_root, patient, layout):
    """Materialise one three-sample triplet and return its manifest."""
    anchor = layout["anchor"]
    patient_number = "".join(ch for ch in patient if ch.isdigit()).zfill(2)
    name = "triplet_pat%s_b%dcp%03d_anchor%s" % (
        patient_number, layout["anchor_beam"], layout["anchor_cp"], anchor)
    triplet_dir = os.path.join(TRIPLET_OUTPUT_ROOT, patient, name)
    ensure_dir(triplet_dir)

    reference_image = sitk.ReadImage(
        ed_path(patient, anchor))

    samples = {}
    anchor_dir = os.path.join(triplet_dir, "ref_%s" % anchor)
    samples["reference"] = {
        "fraction": anchor,
        "folder": os.path.basename(anchor_dir),
        "files": materialise_sample(
            anchor_dir, data_root, patient, anchor,
            layout["anchor_beam"], layout["anchor_cp"], reference_image),
    }
    for index, item in enumerate(layout["inputs"], start=1):
        fraction = item["fraction"]
        match = item["match"]
        sample_dir = os.path.join(triplet_dir,
                                  "in%d_%s" % (index, fraction))
        samples["input%d" % index] = {
            "fraction": fraction,
            "folder": os.path.basename(sample_dir),
            "matched_cp": match,
            "files": materialise_sample(
                sample_dir, data_root, patient, fraction,
                match["beam_number"], match["cp"], reference_image),
        }

    manifest = {
        "triplet": name,
        "patient": patient,
        "anchor_fraction": anchor,
        "anchor_segment": {"beam": layout["anchor_beam"],
                           "cp": layout["anchor_cp"]},
        "input_fractions": [i["fraction"] for i in layout["inputs"]],
        "grid": {
            "size": list(reference_image.GetSize()),
            "spacing": list(reference_image.GetSpacing()),
            "origin": list(reference_image.GetOrigin()),
        },
        "samples": samples,
    }
    with open(os.path.join(triplet_dir, "triplet_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


# ----------------------------------------------------------------------------
# Pair generation
# ----------------------------------------------------------------------------
def reference_fraction(current, cfg):
    """Return the reference fraction for a current online fraction."""
    return gs.reference_fraction_for(current, cfg)


def build_pair(data_root, patient, current, beam, cp, cfg):
    """Build one application-time pair layout, or None when incomplete."""
    current_beams = _load_beams(data_root, patient, current)
    current_beam = _find_beam_by_number(current_beams, beam)
    if current_beam is None or cp >= len(current_beam["control_points"]):
        return None
    current_cp = current_beam["control_points"][cp]

    ref_fraction = reference_fraction(current, cfg)
    if ref_fraction is None:
        return None
    match = select_matching_cp(data_root, patient, ref_fraction,
                               current_beam, current_cp, cfg)
    if match is None:
        return None
    return {"patient": patient, "current": current,
            "current_beam": beam, "current_cp": cp,
            "reference": ref_fraction, "match": match}


def generate_pair(data_root, patient, layout):
    """Materialise one two-sample pair and return its manifest."""
    current = layout["current"]
    reference = layout["reference"]
    patient_number = "".join(ch for ch in patient if ch.isdigit()).zfill(2)
    name = "pair_pat%s_b%dcp%03d_%s" % (
        patient_number, layout["current_beam"], layout["current_cp"], current)
    pair_dir = os.path.join(PAIR_OUTPUT_ROOT, patient, name)
    ensure_dir(pair_dir)

    # The reference ED defines the shared fine grid.
    reference_image = sitk.ReadImage(ed_path(patient, reference))
    match = layout["match"]

    samples = {}
    ref_dir = os.path.join(pair_dir, "ref_%s" % reference)
    samples["reference"] = {
        "fraction": reference,
        "folder": os.path.basename(ref_dir),
        "matched_cp": match,
        "files": materialise_sample(
            ref_dir, data_root, patient, reference,
            match["beam_number"], match["cp"], reference_image),
    }
    in_dir = os.path.join(pair_dir, "in_%s" % current)
    samples["current"] = {
        "fraction": current,
        "folder": os.path.basename(in_dir),
        "files": materialise_sample(
            in_dir, data_root, patient, current,
            layout["current_beam"], layout["current_cp"], reference_image),
    }

    manifest = {
        "pair": name,
        "patient": patient,
        "current_fraction": current,
        "reference_fraction": reference,
        "current_segment": {"beam": layout["current_beam"],
                            "cp": layout["current_cp"]},
        "reference_matched_cp": match,
        "grid": {
            "size": list(reference_image.GetSize()),
            "spacing": list(reference_image.GetSpacing()),
            "origin": list(reference_image.GetOrigin()),
        },
        "samples": samples,
    }
    with open(os.path.join(pair_dir, "pair_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


# ----------------------------------------------------------------------------
# Global manifests
# ----------------------------------------------------------------------------
def write_triplet_manifest(records):
    """Write the summary of every generated triplet."""
    path = os.path.join(TRIPLET_OUTPUT_ROOT, "triplet_manifest.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["triplet", "patient", "anchor_fraction",
                         "beam", "cp", "input_fractions"])
        for rec in records:
            writer.writerow([
                rec["triplet"], rec["patient"], rec["anchor_fraction"],
                rec["anchor_segment"]["beam"], rec["anchor_segment"]["cp"],
                "|".join(rec["input_fractions"]),
            ])


def write_pair_manifest(records):
    """Write the summary of every generated pair."""
    path = os.path.join(PAIR_OUTPUT_ROOT, "pair_manifest.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pair", "patient", "current_fraction",
                         "reference_fraction", "beam", "cp"])
        for rec in records:
            writer.writerow([
                rec["pair"], rec["patient"], rec["current_fraction"],
                rec["reference_fraction"],
                rec["current_segment"]["beam"],
                rec["current_segment"]["cp"],
            ])


def discover_segments(data_root, patient, fraction):
    """Return sorted (beam, cp) pairs from the dose files of a fraction."""
    fraction_dir = os.path.join(data_root, patient, fraction)
    segments = []
    if not os.path.isdir(fraction_dir):
        return segments
    for name in os.listdir(fraction_dir):
        match = re.match(r"^Dose_(\d+)_(\d+)\.mhd$", name)
        if match:
            segments.append((int(match.group(1)), int(match.group(2))))
    return sorted(segments)


def run_triplets(cfg):
    """Generate triplets, applying MAX_TRIPLETS per anchor fraction.

    For each anchor fraction, at most MAX_TRIPLETS triplets (one per segment)
    are produced; every anchor fraction is processed independently so the cap
    never cuts off a later fraction. MAX_TRIPLETS = 0 generates every segment
    for every anchor.
    """
    ensure_dir(TRIPLET_OUTPUT_ROOT)
    records = []
    for patient in list_patients(TRIPLET_DATA_ROOT):
        fractions = gs.list_all_fractions(
            os.path.join(TRIPLET_DATA_ROOT, patient), cfg)
        if len(fractions) < 3:
            print("triplet skip %s: need at least three fractions" % patient)
            continue
        segments = discover_segments(
            TRIPLET_DATA_ROOT, patient, fractions[0])
        for anchor in fractions:
            per_anchor = 0
            for beam, cp in segments:
                layout = build_triplet(
                    TRIPLET_DATA_ROOT, patient, anchor, beam, cp, cfg)
                if layout is None:
                    continue
                records.append(generate_triplet(
                    TRIPLET_DATA_ROOT, patient, layout))
                per_anchor += 1
                print("triplet materialised %s  (anchor %s count %d)"
                      % (records[-1]["triplet"], anchor, per_anchor))
                if MAX_TRIPLETS and per_anchor >= MAX_TRIPLETS:
                    break
    write_triplet_manifest(records)
    print("%d triplet(s) under %s" % (len(records), TRIPLET_OUTPUT_ROOT))


def run_pairs(cfg):
    """Generate pairs, applying MAX_PAIRS per current fraction.

    For each current online fraction, at most MAX_PAIRS pairs (one per segment)
    are produced; every current fraction is processed independently so the cap
    never cuts off a later fraction. MAX_PAIRS = 0 generates every segment for
    every current fraction.
    """
    ensure_dir(PAIR_OUTPUT_ROOT)
    records = []
    for patient in list_patients(PAIR_DATA_ROOT):
        fractions = gs.list_all_fractions(
            os.path.join(PAIR_DATA_ROOT, patient), cfg)
        online = [f for f in fractions if f != OFFLINE_FRACTION]
        if not online:
            print("pair skip %s: no online fractions" % patient)
            continue
        segments = discover_segments(
            PAIR_DATA_ROOT, patient, online[0])
        for current in online:
            per_current = 0
            for beam, cp in segments:
                layout = build_pair(
                    PAIR_DATA_ROOT, patient, current, beam, cp, cfg)
                if layout is None:
                    continue
                records.append(generate_pair(
                    PAIR_DATA_ROOT, patient, layout))
                per_current += 1
                print("pair materialised %s  (current %s count %d)"
                      % (records[-1]["pair"], current, per_current))
                if MAX_PAIRS and per_current >= MAX_PAIRS:
                    break
    write_pair_manifest(records)
    print("%d pair(s) under %s" % (len(records), PAIR_OUTPUT_ROOT))


def main():
    cfg = _cfg()
    if GENERATE_TRIPLETS:
        run_triplets(cfg)
    if GENERATE_PAIRS:
        run_pairs(cfg)


if __name__ == "__main__":
    main()
