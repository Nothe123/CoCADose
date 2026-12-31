# CoCADose — Contrastive Cross-Attention Dose Calculation Network

CoCADose is a deep-learning dose engine for **MR-guided real-time adaptive
radiotherapy (MRgRTART)**. Instead of estimating an absolute dose from scratch,
it adopts a **relative dose-correction paradigm**: the clinically validated
reference plan is used as a patient-specific prior, and the network predicts a
non-negative voxel-wise correction that is applied to the reference dose:

\[
D_{\text{out}} = \operatorname{ReLU}(C)\odot D_{\text{ref}},
\]

where \(C\) is the raw network output and \(D_{\text{ref}}\) is the reference
dose. No patient-specific fine-tuning is performed at inference.

---

## 1. Repository contents

All scripts are plain Python and run directly; there are no command-line
arguments — every script has a clearly marked **CONFIGURATION** block at the
top. Edit the input/output paths there before running.

| Script | Role |
|---|---|
| `RegistrationScript.py` | Rigid pre-alignment of the daily MR images to the reference (ANTs). |
| `EDGenerationScript.py` | Generate the electron-density (ED) maps used by the ED branch. |
| `GenerateSegmap.py` | Render the segment maps (MLC / jaw geometry) from the RTPLAN DICOM. |
| `DataAugmentation.py` | Cubic B-spline free-form data augmentation; also provides shared ROI rasterization helpers. |
| `GenerateSamples.py` | Combined generator for RACOT triplets and application-time pairs (imports `GenerateSegmap.py`). |
| `runCoCADose.py` | **Entry point.** Fully self-contained model, loss and a dual-mode driver: `RUN_MODE = "train"` runs the training loop, while `RUN_MODE = "apply"` loads a checkpoint and runs full-volume inference. |

`runCoCADose.py` is self-contained: it defines the network, all layers, the
RACOT loss and the training/validation loop, and imports only standard
scientific libraries (it does **not** depend on `timm`).

---

## 2. End-to-end pipeline

1. **Rigid registration** — `RegistrationScript.py`
2. **Electron-density generation** — `EDGenerationScript.py`
3. **Segment-map rendering** — `GenerateSegmap.py`
4. **Data augmentation** (cubic B-spline) — `DataAugmentation.py`
5. **Sample organization** — `GenerateSamples.py` (RACOT triplets and
   application-time pairs)
6. **Training / inference** — `runCoCADose.py`

The data are organized as one folder per patient, with DICOM inputs (MR/CT,
RTPLAN, RTSTRUCT, RTDOSE, RTIMAGE) and the derived ED/Seg maps. The dataset
itself is not redistributed in this package.

---

## 3. Model architecture

The network is a four-level dual-modality encoder–decoder with efficient
cross-attention fusion.

- **Encoder channels** (`DIMS`): `[32, 64, 128, 256]` over four levels.
- **Large-kernel decomposed convolution** (`DecomposedConv3D`) at encoder level
  \(i\):
  - a depthwise convolution with kernel \(2i+1\) (3, 5, 7, 9), followed by
  - a \(3\times3\times3\) convolution with dilation \(i\);
  - the two layers give a total receptive field of \(4i+1\) (5, 9, 13, 17) at
    low cost.
- **Efficient cross-attention (E-CA)** performs all expensive cross-modal work
  in a compact latent space, in four steps:
  1. intra-modal compression of tokens into learnable latents;
  2. cross-modal interaction between latents;
  3. attention modulation that broadcasts the fused latents back to the tokens;
  4. MLP refinement.
- **Learnable latents:** 8 per modality (`NUM_LATENTS = 8`); internal token
  patch size `ECA_PATCH = 8`.
- **Input patches:** cubic `PATCH_SIZE = 128`; drop-path rate 0.1.
- **Attention scaling:** \(1/\sqrt{C}\), where \(C\) is the attention dimension.
- **Total parameters:** **121.89 M**.

---

## 4. Loss function

The training objective combines an L1 dose term with the reference-anchored
continuous ordinal triplet (RACOT) regularizer:

\[
L = L_1 + \lambda_{\text{RACOT}}\,L_{\text{RACOT}},
\qquad \lambda_{\text{RACOT}} = 0.3,\ \alpha = 0.01.
\]

For each modality and encoder level, the ordinal hinge term is

\[
\operatorname{max}\!\left(0,\ \alpha-\operatorname{sign}(\Delta d_{\text{in}})
\,\Delta d_{\text{feature}}\right),
\]

which is the implementation in `_ordering_term`
(`F.relu(margin - torch.sign(delta_input) * delta_feature)`). The input-side
ordering is the difference in cosine similarity to the reference between the
two inputs, and the feature-side ordering is the analogous difference at each
encoder level. When the input-side ordering vanishes
(\(|\Delta d_{\text{in}}| < 10^{-6}\)), no ordering can be enforced and the
term returns zero. Cosine similarity is computed with an explicit
`eps = 1e-8` to guard against division by zero.

---

## 5. Training configuration

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | \(1\times10^{-4}\) |
| Weight decay | \(1\times10^{-5}\) |
| Batch size | 4 input samples (= 2 triplets) |
| Gradient accumulation groups | 2 |
| Max epochs | 200 |
| Early-stopping patience | 5 epochs |
| Gradient clipping norm | 1.0 |
| Validation RNG seed | `np.random.RandomState(1234)` |
| Training patch RNG | `np.random.default_rng(1000 + epoch)` |

The augmentation uses a **cubic B-spline** free-form deformation
(`BSPLINE_ORDER = 3`).

---

## 6. Application / inference

Set `RUN_MODE = "apply"` to run a trained model. The checkpoint given by
`APPLY_CHECKPOINT` (by default the best checkpoint from training) is loaded and
the model is applied to every application-time pair unit in `APPLY_SPLIT`
(default: the test split). Inference uses a **weighted sliding window** over the
full volume: each patch's correction is applied to the reference dose, and
overlapping patches are blended with a smooth window. The predicted dose of
each unit is written as a MetaImage under `APPLY_PREDICTION_ROOT`, together with
a `prediction_manifest.csv` summarizing the output statistics.

---

## 7. Requirements

- Python 3.10
- PyTorch 2.5.1 (CUDA-enabled GPU; developed on an NVIDIA RTX 4090, 24 GB)
- NumPy
- SimpleITK
- ANTsPy (`ants`)
- PyDICOM
- Pillow
- pandas
- tqdm

The development and testing operating system is Windows.

---

## 8. Usage notes

- Before running any script, open its top **CONFIGURATION** block and set the
  input/output folders to match your local layout. The defaults use absolute
  paths such as `D:\Dose\...`.
- The training dataset and patient images are not included; only the code is
  provided.
