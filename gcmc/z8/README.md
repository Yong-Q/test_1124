# Z8 grid-density functional

Z8 learns eight radial weights per species. The fixed kernels combine the species
densities into a single grid descriptor, which a shared model maps to excess
free energy. Training matches the first and second density derivatives of that
energy to bulk GCMC labels.

Run the commands below from the repository root. The code uses the fixed kernels
and functional in `gcmc/ch4_sog_low_k/` and the reciprocal grid in
`gcmc/bulk/postprocess.py`. Use Python 3.10 or newer with NumPy, PyTorch,
Numba, and SciPy 1.11–1.16 for the shared spherical-harmonic implementation.
The trajectory files, state tables and trained weights are external inputs.

## Two-site ethylene

Prepare the bulk labels and train Z8 from the rigid two-CH₂ GCMC trajectories.
The bulk state table is the nine-column campaign TSV. The run root must contain
`bulk/<state_id>/DONE`, `com-frames.f64` (frame metadata) and
`atoms-elements.bin` (the two site coordinates). Both coordinates enter the
same CH₂ density channel. The c₂ labels subtract the intramolecular ideal
response of the 1.33 Å bond.

```bash
python gcmc/z8/c2h4_site_compare.py \
  /path/to/c2h4_2site /path/to/z8_training \
  --states /path/to/bulk_states.tsv --epochs 150 --workers 4
```

Evaluate the trained model on the site-coupled GCMC external fields. The field
root contains `<state_id>/DONE`, `field_frames.f64`, `atoms-elements.bin`
and `field_config.txt`. Use `--case` more than once to test selected fields.
The program uses the trained `z8_weights.pt` and `labels.npz`.

```bash
python gcmc/z8/c2h4_site_field.py \
  /path/to/z8_training /path/to/site_field/field /path/to/z8_field_results \
  --states /path/to/field_states.tsv
```

Both commands support `--models z8 density` for the paired density-SOG
comparison. Use separate output directories for distinct training runs and field
subsets. Field outputs include the GCMC reference, reservoir-scaled ideal
dimer initial guess and predicted profiles in per-state NPZ files. The
`summary.json` reports each case's relative L² errors, residual and local
stability. The `comparison.json` reports coverage and error improvement
relative to the initial guess.

## Ar/Kr bulk training

The mixed-gas trainer takes the Ar/Kr GCMC postprocessing label archives.
To train with the short-wave labels and ideal-tail loss and save checkpoints:

```bash
python gcmc/z8/train_z8.py /path/to/arkr_z8_training \
  --labels /path/to/labels.npz \
  --short-waves /path/to/labels_extended_waves.npz \
  --ideal-tail --epochs 250 --save-checkpoints
```

The trainer writes the final weights, a training summary and optional periodic
checkpoints to the specified output directory.
