# Two-site continual prostate segmentation

[Random projection sensitivity on validation data](phase5/README.md)

[Basis and spectrum crossover on validation data](phase4/README.md)

[Paired comparison of predictive Fisher matrices](phase3/REPORT.md)

[Three-seed follow-up on scan normalization and retention](phase2/README.md)

A one-seed, no-replay mechanism pilot on the first transition of the Domain-CL benchmark. The question is whether preserving correlations in the old predictive precision helps when a single network adapts to a new MRI site. The original benchmark is unchanged.

## Held-out results

Patient-level volumetric foreground Dice in percent. Average first within each site and then give each site equal weight. Signed changes are percentage points from the common first-stage checkpoint. The initial HK score measures transfer before adaptation.

|Model|BIDMC|HK|Site mean|Change on BIDMC|Change on HK|
|---|---:|---:|---:|---:|---:|
|BIDMC only|72.74|56.59|64.67|—|—|
|Sequential|49.58|78.05|63.81|-23.17|+21.46|
|Diagonal|50.79|77.77|64.28|-21.96|+21.18|
|Structured|50.32|78.12|64.22|-22.42|+21.53|

On the held-out set, structured minus sequential is +0.75 points on BIDMC, +0.07 on HK and +0.41 in the two-site mean. Structured minus diagonal is -0.46, +0.35 and -0.06 points, respectively. All differences use unrounded values.

## Validation diagnostics

|Model|BIDMC|HK|Site mean|Change on BIDMC|Change on HK|
|---|---:|---:|---:|---:|---:|
|BIDMC only|73.96|64.77|69.36|—|—|
|Sequential|40.13|72.68|56.41|-33.83|+7.91|
|Diagonal|43.22|73.09|58.15|-30.74|+8.32|
|Structured|41.56|73.45|57.51|-32.40|+8.68|

The structured arm sharply reduced the local source quadratic from 0.041821 after sequential training to 0.00000266. The corresponding change in source test Dice was small. The test mean was slightly below the diagonal control. This run does not establish a benefit from the correlations.

## Post-hoc BatchNorm diagnostic on validation only

Keep the final trainable weights fixed, including normalization scale and offset. Replace all 13 BatchNorm layers' running buffers with their source checkpoint values. The changes below compare this swap with the unmodified final model. Each site has only two validation cases.

|Final weights|BIDMC original|BIDMC swapped|BIDMC change|HK change|
|---|---:|---:|---:|---:|
|Sequential|40.13|46.14|+6.01|-19.74|
|Diagonal|43.22|53.69|+10.47|-13.42|
|Structured|41.56|62.01|+20.44|-0.90|

For the structured arm, HK went from 73.45 to 72.55. Even with the original buffers, BIDMC was still 11.95 points below its original validation score. The intervention suggests sensitivity to shared normalization state and its interaction with the weights. It cannot isolate a causal share of forgetting. It was not used for test evaluation or model selection. After the main run, execute `python -u 03.py` in the same private directory for the full two-by-two validation diagnostic. Values in buffers.json follow the order [BIDMC, HK].

## Scope and controls

- Use the first two benchmark sites in order, BIDMC and HK. Each has seven training, two validation and three test cases. Retain all slices. Use the stored 256 by 256 inputs and integer-truncated masks. Patient offsets in the HDF5 files are inclusive final indices. No patient-based selection or tuning.
- Use the shared mid-sized ResUNet with 2,915,808 parameters, plain SGD, cross entropy, batch size 8, no augmentation, 150 epochs, learning rate 0.008 through epoch 80 and 0.004 thereafter. Use BF16 autocast, seed 1 and the final checkpoint. All second-stage runs start from the very same model, use the same shuffles and reset SGD. Batch normalization running statistics update in all arms.
- Once the source network is trained, use its training images in evaluation mode to estimate the mean pixelwise Bernoulli Fisher. One independent Rademacher projection per group of up to four slices gives 76 columns. For logit difference f and probability p, each vector is a vector-Jacobian product with signs scaled by sqrt(p(1-p)/N), where N counts all source training pixels. No source examples enter the HK training loop.
- Retain the top 32 eigenmodes of that random sketch. The retained trace is 86.27% of the sketch trace. The structured and diagonal terms have traces 3309.0395 and 3309.0396 before the shared ridge. This fraction measures curvature in the sketch. The largest and smallest retained eigenvalues are 1407.4995 and 21.9373. Relative to the ridge-only prior, the local Gaussian variance ratios on these modes are 7.1e-09 and 4.56e-07. All orthogonal directions keep the ridge-only variance. These are properties of the chosen quadratic, not calibrated uncertainty estimates.
- Both precision arms use an implicit step for the old quadratic after each current-site SGD step. If d is the displacement from the source weights following SGD, replace d with the solution of (I + learning_rate * P) x = d. P is the retained matrix or its exact diagonal, plus a ridge of 1e-5. The full matrix is applied through its orthonormal eigenvectors. The sequential arm has no historical penalty.
- This isolates one Gaussian-mode update with a label-likelihood curvature estimate. It omits the generative SAR and subspace VI components. The rank approximation, unprotected normalization buffers, single seed and small test cohorts limit the conclusions. Neither protocol nor results establish a six-site benchmark result or clinical utility.

## Reproduction

Use an isolated private directory on a CUDA device with BF16 support. The reference environment used Python 3.12, PyTorch 2.7.1+cu128, NumPy 1.26.4 and h5py 3.16.0. No medical images, patient identifiers, weights or environment settings are distributed here.

1. Set DATA_ROOT to the authorized benchmark directory containing BIDMC.h5 and HK.h5. Each has train, val and test images and labels in H by W by slices layout, plus patient_info_train, patient_info_val and patient_info_test.
2. Set BACKBONE_FILE to the reference [ResUnet.py](https://github.com/DLwbm123/CL_Benchmark/blob/19c57903575e618ac12c7c482e82727d947209e1/backbone/ResUnet.py) or the corresponding benchmark snapshot exposing resunet32(size='mid'). The actual run uses the October 26 benchmark snapshot.
3. Set CUDA_VISIBLE_DEVICES to a single permitted GPU UUID. Run the two scripts in order from a fresh directory with appropriate time and storage limits. The original run used physical GPU 4. The UUID check prevents silent remapping.

```sh
python -u base.py
python -u next.py
```

The first script writes the source checkpoint. The second writes the curvature factors and final checkpoints in the private working directory and evaluates all frozen arms before producing results.json. Reruns may have numerical differences across CUDA systems. Keep the checkpoints private. See PLAN.md for the fixed protocol and results.json for unrounded site averages and optimization diagnostics.
