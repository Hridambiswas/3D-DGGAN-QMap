# Where the draft contradicts itself or the code

| place in the draft | it says | what was actually run (code, logs, its own figures) |
|---|---|---|
| Table I, Sec. III | 28 liver, 30 spine, 10 brain subjects; brain = HCP1200 T1w MRI | 140 liver, 128 spine, 105 brain training volumes; brain = TotalSegmentator CT |
| Table III, Sec. IV-A (i) | Adam (0.0, 0.9), learning rates 1e-4 / 4e-4, 2000 epochs, batch 2 | RMSprop 2e-5 / 2e-5 / 2e-6, 400 epochs, batch 4 (its own Fig. 4 agrees with the code) |
| Table III, Sec. IV-A (v) | loss weights adv / gp / dist / sim / cont = 1 / 10 / 10 / 5 / 1 | unweighted L_recon with α = 3 and a scale-normalised adversarial term |
| Sec. IV-A (ii) | 3D SSIM over the volume | 2D SSIM on every 8th slice |
| Sec. IV-A (iii) | continuity term on the generated volume alone | difference of real and generated inter-slice gradient magnitudes (as in the base paper) |
| Table II, Sec. IV-A (iv) | D_slab = 3 Conv3D; D_slice takes one slice | D_slab = 4 Conv2D over slices as channels; D_slice takes a slice with its two neighbours |
| Fig. 2 | liver training reached epoch 58 | the GPU runs reached 400 epochs (and round r2 replaced them) |
| Sec. V-D | c_α = (1 − α) quantile of the maximum cluster size over null realisations | Fig. 6: over 6 leave-one-out maps; 6 maps cannot give a finite-sample 5% threshold |
| slicing axis | "axial" slabs and slices | the first runs sliced along array axis 0, which is sagittal in RAS |

The manuscript describes what was run in every case; the evidence for each
correction is in [`../../qstar/FINDINGS.md`](../../qstar/FINDINGS.md).
