# ============================================================
# CT–MRI FUSION PIPELINE
# ============================================================
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os
import random
# ============================================================
# 0. REPRODUCIBILITY
# ============================================================

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
random.seed(SEED)
sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)

os.makedirs("results", exist_ok=True)

# ============================================================
# 1. LOAD + CAST DATA
# ============================================================

ct = sitk.ReadImage("data/ct.nii.gz")
mri = sitk.ReadImage("data/mri_distorted.nii.gz")

ct = sitk.Cast(ct, sitk.sitkFloat32)
mri = sitk.Cast(mri, sitk.sitkFloat32)

# ============================================================
# 2. NUMPY CONVERSION
# ============================================================

ct_np = sitk.GetArrayFromImage(ct)

# ============================================================
# 3. DISTORTION MAP
# ============================================================

def distortion_magnitude(shape):
    z, y, x = np.indices(shape)

    center = np.array(shape)[:, None, None, None] / 2
    r = np.sqrt((z-center[0])**2 + (y-center[1])**2 + (x-center[2])**2)

    radial = 0.0005 * r**2
    field = 2.0 * np.sin(x / 20.0) * np.cos(y / 25.0)
    z_shift = 0.5 * np.sin(y / 15.0)

    return np.abs(radial + field + z_shift)

dist_map = distortion_magnitude(ct_np.shape)

# ============================================================
# 4. REGISTRATION FUNCTION
# ============================================================

def register(fixed, moving):

    initial_transform = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)

    reg.SetOptimizerAsGradientDescent(
        learningRate=0.5,
        numberOfIterations=100,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10
    )

    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(initial_transform, inPlace=False)

    return reg.Execute(fixed, moving)

# ============================================================
# 5. BASELINE + IMPROVED REGISTRATION
# ============================================================

t_base = register(ct, mri)
mri_base = sitk.Resample(
    mri, ct, t_base,
    sitk.sitkLinear, 0.0, sitk.sitkFloat32
)


ct_blur = sitk.DiscreteGaussian(ct, variance=2.0)

t_corr = register(ct_blur, mri)
mri_corr = sitk.Resample(
    mri, ct, t_corr,
    sitk.sitkLinear, 0.0, sitk.sitkFloat32
)

# ============================================================
# 6. NUMPY CONVERSION
# ============================================================

base_np = sitk.GetArrayFromImage(mri_base)
corr_np = sitk.GetArrayFromImage(mri_corr)

# ============================================================
# 7. METRICS
# ============================================================

def compute_mi(fixed, moving):
    fixed = sitk.Cast(fixed, sitk.sitkFloat32)
    moving = sitk.Cast(moving, sitk.sitkFloat32)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50)
    return reg.MetricEvaluate(fixed, moving)

def create_mask(img):
    arr = sitk.GetArrayFromImage(img)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return (arr > 0.4).astype(np.uint8)

def dice(a, b):
    return 2*np.sum(a*b) / (np.sum(a) + np.sum(b) + 1e-8)

mi_base = compute_mi(ct, mri_base)
mi_corr = compute_mi(ct, mri_corr)

ct_mask = create_mask(ct)
base_mask = create_mask(mri_base)
corr_mask = create_mask(mri_corr)

dice_base = dice(ct_mask, base_mask)
dice_corr = dice(ct_mask, corr_mask)

print("\n========== METRICS ==========")
print(f"MI baseline  : {mi_base:.4f}")
print(f"MI corrected : {mi_corr:.4f}")
print(f"Dice baseline: {dice_base:.4f}")
print(f"Dice corrected: {dice_corr:.4f}")
print("=============================\n")

# ============================================================
# 8. CONFIDENCE MODEL (IMPROVED CONSISTENCY)
# ============================================================

ct_grad = sitk.GetArrayFromImage(sitk.GradientMagnitude(ct))
mri_grad = sitk.GetArrayFromImage(sitk.GradientMagnitude(mri_corr))

grad_conf = 1 - np.abs(ct_grad - mri_grad) / (np.max(ct_grad) + 1e-5)
int_conf = 1 - np.abs(ct_np - corr_np) / (np.max(ct_np) + 1e-5)
dist_conf = 1 - (dist_map / (np.max(dist_map) + 1e-5))

confidence = (
    0.45 * grad_conf +
    0.35 * int_conf +
    0.20 * dist_conf
)

# ============================================================
# 9. VISUALIZATION
# ============================================================

slice_idx = ct_np.shape[0] // 2

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(ct_np[slice_idx,:,:], cmap='gray')
plt.imshow(base_np[slice_idx,:,:], cmap='hot', alpha=0.4)
plt.title("Baseline Fusion")

plt.subplot(1,3,2)
plt.imshow(ct_np[slice_idx,:,:], cmap='gray')
plt.imshow(corr_np[slice_idx,:,:], cmap='hot', alpha=0.4)
plt.title("Improved Fusion")

plt.subplot(1,3,3)
plt.imshow(confidence[slice_idx,:,:], cmap='viridis')
plt.colorbar()
plt.title("Confidence Map")

plt.tight_layout()
plt.savefig("results/fusion_results.png")
plt.show()

print("Done. Output saved to /results")

# ============================================================
# 10. VARIANCE SWEEP EXPERIMENT
# ============================================================

print("\nRunning variance sweep experiment...\n")

variances = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8]

mi_values = []
dice_values = []

for v in variances:
    print(f"Variance = {v}")

    ct_blur_v = sitk.DiscreteGaussian(ct, variance=v)

    t = register(ct_blur_v, mri)

    mri_reg = sitk.Resample(
        mri,
        ct,   
        t,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32
    )

    mi = compute_mi(ct, mri_reg)

    ct_mask_v = create_mask(ct)
    mri_mask_v = create_mask(mri_reg)
    d = dice(ct_mask_v, mri_mask_v)

    mi_values.append(mi)
    dice_values.append(d)

    print(f"   MI: {mi:.4f}, Dice: {d:.4f}")

# ============================================================
# 11. SAVE DATA (CSV)
# ============================================================

np.savetxt(
    "results/variance_sweep.csv",
    np.column_stack((
        variances,
        mi_values,
        dice_values,
        [dice_base] * len(variances)   # <-- add baseline Dice column
    )),
    delimiter=",",
    header="variance,MI,Dice_corrected,Dice_baseline",
    comments=""
)
# ============================================================
# 12. PLOT
# ============================================================

plt.figure()

plt.plot(variances, mi_values, marker='o', label='Mutual Information')
plt.plot(variances, dice_values, marker='s', label='Dice (Corrected)')

plt.axhline(
    y=dice_base,
    linestyle='--',
    label='Dice (Baseline)'
)

plt.xlabel('Gaussian Variance')
plt.ylabel('Metric Value')
plt.title('Effect of Gaussian Smoothing on CT–MRI Fusion')
plt.legend()
plt.grid()

plt.savefig("results/variance_sweep.png", dpi=300)
plt.show()

# ============================================================
# 13. BEST VALUE
# ============================================================

best_idx = np.argmax(dice_values)

print("\n===== VARIANCE SWEEP RESULTS =====")
print(f"Best variance (Dice): {variances[best_idx]}")
print(f"Best Dice: {dice_values[best_idx]:.4f}")
print(f"Corresponding MI: {mi_values[best_idx]:.4f}")
print("=================================\n")