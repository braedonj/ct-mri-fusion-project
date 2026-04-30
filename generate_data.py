import os
import random
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

#SEED = 42

#os.environ["PYTHONHASHSEED"] = str(SEED)
#np.random.seed(SEED)
#random.seed(SEED)

#sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)

# Create output folders
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ============================================================
# 1. CREATE CT PHANTOM (SPHERE)
# ============================================================

size = (128, 128, 64)
ct_np = np.zeros(size)

center = np.array(size) / 2
radius = 20

for z in range(size[2]):
    for y in range(size[1]):
        for x in range(size[0]):
        # distance from center
            r = np.linalg.norm(np.array([x,y,z]) - center)

            if r < radius:
                ct_np[x,y,z] = 100   # tumor
            else:
                ct_np[x,y,z] = 20    # background

# Convert to SITK image
ct = sitk.GetImageFromArray(ct_np.transpose(2,1,0))

# ============================================================
# 2. SIMULATE MRI (BLUR + ANISOTROPY)
# ============================================================

mri = sitk.DiscreteGaussian(ct, variance=2.0)
mri.SetSpacing((1.0, 1.0, 3.0))  # anisotropic voxels

# Convert to numpy for visualization later
mri_np = sitk.GetArrayFromImage(mri)

# ============================================================
# 3. APPLY DISTORTION (B-SPLINE)
# ============================================================

def apply_distortion(mri):
    transform = sitk.BSplineTransformInitializer(mri, [5,5,5])

    params = np.array(transform.GetParameters())
    params += np.random.normal(0, 7, len(params)) #random here
    transform.SetParameters(tuple(params))

    distorted = sitk.Resample(mri, mri, transform)

    return distorted, transform

mri_distorted, transform = apply_distortion(mri)

# ============================================================
# 4. VISUALIZE DEFORMATION FIELD
# ============================================================

# Convert transform → displacement field
disp_field = sitk.TransformToDisplacementField(
    transform,
    sitk.sitkVectorFloat64,
    mri.GetSize(),
    mri.GetOrigin(),
    mri.GetSpacing(),
    mri.GetDirection()
)

disp_np = sitk.GetArrayFromImage(disp_field)  # [z,y,x,3]

dx = disp_np[:,:,:,0]
dy = disp_np[:,:,:,1]
dz = disp_np[:,:,:,2]

# Magnitude
magnitude = np.sqrt(dx**2 + dy**2 + dz**2)

slice_idx = dx.shape[0] // 2

# -------------------------------
# (A) Magnitude Map
# -------------------------------
plt.figure()
plt.imshow(magnitude[slice_idx,:,:], cmap='inferno')
plt.colorbar(label='Displacement Magnitude')
plt.title("Distortion Magnitude")
plt.savefig("results/distortion_magnitude.png")
plt.close()

# -------------------------------
# (B) Vector Field
# -------------------------------
step = 5

Y, X = np.mgrid[0:dx.shape[1]:step, 0:dx.shape[2]:step]
U = dx[slice_idx, ::step, ::step]
V = dy[slice_idx, ::step, ::step]

plt.figure()
plt.quiver(X, Y, U, V)
plt.title("Deformation Vector Field")
plt.gca().invert_yaxis()
plt.savefig("results/distortion_vectors.png")
plt.close()

# -------------------------------
# (C) Overlay on MRI
# -------------------------------
plt.figure()
plt.imshow(mri_np[slice_idx,:,:], cmap='gray')

plt.quiver(
    X, Y,
    U, V,
    color='red',
    scale=20
)

plt.title("Distortion Field Overlay")
plt.gca().invert_yaxis()
plt.savefig("results/distortion_overlay.png")
plt.close()

print("Saved deformation field visualizations in /results")

# ============================================================
# 5. SAVE IMAGES
# ============================================================

sitk.WriteImage(ct, "data/ct.nii.gz")
sitk.WriteImage(mri_distorted, "data/mri_distorted.nii.gz")

print("Synthetic CT and distorted MRI saved in /data")

# -------------------------------
# (D) CT + Distorted MRI Overlay
# -------------------------------

def normalize(img):
    img = img.astype(np.float32)
    img = img - np.min(img)
    img = img / (np.max(img) + 1e-8)
    return img

# Convert SITK images → numpy
ct_np = sitk.GetArrayFromImage(ct)
mri_dist_np = sitk.GetArrayFromImage(mri_distorted)

# Normalize both
ct_n = normalize(ct_np)
mri_n = normalize(mri_dist_np)

# Middle slice
slice_idx = ct_n.shape[0] // 2

ct_slice = ct_n[slice_idx, :, :]
mri_slice = mri_n[slice_idx, :, :]

plt.figure(figsize=(6, 6))

# CT in grayscale background
plt.imshow(ct_slice, cmap='gray', origin='lower')

# MRI overlay in color
plt.imshow(mri_slice, cmap='hot', alpha=0.45, origin='lower')

plt.title("CT + Distorted MRI Overlay")
plt.axis('off')

plt.savefig("results/ct_mri_overlay.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved CT/MRI overlay in /results")