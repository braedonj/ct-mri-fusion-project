import SimpleITK as sitk
import numpy as np
import os

os.makedirs("data", exist_ok=True)

def create_phantom(size=(128,128,64)):
    img = sitk.Image(size, sitk.sitkFloat32)
    img.SetSpacing((1.0,1.0,1.0))

    arr = sitk.GetArrayFromImage(img)
    center = np.array(size[::-1]) / 2
    radius = 20

    for z in range(arr.shape[0]):
        for y in range(arr.shape[1]):
            for x in range(arr.shape[2]):
                if np.linalg.norm(np.array([z,y,x]) - center) < radius:
                    arr[z,y,x] = 100
                else:
                    arr[z,y,x] = 20

    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0,1.0,1.0))
    return img

def simulate_mri(ct):
    mri = sitk.DiscreteGaussian(ct, variance=2.0)
    mri.SetSpacing((1.0,1.0,3.0))  # anisotropy
    return mri

def apply_distortion(mri):
    transform = sitk.BSplineTransformInitializer(mri, [5,5,5])
    params = np.array(transform.GetParameters())
    params += np.random.normal(0, .5, len(params))
    transform.SetParameters(tuple(params))

    distorted = sitk.Resample(mri, mri, transform)
    return distorted

if __name__ == "__main__":
    ct = create_phantom()
    mri = simulate_mri(ct)
    mri_distorted = apply_distortion(mri)

    sitk.WriteImage(ct, "data/ct.nii.gz")
    sitk.WriteImage(mri, "data/mri.nii.gz")
    sitk.WriteImage(mri_distorted, "data/mri_distorted.nii.gz")

    print("Synthetic dataset generated.")