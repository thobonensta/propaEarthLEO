import numpy as np
import matplotlib
matplotlib.use('MACOSX')
import matplotlib.pyplot as plt

# --------------------
# Parameters
# --------------------
H = 50e3
Ne0 = 5e12
f = 300e6
c = 3e8
lambda0 = c / f
k0 = 2 * np.pi / lambda0

Nz = 300
Nx = 128
zmax = 150e3
xmax = 20e3

Z = np.linspace(0, zmax, Nz)
X = np.linspace(-xmax / 2, xmax / 2, Nx)
dz = Z[1] - Z[0]
dx = X[1] - X[0]
XX, ZZ = np.meshgrid(X, Z, indexing='ij')

# --------------------
# Refractive index n(x,z) with transverse gradient
# --------------------
fp = 9 * np.sqrt(Ne0 * np.exp(-ZZ / H))
n = np.sqrt(np.maximum(1 - (fp / f) ** 2, 0.5))
n += 0.01 * (XX / xmax)  # transverse gradient to bend the ray

# --------------------
# Input Gaussian beam
# --------------------
w0 = 1e3
U_ssf = np.exp(-(XX / w0) ** 2) +1j*0

# --------------------
# Compute central ray by eikonal
# --------------------
x_ray = np.zeros(Nz)
theta = 0.0
x_ray[0] = 0.0

for iz in range(1, Nz):
    ix = np.argmin(np.abs(X - x_ray[iz - 1]))
    dn_dx = (n[min(ix + 1, Nx - 1), iz - 1] - n[max(ix - 1, 0), iz - 1]) / (2 * dx)
    theta += dn_dx / n[ix, iz - 1] * dz
    x_ray[iz] = x_ray[iz - 1] + theta * dz

# --------------------
# Split-step propagation (column by column)
# --------------------
kx = 2 * np.pi * np.fft.fftfreq(Nx, dx)

from scipy.ndimage import shift as nd_shift

for iz in range(Nz-1):
    # FFT diffraction along x
    U_fft = np.fft.fft(U_ssf[:, iz])
    U_fft *= np.exp(-1j * (kx**2) * dz / (2*k0))
    U_col = np.fft.ifft(U_fft)

    # Phase due to index variation
    delta_n = n[:, iz + 1] - n[:, iz]
    U_col *= np.exp(1j * k0 * delta_n * dz)

    # Subpixel shift to follow ray
    delta_x = x_ray[iz+1] - x_ray[iz]  # in meters
    shift_pts = delta_x / dx            # fractional
    U_col = nd_shift(U_col, shift_pts, mode='nearest', order=1)

    # Store
    U_ssf[:, iz+1] = U_col



# --------------------
# Plot intensity + ray
# --------------------
plt.figure(figsize=(8, 5))
plt.pcolormesh(X / 1e3, Z / 1e3, np.abs(U_ssf.T) ** 2, shading='auto', cmap='jet')
plt.plot(x_ray / 1e3, Z / 1e3, 'w-', linewidth=2, label='central ray')
plt.xlabel('x [km]')
plt.ylabel('z [km]')
plt.title('Split-step propagation along curved ray')
plt.colorbar(label='|U|^2')
plt.legend()
plt.show()
