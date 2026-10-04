import numpy as np

import matplotlib
for backend in [ 'MACOSX','Qt5Agg', 'TkAgg', 'Agg']:
    try:
        matplotlib.use(backend, force=True)
        import matplotlib.pyplot as plt

        print(f"Using backend: {matplotlib.get_backend()}")
        break
    except Exception as e:
        print(f"Failed to use backend {backend}: {e}")
import matplotlib.pyplot as plt

# --------------------
# Constants
# --------------------
c = 3e8
f = 300e6
lambda0 = c / f
k0 = 2 * np.pi / lambda0

# --------------------
# Refractive index model
# --------------------
def n_profile(x, z, H=100e3, Ne0=5e12, f=f):
    fp = 9 * np.sqrt(Ne0 * np.exp(-z / H))
    n = np.sqrt(np.maximum(1 - (fp / f) ** 2, 0.5))
    return n + 0.5* (x / 2e4)  # small transverse gradient

# --------------------
# Central ray (eikonal)
# --------------------
def compute_central_ray(Z, X, n_grid):
    Nz = len(Z)
    Nx = len(X)
    x_ray = np.zeros(Nz)
    theta = 0.0
    dx = X[1] - X[0]
    for iz in range(1, Nz):
        ix = np.argmin(np.abs(X - x_ray[iz - 1]))
        dn_dx = (n_grid[min(ix + 1, Nx - 1), iz - 1] - n_grid[max(ix - 1, 0), iz - 1]) / (2 * dx)
        theta += dn_dx / n_grid[ix, iz - 1] * (Z[1] - Z[0])
        x_ray[iz] = x_ray[iz - 1] + theta * (Z[1] - Z[0])
    return x_ray

# --------------------
# Ray-following SSF
# --------------------
def ray_following_SSF(X_window, Z, x_ray, w0=500.0):
    Nx = len(X_window)
    Nz = len(Z)
    dz = Z[1] - Z[0]
    xi = X_window.copy()  # transverse coordinate relative to ray
    U = np.exp(-(xi / w0) ** 2) + 0j
    U_all = np.zeros((Nx, Nz), dtype=complex)
    U_all[:, 0] = U
    k_rho = 2 * np.pi * np.fft.fftfreq(Nx, xi[1] - xi[0])

    for iz in range(Nz - 1):
        # FFT diffraction along rho
        U_fft = np.fft.fft(U)
        U_fft *= np.exp(1j * (k_rho ** 2) * dz / (2 * k0))
        U = np.fft.ifft(U_fft)

        # Phase screen
        n_local = n_profile(xi + x_ray[iz], Z[iz])
        U *= np.exp(-1j * k0 * (n_local - 1)**2 / 2 * dz)

        # Store
        U_all[:, iz + 1] = U

    return U_all

# --------------------
# Standard SSF (fixed grid)
# --------------------
def standard_SSF(X_grid, Z, w0=500.0):
    Nx = len(X_grid)
    Nz = len(Z)
    dz = Z[1] - Z[0]
    U = np.exp(-(X_grid / w0) ** 2) + 0j
    U_all = np.zeros((Nx, Nz), dtype=complex)
    U_all[:, 0] = U
    kx = 2 * np.pi * np.fft.fftfreq(Nx, X_grid[1] - X_grid[0])

    for iz in range(Nz - 1):
        # FFT diffraction
        U_fft = np.fft.fft(U)
        U_fft *= np.exp(1j * (kx ** 2) * dz / (2 * k0))
        U = np.fft.ifft(U_fft)

        # Phase screen
        n_local = n_profile(X_grid, Z[iz])
        U *= np.exp(-1j * k0 * (n_local - 1)**2 / 2 * dz)

        U_all[:, iz + 1] = U

    return U_all

# --------------------
# Parameters
# --------------------
Nz = 300
Nx_window = 2048
X_window = np.linspace(-10e2, 10e2, Nx_window)        # small window for ray-following
X_fixed = np.linspace(-10e2, 10e2, 4096)             # large window for fixed SSF
Z = np.linspace(0, 20e3, Nz)

# Compute n on fine grid for central ray
XX, ZZ = np.meshgrid(np.linspace(-1e4, 1e4, 1024), Z, indexing='ij')
n_grid = n_profile(XX, ZZ)
x_ray = compute_central_ray(Z, np.linspace(-1e4, 1e4, 1024), n_grid)

# --------------------
# SSF runs
# --------------------
U_ray = ray_following_SSF(X_window, Z, x_ray)
U_fixed = standard_SSF(X_fixed, Z)

# --------------------
# Plot
# --------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Ray-following
X_plot = X_window[:, np.newaxis] + x_ray[np.newaxis, :]
Z_plot = np.tile(Z[np.newaxis, :], (Nx_window, 1))
im0 = axes[0].pcolormesh(X_plot / 1e3, Z_plot / 1e3, np.abs(U_ray)**2, shading='auto', cmap='jet')
axes[0].plot(x_ray / 1e3, Z / 1e3, 'w-', linewidth=2)
axes[0].set_title("Ray-following SSF")
axes[0].set_xlabel("x [km]")
axes[0].set_ylabel("z [km]")
fig.colorbar(im0, ax=axes[0], label='|U|^2')

# Fixed SSF
X_plot2, Z_plot2 = np.meshgrid(X_fixed, Z, indexing='ij')
im1 = axes[1].pcolormesh(X_plot2 / 1e3, Z_plot2 / 1e3, np.abs(U_fixed)**2, shading='auto', cmap='jet')
axes[1].plot(x_ray / 1e3, Z / 1e3, 'w-', linewidth=2)
axes[1].set_title("Fixed-grid SSF")
axes[1].set_xlabel("x [km]")
axes[1].set_ylabel("z [km]")
fig.colorbar(im1, ax=axes[1], label='|U|^2')

plt.tight_layout()
plt.show()
