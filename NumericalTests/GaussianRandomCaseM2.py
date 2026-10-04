import numpy as np
import matplotlib
for backend in ['MACOSX', 'Qt5Agg', 'TkAgg', 'Agg']:
    try:
        matplotlib.use(backend, force=True)
        import matplotlib.pyplot as plt
        print(f"Using backend: {matplotlib.get_backend()}")
        break
    except Exception as e:
        print(f"Failed to use backend {backend}: {e}")

from utilsSource.ComplexSourcePoint import CSP
from utilsSSF.propaFreeSpace import propa_FS_narrow_discrete
from utilsSpace.apodisation import PMLEdgesUpDown
from utilsRefraction.GaussianTurbulences import generate_dn_spectral, build_C_tilde
from utilsSSF.transform import FFT, IFFT
from utilsRandomSplitStep.WignerRandomOperators import build_wigner_collision_screen, build_wigner_transport_propagator,build_apodisation_W
from utilsRandomSplitStep.InitWignerQuantities import compute_W_initial
from utilsRandomSplitStep.RandomSteps import step_wigner, apply_apodisation_W
from utilsRandomSplitStep.transform import wigner_to_m2_physical

def compute_m2_x(I, X):

    power = np.sum(I)

    if power <= 0:
        return np.nan

    x_mean = np.sum(X * I) / power

    return np.sum((X - x_mean)**2 * I) / power
# =============================================================================
# SIMULATION PARAMETERS
# =============================================================================
c = 3e8
f = 300e6
wavelength = c / f
k0 = 2 * np.pi / wavelength

zmax = 2e3
xmax = 512.0
zs   = -50.0
xs   = xmax / 2
w0   = 10 * wavelength

dz   = 50 * wavelength
dx   = wavelength / 2
Nx   = int(xmax / dx)
Nz   = int(zmax / dz)
Napo = int(Nx)//2
Ntot = Nx + 2 * Napo   # padded grid size

X = np.arange(Nx) * dx
xmax = Nx * dx
Nz = int(round(zmax / dz))
Z = np.arange(Nz) * dz
X_centered = X - X[Nx // 2]  # centered transverse axis
X_centered = X - X[Nx // 2]

# =============================================================================
# SOURCE
# =============================================================================
print('\n===== CSP source =====')
u, _ = CSP(zs, xs, w0, 0, k0, dx, Nx)

# padded source — same for both MC and Wigner
u_padded = np.zeros(Ntot, dtype=complex)
u_padded[Napo:-Napo] = u

# =============================================================================
# TURBULENCE PARAMETERS
# =============================================================================
sigma2 = 1e-7
lc     =  5*wavelength
N_MC   = 2000

# =============================================================================
# SHARED OPERATORS
# =============================================================================
P_diff = propa_FS_narrow_discrete(k0, dz, dx, Ntot)
A_full = PMLEdgesUpDown(dz, Nx, Napo, slope=0.8)   # (Ntot,)

# =============================================================================
# MONTE-CARLO
# =============================================================================
print(f"\n===== Monte-Carlo ({N_MC} runs) =====")

I_MC = np.zeros((Nz, Nx), dtype=np.float64)  # intensity
m2_MC_final = np.zeros((Nx, Nx), dtype=np.complex128)  # final m2
m2_MC_each = np.zeros((N_MC, Nz))  # m2 along the propagation = beam widening

for mc in range(N_MC):
    if mc % 100 == 0:
        print(f"  MC {mc}/{N_MC}")
    ux = u_padded.copy()
    for iz in range(Nz):
        U  = FFT(ux)
        ux = IFFT(P_diff * U)
        dn = generate_dn_spectral(Ntot, dz, dx, sigma2, lc)
        ux *= np.exp(-1j * k0 * dn * dz)
        ux *= A_full
        field = ux[Napo:-Napo]
        # ------------------------------------------------------------
        # Mean intensity
        # ------------------------------------------------------------
        I_MC[iz] += np.abs(field) ** 2

        I = np.abs(field) ** 2

        power = np.sum(I)
        xmean = np.sum(X_centered * I) / power

        m2 = np.sum((X_centered - xmean) ** 2 * I) / power

        # ------------------------------------------------------------
        # Full coherence ONLY at final z
        # ------------------------------------------------------------
        if iz == Nz - 1:
            m2_MC_final += np.outer(field,np.conj(field))

I_MC /= N_MC
m2_MC_final /= N_MC
m2_mean = np.mean(m2_MC_each, axis=0)
m2_std = np.std(m2_MC_each, axis=0, ddof=1)

m2_sem = m2_std / np.sqrt(N_MC)
print("  Done.")

# =============================================================================
# WIGNER SSF  (padded grid Ntot x Ntot)
# =============================================================================
print("\n===== Wigner SSF =====")

# ---- turbulence spectrum C̃(k)
leff = lc / 2
C_tilde  = build_C_tilde(sigma2, leff, Ntot, dx)
P_tr = build_wigner_transport_propagator(k0=k0, kappa=0.0, dz=dz, dx=dx, Ntot=Ntot)
P_col = build_wigner_collision_screen(k0,dz,dx,C_tilde)
A_screen = build_apodisation_W(A_full, Ntot)   # (Ntot, Ntot) — built once

# initial W on padded grid
W = compute_W_initial(u_padded, dx)   # (Ntot, Ntot)

# Vérification condition initiale
m2_xy_init = np.fft.ifft(W, axis=1) / dx
I_init = np.real(m2_xy_init[Napo:-Napo, 0])
print("max |I_init - |u|^2| =", np.max(np.abs(I_init - np.abs(u)**2)))


I_W  = np.zeros((Nz, Nx))
m2_W_last = None

for iz in range(Nz):
    # turbulence SSF
    W = step_wigner(W, P_tr, P_col)

    # apodisation on padded grid
    W = apply_apodisation_W(W, A_screen, dx)

    # ------------------------------------------------------------
    # Intensity
    # ------------------------------------------------------------
    m2_xy = np.fft.ifft(W, axis=1) / dx

    I_W[iz] = np.real(m2_xy[Napo:-Napo, 0])

    # ------------------------------------------------------------
    # Full coherence ONLY at final z
    # ------------------------------------------------------------
    if iz == Nz - 1:
        m2_W_last = wigner_to_m2_physical(W, dx, Napo)

print("  Done.")

m2_MC_z = np.array([
    compute_m2_x(I_MC[iz], X_centered)
    for iz in range(Nz)
])

m2_W_z = np.array([
    compute_m2_x(I_W[iz], X_centered)
    for iz in range(Nz)
])

# =============================================================================
# PLOT 1 — intensity profile at two distances
# =============================================================================

for iz_plot in np.array([0, Nz-1]):
    d_MC = I_MC[iz_plot].copy()
    d_W  = I_W[iz_plot].copy()
    print("max |I - |u|^2| =", np.max(np.abs(d_MC - d_W)))

    d_MC /= d_MC.max() + 1e-30
    d_W  /= d_W.max()  + 1e-30
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(X_centered, d_MC, 'b-',  linewidth=2, label='Monte-Carlo ⟨|u|²⟩')
    ax.plot(X_centered, d_W,  'r--', linewidth=2, label='Wigner SSF')
    ax.plot(X_centered, np.abs(d_W-d_MC),  ':', linewidth=2, label='Difference')
    #ax.set_title(f"z = {Z[iz_plot+1]:.0f} m")
    ax.set_xlabel('t  [m]')
    ax.set_ylabel('Normalised intensity')
    ax.legend()
    ax.grid(True)

#plt.suptitle(fr'2nd-order moment — diagonal $m_2(x,x)$   '
#             fr'($\sigma^2={sigma2}$, $l_c={lc/wavelength:.0f}\lambda$)')
    plt.tight_layout()
    plt.show()

# =============================================================================
# PLOT 2 — total power decay vs z
# =============================================================================
power_MC = np.sum(I_MC, axis=1)
power_W  = np.sum(I_W,  axis=1)

# =============================================================================
# PLOT 3 — coherence function |m2(t1,t2)| at z_max
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

vmax = np.abs(m2_MC_final).max()

im1 = ax1.pcolormesh(X_centered, X_centered, np.abs(m2_MC_final),
                     shading='nearest', cmap='jet', vmin=0, vmax=vmax)
ax1.set_title('|m₂(t₁,t₂)| — Monte-Carlo')
ax1.set_xlabel('t₁  [m]')
ax1.set_ylabel('t₂  [m]')
fig.colorbar(im1, ax=ax1)

im2 = ax2.pcolormesh(X_centered, X_centered, np.abs(m2_W_last),
                     shading='nearest', cmap='jet', vmin=0, vmax=vmax)
ax2.set_title('|m₂(t₁,t₂)| — Wigner SSF')
ax2.set_xlabel('t₁  [m]')
ax2.set_ylabel('t₂  [m]')
fig.colorbar(im2, ax=ax2)

plt.suptitle(fr'Coherence function at s = {Z[-1]:.0f} m   '
             fr'($\sigma^2={sigma2}$, $l_c={lc/wavelength:.0f}\lambda$)')
plt.tight_layout()

plt.figure()
plt.pcolormesh(X_centered, X_centered, np.abs(m2_W_last-m2_MC_final),
                     shading='nearest', cmap='jet', vmin=0, vmax=vmax)
plt.colorbar()
print(np.max(np.abs(m2_W_last-m2_MC_final)))
print(np.linalg.norm(m2_W_last-m2_MC_final)/np.linalg.norm(m2_MC_final))

d_MC = I_MC[-1].copy()
d_W  = I_W[-1].copy()
print("max error", np.max(np.abs(d_MC - d_W)))
print("norm 2", np.linalg.norm(np.abs(d_MC - d_W),2)/np.linalg.norm(d_MC,2))
# =============================================================================
# PLOT 4 — coupe centrale de cohérence normalisée
# =============================================================================
# grilles propres déduites des tableaux réels
Nw  = m2_W_last.shape[0]
ic_W  = Nw // 2
y_W   = (np.arange(Nw) - ic_W) * dx          # centré, aligné sur m2_W_last

Nm  = m2_MC_final.shape[0]                      # = Nx
ic_MC = Nm // 2
y_MC  = (np.arange(Nm) - ic_MC) * dx

# coupes centrales normalisées
gamma_W   = np.abs(m2_W_last[ic_W,  :]) / (np.abs(m2_W_last[ic_W,  ic_W])  + 1e-30)
gamma_MC  = np.abs(m2_MC_final[ic_MC, :]) / (np.abs(m2_MC_final[ic_MC, ic_MC]) + 1e-30)


# masque : domaine physique seulement, évite les bords apodisation
r_phys = 0.75 * (Nx // 2) * dx
mask_W  = np.abs(y_W)  < r_phys
mask_MC = np.abs(y_MC) < r_phys

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(y_MC[mask_MC],  gamma_MC[mask_MC],    'b-',  lw=2, label='MC')
ax.plot(y_W[mask_W],    gamma_W[mask_W],      'r--', lw=2, label='Wigner SSF')
ax.set_xlabel('y = t₁ − t₂  [m]')
ax.set_ylabel('|Γ(y)|')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.show()

