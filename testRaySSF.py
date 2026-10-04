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
from utilsSpace.phaseScreen import phasescreennarrow
from utilsSpace.apodisation import PMLEdgesUpDown
from utilsSSF.propaFreeSpace import  propa_FS_narrow_discrete, discrete_curv_propa
from utilsSSF.transform import FFT, IFFT
from scipy.interpolate import interp1d
from utilsSource.ComplexSourcePoint import CSP
from utilsRay.RayTrace import solve_ivp_ray_s
from scipy.interpolate import RegularGridInterpolator


def n_profile(x, z, H=100e3, Ne0=5e12, f=300e6):
    fp = 9 * np.sqrt(Ne0 * np.exp(-z / H))
    n = np.sqrt(np.maximum(1 - (fp / f) ** 2, 0.5))
    return n + 0.5* (x / 2e4)  # small transverse gradient

def n_CRPL(x,N0,H):
    return 1.0 + N0 * np.exp(-np.abs(x)/H)*1e-6


if __name__ == "__main__":


    ##############################################################################################
    # Simulation parameters
    c = 3e8
    f = 3.5e9 # Simulation frequency [Hz]
    wavelength = c/f
    k0 = 2*np.pi/wavelength
    zmax = 20*1e3 # Maximal range for the simulation - to the end of atm here [m]
    xmax = 512 # Maximal range around the centered ray for the simulation [m]
    # Source parameters
    zs = - 50 # position of the source in x [m]
    xs =  xmax//2 # position of the source in z from the ground [m]
    w0 = 20*wavelength # width of the CSP
    # Discretization
    dz = 100*wavelength
    dx = wavelength/2
    Nx = int(xmax/dx)
    print(Nx)
    Nz = int(zmax/dz)
    print(Nz)
    Napo = int(Nx)
    X = np.linspace(0, xmax, Nx)
    Z = np.linspace(0, zmax, Nz)
    x0, theta0 = xs, 1
    z0 = 0

    u, norm1 = CSP(zs, xs, w0, 0, k0, dx, Nx)
    theta0_rad = np.deg2rad(theta0)
    kx_tilt = k0 * np.sin(theta0_rad)
    kz_tilt = k0 * np.cos(theta0_rad)

    # Propagation with SSF
    # Defining the apodisation layer
    A = PMLEdgesUpDown(dx, Nx, Napo, slope=0.8)
    # Defining the scattering operator
    P = propa_FS_narrow_discrete(k0,dz,dx,Nx+Napo+Napo)

    # u : faisceau initial spatial
    u_tilt = u * np.exp(-1j * kx_tilt * X)

    N0 = 500
    H = 7350.0

    n_x = n_CRPL(Z,N0,H)

    # réplication selon l'axe transverse car propagation selon z
    Re = 6375e3
    n_grid_CRPL = np.tile(n_x[None, :], (Nx, 1))  # shape (Nx, Nz)
    plt.figure()
    plt.imshow(n_grid_CRPL.T,aspect='auto',origin='lower')
    plt.colorbar()
    plt.show()
    z0, x0, th0, c0 = solve_ivp_ray_s(Z, X, n_grid_CRPL, x0,  0,theta0, ds_max=dz)

    u_tot = np.zeros((Nz, Nx), dtype=complex)
    u_tot_follow = np.zeros((Nz, Nx), dtype=complex)
    u_tot[0, :] = u_tilt[:Napo]
    u_tot_follow[0, :] = u[:Napo]
    u_tot_follow_c = np.zeros((Nz, Nx), dtype=complex)
    u_tot_follow_c[0, :] = u[:Napo]

    u0 = np.zeros(Napo + Nx + Napo, dtype='complex')
    u0[Napo:-Napo] = u_tilt
    ux = u0
    tmp =  n_grid_CRPL[:, 0]
    for iz in range(Nz):
        # Standard SSF
        ntot = np.zeros(Napo + Nx + Napo)
        ntot[Napo:-Napo] = n_grid_CRPL[:, iz]
        ntot[-Napo:] = n_grid_CRPL[-1, iz]
        ntot[:Napo] = n_grid_CRPL[0, iz]


        L = phasescreennarrow(dz, ntot, k0)
        U = FFT(L * ux)
        Uxdx = P * U
        uxdx = IFFT(Uxdx)
        ux = A * L * uxdx
        u_tot[iz, :] = ux[Napo:-Napo]

    u0 = np.zeros(Napo + Nx + Napo, dtype='complex')
    u0[Napo:-Napo] = u
    ux = u0
    z_f = 0
    n_interp2d = RegularGridInterpolator((X, Z), n_grid_CRPL, bounds_error=False, fill_value=None)

    for iz in range(Nz):
        # Follow the ray SSF
        X_center = X[Nx // 2]

        # global coordinates of local window
        X_global = X + (x0[iz] - X_center)

        # ncol = n_grid_CRPL[:, iz]
        #
        # f_interp = interp1d(
        #     X,
        #     ncol,
        #     kind='linear',
        #     bounds_error=False,
        #     fill_value=(ncol[0], ncol[-1])
        # )
        #
        # ntot[Napo:-Napo] = f_interp(X_global)

        pts = np.stack([X_global, np.full_like(X_global, z0[iz])], axis=-1)
        ntot[Napo:-Napo] = n_interp2d(pts)
        ntot[:Napo] = ntot[Napo]
        ntot[-Napo:] = ntot[-Napo - 1]

        # Propagate
        L = phasescreennarrow(dz, ntot, k0)
        U = FFT(L * ux)
        Uxdx = P * U
        uxdx = IFFT(Uxdx)
        ux = A * L * uxdx
        u_tot_follow[iz, :] = ux[Napo:-Napo]

        z_f += dz

    u0 = np.zeros(Napo + Nx + Napo, dtype='complex')
    u0[Napo:-Napo] = u
    ux = u0
    z_f = 0
    for iz in range(Nz):
        # Follow the ray SSF
        X_center = X[Nx // 2]

        # global coordinates of local window
        X_global = X + (x0[iz] - X_center)

        ncol = n_grid_CRPL[:, iz]

        f_interp = interp1d(
            X,
            ncol,
            kind='linear',
            bounds_error=False,
            fill_value=(ncol[0], ncol[-1])
        )

        ntot[Napo:-Napo] = f_interp(X_global)

        ntot[:Napo] = ntot[Napo]
        ntot[-Napo:] = ntot[-Napo - 1]


        # Propagate
        L = phasescreennarrow(dz, ntot, k0)
        U = FFT(L * ux)
        P_curv = discrete_curv_propa(k0,dx,dz,Nx+Napo+Napo,c0[iz])
        Uxdx = P * P_curv * U
        uxdx = IFFT(Uxdx)
        ux = A * L * uxdx
        u_tot_follow_c[iz, :] = ux[Napo:-Napo]

        z_f += dz

    # Pour u_tot (sans ray-following)
    X_centered = X - X[Nx // 2]

    X_shifted_tot = X_centered[np.newaxis, :]  # Pas de décalage, car pas de ray-following
    Z_plot_tot = Z[:, np.newaxis]
    u_db_tot = 20 * np.log10(np.abs(u_tot) + 1e-15)
    vmax = np.max(u_db_tot) + 1
    vmin = vmax - 50

    # Pour u_tot_follow (avec ray-following)
    X_shifted_follow = X_centered[np.newaxis, :] + x0[:, np.newaxis]
    Z_plot_follow = Z[:, np.newaxis]
    u_db_follow = 20 * np.log10(np.abs(u_tot_follow) + 1e-15)
    ph_u= np.angle(u_tot)
    ph_u_follow = np.angle(u_tot_follow)

    # Affichage comparatif
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Sans ray-following
    im1 = ax1.pcolormesh(X_shifted_tot, Z_plot_tot, u_db_tot,
                         shading='nearest', cmap='jet', vmin=vmin, vmax=vmax)
    ax1.set_title("Usual SSF")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("z [m]")
    fig.colorbar(im1, ax=ax1)

    # Avec ray-following
    im2 = ax2.pcolormesh(X_shifted_follow, Z_plot_follow, u_db_follow,
                         shading='nearest', cmap='jet', vmin=vmin, vmax=vmax)

    ax2.plot(x0, z0, 'w-', linewidth=2)  # Trajectoire du rayon
    ax2.set_title("Ray-following SSF")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("z [m]")
    plt.show()



