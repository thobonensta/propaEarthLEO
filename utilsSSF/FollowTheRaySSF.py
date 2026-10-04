import numpy as np
from utilsSpace.phaseScreen import phasescreennarrow
from utilsSpace.apodisation import PMLEdgesUpDown
from utilsSSF.propaFreeSpace import propa_FS_narrow_discrete, discrete_curv_propa
from utilsRay.RayTrace import solve_ivp_ray_s
from utilsSSF.transform import IFFT, FFT
from tqdm import tqdm
from scipy.interpolate import interp1d

def FollowTheRaySSF(u0,z0,x0,theta0,k0,n_grid,dz,dx,Nz,Nx,Z,X,Napo,curv=False,eps=1e-8):
    u_tot_follow = np.zeros((Nz, Nx), dtype=complex)
    u_tot_follow[0, :] = u0[:Napo]

    P = propa_FS_narrow_discrete(k0, dz, dx, Nx + Napo + Napo)
    A = PMLEdgesUpDown(dz, Nx, Napo, slope=0.8)

    zRay, xRay, th0, cRay = solve_ivp_ray_s(Z, X, n_grid, x0, z0, theta0, ds_max=dz)

    ux = u0

    z_f = 0
    tmp = n_grid[:, 0]
    for iz in tqdm(range(Nz)):
        ntot = np.zeros(Napo + Nx + Napo)

        # Follow the ray SSF
        X_center = X[Nx // 2]
        X_shifted = X + (xRay[iz] - X_center)  # center propagation window on ray
        ncol = n_grid[:, iz]

        f_interp = interp1d(X_shifted, ncol, kind='linear',bounds_error = False, fill_value=(ncol[0], ncol[-1]))
        ntot[Napo:-Napo] = f_interp(X)  # interpolate onto the local window

        ntot[:Napo] = ntot[Napo]
        ntot[-Napo:] = ntot[-Napo - 1]

        if np.linalg.norm(tmp - ncol) > eps:
            n1, n2 = np.mean(tmp), np.mean(ncol)
            theta1_rad = np.deg2rad(theta0)
            sin_theta2 = n1 * np.sin(theta1_rad) / n2
            theta2_rad = np.arcsin(sin_theta2)
            # TE Fresnel transmission coefficient at oblique incidence
            T_fresnel = (2 * n1 * np.cos(theta1_rad)) / (n1 * np.cos(theta1_rad) + n2 * np.cos(theta2_rad))
            ux = T_fresnel * ux
            tmp = ncol

        # Propagate
        L = phasescreennarrow(dz, ntot, k0)
        U = FFT(L * ux)
        if not curv:
            P_curv = discrete_curv_propa(k0,dz,dx,Nx+Napo+Napo,cRay[iz])
            Uxdx =  P * P_curv * U
        else:
            Uxdx = P * U
        uxdx = IFFT(Uxdx)
        ux = A * L * uxdx
        u_tot_follow[iz, :] = ux[Napo:-Napo]
        z_f += dz

    return u_tot_follow, z_f, zRay,xRay


