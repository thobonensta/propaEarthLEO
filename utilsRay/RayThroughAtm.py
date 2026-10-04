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
from scipy.integrate import solve_ivp

# -----------------------------
# Analytic spherically symmetric refractive index
# -----------------------------
def n_r_f(r, f):
    R_e = 6371.0
    N0 = 330.0
    h0 = 7.35
    H_tropo = 20.0
    N_m = 1e12
    r_m = R_e + 300
    H = 50.0
    H_iono = 1000.0
    delta = 5.0

    # Prevent r below surface
    r = max(r, R_e)

    # Troposphere
    arg_tropo = -(r - R_e)/h0
    #arg_tropo = np.clip(arg_tropo, -700, 700)  # safe for exp
    n_tropo = 1.0 + N0 * 1e-6 * np.exp(arg_tropo)
    dn_tropo_dr = - (N0 * 1e-6 / h0) * np.exp(arg_tropo)

    # Ionosphere (Chapman layer)
    arg_iono = -(r - r_m)/H
    #arg_iono = np.clip(arg_iono, -700, 700)
    Ne = N_m * np.exp(1 - arg_iono - np.exp(arg_iono))
    n_iono = 1.0 - 40.3 * Ne / f**2
    dNe_dr = Ne * (np.exp(arg_iono)/H - 1/H)
    dn_iono_dr = - 40.3 / f**2 * dNe_dr

    n_space = 1.0
    dn_space_dr = 0.0

    # Smooth weights
    w_tropo = 0.5 * (1 - np.tanh((r - (R_e + H_tropo))/delta))
    w_iono  = 0.5 * (np.tanh((r - (R_e + H_tropo))/delta) - np.tanh((r - (R_e + H_iono))/delta))
    w_space = 0.5 * (1 + np.tanh((r - (R_e + H_iono))/delta))

    dw_tropo = -0.5 / delta * (1 - np.tanh((r - (R_e + H_tropo))/delta)**2)
    dw_iono  = 0.5 / delta * ((1 - np.tanh((r - (R_e + H_tropo))/delta)**2) -
                               (1 - np.tanh((r - (R_e + H_iono))/delta)**2))
    dw_space = 0.5 / delta * (1 - np.tanh((r - (R_e + H_iono))/delta)**2)

    # Combine
    n = n_tropo*w_tropo + n_iono*w_iono + n_space*w_space
    dn_dr = dn_tropo_dr*w_tropo + n_tropo*dw_tropo + dn_iono_dr*w_iono + n_iono*dw_iono + dn_space_dr*w_space + n_space*dw_space
    dlnn_dr = dn_dr / n

    return n, dlnn_dr


# -----------------------------
# RK45 ray tracing with domain stopping
# -----------------------------
def solve_ivp_ray_s_analytic(f, x0=0.0, z0=0.0, theta0_deg=0.0, ds_max=100,
                             x_bounds=(-1000,1000), z_bounds=(0,1200)):
    """
    Ray tracing in 2D with analytic n(r,f) and stop when leaving domain
    x_bounds: tuple (xmin, xmax)
    z_bounds: tuple (zmin, zmax)
    """
    theta0 = np.deg2rad(theta0_deg)

    def rhs(s, y):
        x, z, th = y
        r = np.sqrt(x ** 2 + z ** 2)
        n, dlnn_dr = n_r_f(r, f)

        # Safe projection
        eps = 1e-6
        if r < eps:
            dn_dx = 0.0
            dn_dz = 0.0
        else:
            dn_dx = dlnn_dr * (x / r)
            dn_dz = dlnn_dr * (z / r)

        dx_ds = np.sin(th)
        dz_ds = np.cos(th)
        dtheta_ds = dn_dx * np.cos(th) - dn_dz * np.sin(th)
        return [dx_ds, dz_ds, dtheta_ds]

    # Event functions to stop when leaving domain
    def event_x_min(s, y):
        return y[0] - x_bounds[0]
    def event_x_max(s, y):
        return x_bounds[1] - y[0]
    def event_z_min(s, y):
        return y[1] - z_bounds[0]
    def event_z_max(s, y):
        return z_bounds[1] - y[1]

    # Make events terminate integration
    for ev in [event_x_min, event_x_max, event_z_min, event_z_max]:
        ev.terminal = True

    s_span = (0, 5000.0)  # Maximum arc length guess
    sol = solve_ivp(rhs, s_span, [x0, z0, theta0],
                    max_step=ds_max, rtol=1e-10, atol=1e-12,
                    events=[event_x_min, event_x_max, event_z_min, event_z_max])

    # Curvature along the ray
    curvature = np.zeros_like(sol.t)
    eps = 1e-6  # small value to avoid division by zero
    for i, (x, z, th) in enumerate(zip(sol.y[0], sol.y[1], sol.y[2])):
        r = np.sqrt(x ** 2 + z ** 2)
        n, dlnn_dr = n_r_f(r, f)

        r_safe = max(r, eps)
        dn_dx = dlnn_dr * (x / r_safe)
        dn_dz = dlnn_dr * (z / r_safe)

        curvature[i] = dn_dx * np.cos(th) - dn_dz * np.sin(th)

    return sol.y[1], sol.y[0], sol.y[2], curvature  # z, x, theta, curvature

# -----------------------------
# Example usage and plotting
# -----------------------------
if __name__ == "__main__":
    # Ray parameters
    f = 3e9          # 3 GHz
    x0, z0 = 10.0, 100.0
    theta0_deg = 80.0
    ds_max = 10

    # Domain limits
    x_bounds = (-1000,1000)
    z_bounds = (0,1200)

    # Solve ray
    z_ray, x_ray, theta_ray, curvature = solve_ivp_ray_s_analytic(
        f, x0, z0, theta0_deg, ds_max, x_bounds, z_bounds
    )

    # Straight line for comparison
    theta0 = np.deg2rad(theta0_deg)
    s_max = np.sqrt(x_ray[-1]**2 + z_ray[-1]**2)
    s_line = np.linspace(0, s_max, 500)
    x_line = x0 + s_line * np.sin(theta0)
    z_line = z0 + s_line * np.cos(theta0)

    # Plot
    fig, ax1 = plt.subplots(figsize=(10,6))
    ax1.plot(x_line, z_line, 'k--', label='Straight line (no refraction)')
    ax1.plot(x_ray, z_ray, 'b', label='Ray with refraction')
    ax1.set_xlabel('Horizontal distance x [km]')
    ax1.set_ylabel('Altitude z [km]')
    ax1.set_title('Ray propagation at 3 GHz with domain stopping')
    ax1.grid(True)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.plot(x_ray, curvature, 'r', label='Ray curvature')
    ax2.set_ylabel('Curvature [1/km]', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax2.legend(loc='upper right')

    plt.show()
