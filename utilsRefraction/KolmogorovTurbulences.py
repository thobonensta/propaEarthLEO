import numpy as np

def generate_dn_vonKarman_spectral(Ntot,dz,dx,Cn2,L0):

    kx = 2 * np.pi * np.fft.rfftfreq(Ntot,d=dx)

    kappa0 = 2 * np.pi / L0

    S = ((6 * np.pi / 5)* 0.033* Cn2* (kx**2 + kappa0**2)**(-5 / 6))

    dkappa = 2 * np.pi / (Ntot * dx)

    Nf = len(kx)

    noise = (np.random.normal(size=Nf)+ 1j * np.random.normal(size=Nf)) / np.sqrt(2)

    # DC réel
    noise[0] = np.random.normal()

    # Nyquist réel
    if Ntot % 2 == 0:
        noise[-1] = np.random.normal()

    amp = np.sqrt(S * dkappa / (2 * np.pi))

    dn = Ntot * np.fft.irfft(amp * noise,n=Ntot)

    return dn

def build_C_tilde_vonKarman(Cn2, L0, Ntot, dx):

    k_axis = np.fft.fftfreq(Ntot,d=dx / (2 * np.pi))

    # Transformation C_W(y) = C(2y)
    L0_eff = L0 / 2
    Cn2_eff = 2**(2/3) * Cn2

    return ((6 * np.pi / 5)* 0.033* Cn2_eff* (k_axis**2+ (2*np.pi/L0_eff)**2)**(-5/6))