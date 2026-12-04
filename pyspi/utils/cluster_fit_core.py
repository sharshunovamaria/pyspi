import math

import numpy as np
from numba import njit

from pyspi.utils.response.spi_drm import SPIDRM


@njit(fastmath=True)
def b_maxL_1_flat(m_row, t, C_row):
    n = m_row.shape[0]
    eps = 1e-12
    s0 = 0.0
    for i in range(n):
        s0 += C_row[i] / (m_row[i] + eps)
    f0 = s0 - t * n
    if f0 <= 0.0:
        return 0.0
    lo = 0.0
    hi = 1.0
    for _ in range(60):
        s = 0.0
        for i in range(n):
            s += C_row[i] / (m_row[i] + hi + eps)
        if (s - t * n) < 0.0:
            break
        hi *= 2.0

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = 0.0
        for i in range(n):
            s += C_row[i] / (m_row[i] + mid + eps)
        if (s - t * n) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(fastmath=True)
def b_maxL_n(m, t, C, n_p):
    eps = 1e-12
    t_tot = 0.0
    for i in range(n_p):
        t_tot += t[i]
    s0 = 0.0
    for i in range(n_p):
        s0 += C[i] / (m[i] + eps)
    if (s0 - t_tot) <= 0.0:
        return 0.0
    lo = 0.0
    hi = 1.0
    for _ in range(200):
        s = 0.0
        for i in range(n_p):
            s += C[i] / (m[i] + hi + eps)
        if (s - t_tot) < 0.0:
            break
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        s = 0.0
        for i in range(n_p):
            s += C[i] / (m[i] + mid + eps)
        if (s - t_tot) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(fastmath=True)
def logLcore(
    spec_binned,
    pointings,
    dets,
    resp_mats,
    num_sources,
    t_elapsed,
    counts,
):
    logL = 0
    for p_i in range(len(pointings)):
        for d_i in range(len(dets[p_i])):
            n_p = len(pointings[p_i])
            m = np.zeros((n_p, len(resp_mats[p_i][0][0][0, 0, :])))
            t_b = np.zeros(n_p)
            for t_i in range(n_p):
                t_b[t_i] = t_elapsed[p_i][t_i][d_i]
            C_b = np.zeros(n_p)
            for s_i in range(num_sources):
                for m_i in range(n_p):
                    m[m_i, :] += np.dot(
                        spec_binned[s_i, :], resp_mats[p_i][s_i][m_i][d_i]
                    )
            if n_p == 1:
                m_row = m[0, :]
                t = t_b[0]
                n_bins = m_row.shape[0]
                C_row = np.zeros(n_bins)
                for e_i in range(n_bins):
                    C_row[e_i] = counts[p_i][0][d_i, e_i]
                b = b_maxL_1_flat(m_row, t, C_row)
                for e_i in range(n_bins):
                    logL += C_row[e_i] * math.log(t * (m_row[e_i] + b) + 1e-300) - t * (
                        m_row[e_i] + b
                    )
                continue
            for e_i in range(len(m[0])):
                m_b = m[:, e_i]
                for C_i in range(n_p):
                    C_b[C_i] = counts[p_i][C_i][d_i, e_i]
                if n_p in (2, 3, 4):
                    b = b_maxL_n(m_b, t_b, C_b, n_p)
                else:
                    return 0.0
                for m_i in range(n_p):
                    rate = t_elapsed[p_i][m_i][d_i] * (m[m_i, e_i] + b)
                    logL += counts[p_i][m_i][d_i, e_i] * math.log(rate + 1e-300) - rate
    return logL


def generate_resp_mat(rmfs, len_dets, len_ebs, len_emod, ra, dec):
    sds = np.empty(0)
    for d in range(len_dets):
        sd = SPIDRM(rmfs[d], ra, dec)
        sds = np.append(sds, sd.matrix.T)
    return sds.reshape((len_dets, len_emod - 1, len_ebs - 1))


@njit
def powerlaw_binned_spectrum(energy_bins, spectrum):
    assert np.amin(energy_bins) > 0, "All energy bin values must be greater 0"
    assert np.amin(spectrum) > 0, "All spectrum values must be greater 0"
    B = np.log(spectrum[1:] / spectrum[:-1]) / np.log(
        energy_bins[1:] / energy_bins[:-1]
    )
    A = spectrum[:-1] / (energy_bins[:-1] ** B)
    C = B + 1.0
    C[np.abs(C) < 1e-7] = 0
    regular = np.nonzero(C)[0]
    non_regular = []
    for i in range(len(energy_bins) - 1):
        if i not in regular:
            non_regular.append(i)
    non_regular = np.array(non_regular)
    binned_spectrum = np.zeros(len(energy_bins) - 1)
    binned_spectrum[regular] = (
        A[regular]
        / (C[regular])
        * (
            energy_bins[regular + 1] ** (C[regular])
            - energy_bins[regular] ** (C[regular])
        )
    )
    binned_spectrum[non_regular] = A[non_regular] * (
        np.log(energy_bins[non_regular + 1]) - np.log(energy_bins[non_regular])
    )

    return binned_spectrum
