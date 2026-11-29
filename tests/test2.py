#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 17 19:42:26 2026

@author: hangel
"""

import numpy as np
import fastrspolar as prs                      # python/polar_rs.py + _polar_rs.pyd
import matplotlib.pyplot as plt
#from Pol2Cart import Pol2Cart

lam = 0.5e-6; k = 2*np.pi/lam
a, z, R = 5e-3, 100e-3, 2e-3                # pupil radius, distance, ring radius

def pupil(rho, phi):                        # E0 = A exp(ikΦ), Φ = -(r0 + OPD)
    r0  = np.sqrt((rho - R)**2 + z**2)      # ring-focus reference wave
    opd = 2*lam*(rho/a)**3*np.sin(phi)      # 5 waves of coma
    return np.exp(-1j*k*(r0 + opd))

ro  = R + np.linspace(-50e-6, 50e-6, 1000)
phi = np.linspace(0, 2*np.pi, 720, endpoint=False)


rho, w = prs.gauss_legendre(a, prs.suggest_n_rho(a, z, lam, ro.max()))

U = prs.field(pupil, rho, w, ro, phi, z, lam, nmax=100)     # (1000, 720) complex
I = np.abs(U)**2


#Ic = Pol2Cart(I,1)

#plt.imshow(Ic,cmap = "CMRmap")