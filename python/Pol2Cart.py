# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 09:28:59 2025

@author: SG
"""
import numpy as np
import matplotlib.pyplot as plt
from findiff import Diff
from numpy import sqrt


def Pol2Cart(I_in,rmax):
    #axis: 0 -> r
    #axis: 1 -> phi
    r = np.linspace(0,rmax,I_in.shape[0])
    phi = np.linspace(0,2*np.pi,I_in.shape[1],endpoint = False)
    #rr,pp = np.meshgrid(r,phi)
    
    dr = r[1] - r[0]
    dphi = phi[1] - phi[0]
    
    d_dr = Diff(0, dr)
    d_dp = Diff(1, dphi)
    
    d2_dr2 = d_dr**2
    d2_dp2 = d_dp**2
    d2_drdp = d_dr*d_dp
    
    
    xy = np.linspace(-rmax,rmax,2*I_in.shape[0])
    xx,yy = np.meshgrid(xy,xy)
    r_cart = sqrt(xx**2 + yy**2)
    phi_cart = np.arctan2(yy,xx) + np.pi
    #plt.imshow(r_cart)
    
    #First order Taylor expansion
    #Taylor_1term = Diff(0,dr) + Diff(1,dphi)
    #Taylor_2term = Diff(0,dr)**2 + 2*Diff(0,dr)*Diff(1,d_phi) + Diff(1,d_phi)**2
    #dI_1 = Taylor_1term(I_in)
    

    #dIdr = d_dr(z)
    #dIdphi = d_dphi(z)
    dIdr = d_dr(I_in)
    dIdp = d_dp(I_in)
    
    d2Idr2 = d2_dr2(I_in)
    d2Idp2 = d2_dp2(I_in)
    d2Idrdp = d2_drdp(I_in)
    
    
    
    I_out = np.zeros_like(r_cart)*np.nan
    for ii in range(len(xy)):
        for jj in range(len(xy)):
            r_ij = r_cart[ii,jj]
            if r_ij < rmax:
                p_ij = phi_cart[ii,jj]
                
                uu = np.argmin(abs(r - r_ij))
                vv = np.argmin(abs(phi - p_ij))
                
                dr_ij = r_ij - r[uu]
                dp_ij = p_ij - phi[vv]
                
                I_out[ii,jj] = I_in[uu,vv] + dIdr[uu,vv]*dr_ij + dIdp[uu,vv]*dp_ij + 0.5*(d2Idr2[uu,vv]*dr_ij**2 + 2*d2Idrdp[uu,vv]*dr_ij*dp_ij + d2Idp2[uu,vv]*dp_ij**2)
            
    return I_out




def Cart2Pol(I_in,x,y,r_out,p_out):
    #axis: 0 -> r
    #axis: 1 -> phi
    #r_out: vector (nr,) - rho
    #p_out: vector (np,) - phi
    #pp_target,rr_target = np.meshgrid(p_out,r_out) # target coordinates
        
    dx = x[1] - x[0]
    dy = dx
    
    d_dx = Diff(1, dx)
    d_dy = Diff(0, dy)
    
    d2_dx2 = d_dx**2
    d2_dy2 = d_dy**2
    d2_dxdy = d_dx*d_dy
    


    dIdx = d_dx(I_in)
    dIdy = d_dy(I_in)
    
    d2Idx2 = d2_dx2(I_in)
    d2Idy2 = d2_dy2(I_in)
    d2Idxdy = d2_dxdy(I_in)
    
    
    
    I_out = np.zeros((len(r_out),len(p_out)))*np.nan
    for ii in range(len(r_out)):
        for jj in range(len(p_out)):
            
            #r_ij = r_cart[ii,jj]
            #if r_ij < rmax:
          x_ij = r_out[ii]*np.cos(p_out[jj])
          y_ij = r_out[ii]*np.sin(p_out[jj])
            
          uu = np.nanargmin(abs(x - x_ij))
          vv = np.nanargmin(abs(y - y_ij))
            
          dx_ij = -(x_ij - x[uu])
          dy_ij = -(y_ij - y[vv])
            
          if np.isfinite(dIdx[uu,vv]) and np.isfinite(dIdy[uu,vv]):
              I_out[ii,jj] = I_in[uu,vv] + dIdx[uu,vv]*dx_ij + dIdy[uu,vv]*dy_ij + 0.5*(d2Idx2[uu,vv]*dx_ij**2 + 2*d2Idxdy[uu,vv]*dx_ij*dy_ij + d2Idy2[uu,vv]*dy_ij**2)
          else: I_out[ii,jj] = np.nan
            
    return I_out
   