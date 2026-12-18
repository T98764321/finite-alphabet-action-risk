#!/usr/bin/env python3
"""Random-direction shell audit of separation and Lyapunov-alignment conditions.

For each spectral radius R, draw A=(G+G.T)/2, where G has iid N(0,1)
entries, and set H=H0+R*A/||A||_2. This is shell sampling, not a uniform-volume
estimate over an operator-norm ball. The three directions are recomputed from
the ordered eigenvectors of each H; r, delta, rho are fixed at nominal values.
"""
import csv, math
import numpy as np
H0=np.array([[3.0,1.2,0.6],[1.2,2.0,0.7],[0.6,0.7,1.0]])
r=math.sqrt(1.52); delta=0.01; rho=0.02
RADII=(0.01,0.05,0.10,0.25,0.50,1.00,1.50)
N=20000; SEED=20261211

def assess(H):
    lam=np.linalg.eigvalsh(H)
    if np.any(lam<=0): return 'nonpositive', None, None
    if np.min(np.diff(lam))<=1e-10: return 'nonsimple', None, None
    beta=1.0-1.0/(2.0*np.sqrt(lam)); b=float(np.max(np.abs(beta)))
    s0=min(abs(beta[2]),math.sqrt(.25*beta[2]**2+.75*beta[1]**2))
    s1=min(math.sqrt(2.25*beta[2]**2+.75*beta[1]**2),math.sqrt(3.0)*abs(beta[1]))
    sep=np.array([1-b,rho-b*delta,r-delta-rho,r*math.sqrt(3)-2*delta,
                  r*s0-b*rho-rho,r*s0-b*delta-rho,r*s1-b*delta-rho])
    if np.min(sep)<=0: return 'separation_fail', sep, None
    gam=np.array([
        .5*(r*s0-b*rho)**2-.35*rho**2-.15,
        .5*(r*s1-b*delta)**2-.35*r**2-.15,
        .35*(r-delta)**2+.15-.5*b*b*r*r,
        .15-.5*b*b*max(rho,delta)**2,
    ])
    return ('joint_feasible' if np.min(gam)>0 else 'lyapunov_fail'), sep, gam

def main(out='results/H_family_random_audit.csv'):
    rng=np.random.default_rng(SEED); rows=[]
    for R in RADII:
        cnt={k:0 for k in ('nonpositive','nonsimple','separation_fail','lyapunov_fail','joint_feasible')}
        gamma_fail=np.zeros(4,dtype=int); sep_n=0
        for _ in range(N):
            G=rng.normal(size=(3,3)); A=(G+G.T)/2
            H=H0+R*A/np.linalg.norm(A,2)
            status,sep,gam=assess(H); cnt[status]+=1
            if status in ('lyapunov_fail','joint_feasible'):
                sep_n+=1
                gamma_fail += (gam<=0)
        sep_ok=cnt['lyapunov_fail']+cnt['joint_feasible']
        row={'spectral_radius':R,'samples':N,
             'nonpositive_count':cnt['nonpositive'],'nonsimple_count':cnt['nonsimple'],
             'separation_fail_count':cnt['separation_fail'],
             'lyapunov_fail_given_separation_count':cnt['lyapunov_fail'],
             'joint_feasible_count':cnt['joint_feasible'],
             'separation_feasible_fraction':sep_ok/N,
             'joint_feasible_fraction':cnt['joint_feasible']/N,
             'lyapunov_alignment_given_separation_fraction':cnt['joint_feasible']/sep_ok if sep_ok else float('nan'),
             'gamma_center_external_fail_count':int(gamma_fail[0]),
             'gamma_external_external_fail_count':int(gamma_fail[1]),
             'gamma_exceptional_fail_count':int(gamma_fail[2]),
             'gamma_correct_fail_count':int(gamma_fail[3])}
        rows.append(row); print(row)
    with open(out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote',out)
if __name__=='__main__': main()
