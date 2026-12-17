#!/usr/bin/env python3
"""Held-out validation of source--action risk predictions against realized drift.

Fresh independent seed/codebook clusters 240--279. Reproduces the documented
(16,4,4) nested codebook, source law, erasure scenarios, and frozen lambda_L=.5
selector. For each source block, computes exact packet-law predictions before
sampling packet outcomes, then estimates realized pair risk and realized
one-step Lyapunov excess drift using independent packet/state/noise replays.
The study evaluates one-step prediction under the prescribed source-conditioned
sampling law; trajectory-level performance is measured separately.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

H = np.array([[3.0,1.2,0.6],[1.2,2.0,0.7],[0.6,0.7,1.0]],float)
r = math.sqrt(1.52); delta=0.01; rho=0.02; sigma_y=0.005
N_VALUES=(24,48,96)
SCENARIOS={"none":(0.,0.,0.),"mild_progressive":(0.05,0.10,0.20),"base_loss_stress":(0.25,0.10,0.05)}
ALLOC=(16,4,4); d_child=.15; d_grand=.05; M_FLAT=256
LAMBDA=.5

def geometry():
    vals,vecs=np.linalg.eigh(H)
    B=(vecs*(1/np.sqrt(vals)))@vecs.T
    B=np.eye(3)-.5*B
    v2,v3=vecs[:,1],vecs[:,2]
    w=np.stack([v3,-.5*v3+math.sqrt(3)/2*v2,-.5*v3-math.sqrt(3)/2*v2])
    centers=r*w
    actions=np.vstack([np.zeros(3),(B@centers.T).T])
    return B,w,centers,actions

def mutate(parent,d,rng):
    child=parent.copy(); mask=rng.random(parent.shape)<d
    alt=rng.integers(0,3,size=parent.shape)
    child[mask]=(alt+(alt>=parent))[mask]
    return child

def codebooks(n,rng):
    m0,m1,m2=ALLOC
    base=rng.integers(0,4,size=(m0,n),dtype=np.int8)
    child=np.empty((m0,m1,n),np.int8); grand=np.empty((m0,m1,m2,n),np.int8)
    for i in range(m0):
        for j in range(m1):
            child[i,j]=mutate(base[i],d_child,rng)
            for k in range(m2): grand[i,j,k]=mutate(child[i,j],d_grand,rng)
    # The continuous-selector study uses the augmented candidate set: all 256
    # generated nested paths plus one designated all-zero path.
    b=np.broadcast_to(base[:,None,None,:],(m0,m1,m2,n)).reshape(-1,n)
    c=np.broadcast_to(child[:,:,None,:],(m0,m1,m2,n)).reshape(-1,n)
    g=grand.reshape(-1,n)
    b=np.vstack([b,np.zeros((1,n),np.int8)])
    c=np.vstack([c,np.zeros((1,n),np.int8)])
    g=np.vstack([g,np.zeros((1,n),np.int8)])
    return b,c,g

def risk_matrix(B,w,centers,actions):
    # Exact source-conditioned expected one-step excess drift.
    c=np.vstack([np.zeros(3), (r-delta/2)*w])
    rad=np.array([rho,delta/2,delta/2,delta/2])
    L=np.zeros((4,4))
    for s in range(4):
        for j in range(4):
            L[s,j]=.5*(np.sum((actions[j]-B@c[s])**2)-np.sum((actions[s]-B@c[s])**2))
    return L,c,rad

def sample_state(src,rng,w):
    # src shape (...,); return shape (...,3), uniform in the prescribed balls.
    shape=src.shape
    z=rng.normal(size=shape+(3,)); z/=np.linalg.norm(z,axis=-1,keepdims=True)
    u=rng.random(shape)**(1/3)
    out=np.empty(shape+(3,),float)
    mask=src==0
    out[mask]=rho*u[mask,None]*z[mask]
    for s in (1,2,3):
        m=src==s
        out[m]=(r-delta/2)*w[s-1]+(delta/2)*u[m,None]*z[m]
    return out

def path_predictions(src,b,c,g,q,L):
    q0,q1,q2=q
    om=np.array([q0,(1-q0)*q1,(1-q0)*(1-q1)*q2,(1-q0)*(1-q1)*(1-q2)])
    # Shape: candidate x source position.
    recs=(np.zeros_like(b),b,c,g)
    D=np.zeros((len(b),len(src))); R=np.zeros_like(D)
    for k,rec in enumerate(recs):
        D+=om[k]*(rec!=src[None,:])
        R+=om[k]*L[src[None,:],rec]
    return D.mean(axis=1),R.mean(axis=1),om

def decode_path(path_idx, outcome, b,c,g):
    # outcome codes: 0=fallback, 1=base, 2=child, 3=grandchild
    j=np.zeros(outcome.shape,dtype=np.int8)
    j[outcome==1]=b[path_idx,outcome==1]
    j[outcome==2]=c[path_idx,outcome==2]
    j[outcome==3]=g[path_idx,outcome==3]
    return j

def flat_prediction(src,flat,qflat,L):
    rec=flat[int(np.argmax((flat==src[None,:]).sum(axis=1)))].copy()
    p=np.mean(L[src,rec])*(1-qflat)+np.mean(L[src,np.zeros_like(src)])*qflat
    d=np.mean(src!=rec)*(1-qflat)+np.mean(src!=0)*qflat
    return rec,float(d),float(p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('action_risk_predictive_validation'))
    ap.add_argument('--clusters',type=int,default=40)
    ap.add_argument('--blocks',type=int,default=100)
    ap.add_argument('--replays',type=int,default=20)
    ap.add_argument('--bootstrap',type=int,default=4000)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    B,w,centers,actions=geometry(); L,_,_=risk_matrix(B,w,centers,actions)
    rows=[]
    for seed in range(240,240+args.clusters):
      for n in N_VALUES:
        # Distinct deterministic streams by seed and block length.
        srng=np.random.default_rng(1100000+10007*seed+101*n)
        crng=np.random.default_rng(1200000+10007*seed+103*n)
        frng=np.random.default_rng(1300000+10007*seed+107*n)
        erng=np.random.default_rng(1400000+10007*seed+109*n)
        yrng=np.random.default_rng(1500000+10007*seed+113*n)
        nrng=np.random.default_rng(1600000+10007*seed+127*n)
        b,c,g=codebooks(n,crng)
        flat=frng.integers(0,4,size=(M_FLAT,n),dtype=np.int8)
        # One independent source block per condition/block index.
        for scenario,q_tuple in SCENARIOS.items():
          q=np.asarray(q_tuple,float)
          q0,q1,q2=q
          qflat=(math.ceil(math.log2(16))*q0+math.ceil(math.log2(4))*q1+math.ceil(math.log2(4))*q2)/8
          for block in range(args.blocks):
            src=srng.integers(0,4,size=n,dtype=np.int8)
            D,Risk,_=path_predictions(src,b,c,g,q,L)
            idx_cont=int(np.argmin(D+LAMBDA*Risk))
            idx_ham=int(np.argmin(D))
            # The flat arm is a one-packet, matched offered-bit comparator.
            flat_idx=int(np.argmax((flat==src[None,:]).sum(axis=1)))
            flat_rec=flat[flat_idx]
            pred_flat=(1-qflat)*np.mean(L[src,flat_rec])+qflat*np.mean(L[src,0])
            pred_flat_d=(1-qflat)*np.mean(src!=flat_rec)+qflat*np.mean(src!=0)
            pred_map={
              'continuous':(float(Risk[idx_cont]),float(D[idx_cont]),idx_cont),
              'hamming':(float(Risk[idx_ham]),float(D[idx_ham]),idx_ham),
              'flat':(float(pred_flat),float(pred_flat_d),-1)}
            # Vectorized common-random-number replays across all arms.
            u=erng.random((args.replays,n,3))
            received0=u[:,:,0]>=q0
            received1=u[:,:,1]>=q1
            received2=u[:,:,2]>=q2
            outcome=np.zeros((args.replays,n),dtype=np.int8)
            outcome[received0 & ~received1]=1
            outcome[received0 & received1 & ~received2]=2
            outcome[received0 & received1 & received2]=3
            src_rep=np.broadcast_to(src.astype(int),(args.replays,n))
            y=sample_state(src_rep,yrng,w)
            xi=nrng.normal(0.,sigma_y,size=(args.replays,n,3))
            base_term=-(y@B.T)+xi
            z_correct=actions[src_rep]+base_term
            v_correct=.5*np.sum(z_correct*z_correct,axis=2)
            realized={}
            for arm,(pred,dist,pi) in pred_map.items():
              if arm=='flat':
                got=u[:,:,0]>=qflat
                applied=np.where(got,flat_rec[None,:],0).astype(np.int8)
              else:
                applied=np.zeros((args.replays,n),dtype=np.int8)
                applied[outcome==1]=b[pi][None,:].repeat(args.replays,axis=0)[outcome==1]
                applied[outcome==2]=c[pi][None,:].repeat(args.replays,axis=0)[outcome==2]
                applied[outcome==3]=g[pi][None,:].repeat(args.replays,axis=0)[outcome==3]
              pair=float(np.mean(L[src_rep,applied]))
              z=actions[applied]+base_term
              v=.5*np.sum(z*z,axis=2)
              drift=float(np.mean(v-v_correct))
              realized[arm]=(pair,drift)
            for arm,(pred,dist,pi) in pred_map.items():
              rows.append({
                'seed_cluster':seed,'block_id':block,'N':n,'scenario':scenario,'arm':arm,
                'candidate_id':str(pi),'predicted_pair_risk':pred,
                'realized_pair_risk':realized[arm][0],
                'realized_one_step_excess_drift':realized[arm][1],
                'predicted_distortion':dist,'erasure_replays':args.replays,
                'lambda_L':LAMBDA if arm=='continuous' else (0. if arm=='hamming' else np.nan),
              })
    df=pd.DataFrame(rows); df.to_csv(args.out/'block_level_validation.csv',index=False)
    # Seed-cluster aggregate summaries and cluster bootstrap intervals.
    agg=(df.groupby(['seed_cluster','N','scenario','arm'],as_index=False)
           .agg(predicted_pair_risk=('predicted_pair_risk','mean'),
                realized_pair_risk=('realized_pair_risk','mean'),
                realized_one_step_excess_drift=('realized_one_step_excess_drift','mean'),
                predicted_distortion=('predicted_distortion','mean')))
    agg.to_csv(args.out/'seed_level_validation.csv',index=False)
    rng=np.random.default_rng(20261211); summaries=[]
    for keys,gp in agg.groupby(['N','scenario','arm']):
      x=gp['predicted_pair_risk'].to_numpy(); y=gp['realized_pair_risk'].to_numpy(); z=gp['realized_one_step_excess_drift'].to_numpy()
      clusters=gp.seed_cluster.to_numpy(); boots=[]
      for _ in range(args.bootstrap):
        ii=rng.integers(0,len(clusters),size=len(clusters))
        boots.append([np.mean(y[ii]-x[ii]),np.mean(z[ii]-x[ii]),np.mean(y[ii]),np.mean(z[ii])])
      boots=np.asarray(boots); lo,hi=np.quantile(boots[:,:2],[.025,.975],axis=0)
      ncl=len(gp)
      summaries.append({'N':keys[0],'scenario':keys[1],'arm':keys[2],
        'clusters':ncl,'mean_predicted_pair_risk':float(x.mean()),
        'mean_realized_pair_risk':float(y.mean()),
        'mean_realized_physical_excess_drift':float(z.mean()),
        'pair_minus_prediction':float(np.mean(y-x)),
        'pair_residual_ci_low':float(lo[0]),'pair_residual_ci_high':float(hi[0]),
        'physical_minus_prediction':float(np.mean(z-x)),
        'physical_residual_ci_low':float(lo[1]),'physical_residual_ci_high':float(hi[1]),
        'physical_to_prediction_ratio':float(z.mean()/x.mean()) if x.mean()!=0 else np.nan})
    pd.DataFrame(summaries).to_csv(args.out/'calibration_summary.csv',index=False)
    meta={'seed_clusters':args.clusters,'seed_range':[240,239+args.clusters],
      'blocks_per_cluster_condition':args.blocks,'packet_state_noise_replays_per_block':args.replays,
      'N_values':N_VALUES,'scenarios':SCENARIOS,'lambda_L_frozen':LAMBDA,
      'codebook_allocation':ALLOC,'d_child':d_child,'d_grandchild':d_grand,
      'candidate_set':'256 generated nested paths plus one all-zero path (257 candidates), following the continuous-selector study description',
      'source_law':'iid Uniform{0,1,2,3}',
      'physical_validation':'sample state uniformly from source-conditioned balls and Gaussian noise; compare realized Delta V under applied action to correct-action Delta V on the same state/noise draw',
      'inference_unit':'seed/codebook cluster','bootstrap_replicates':args.bootstrap,
      'scope':'prescribed-source-law one-step prediction validation; trajectory-level performance is assessed in the separate closed-loop study',
      'risk_matrix':L.tolist()}
    (args.out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2)); print(pd.DataFrame(summaries).to_string(index=False))

if __name__=='__main__': main()
