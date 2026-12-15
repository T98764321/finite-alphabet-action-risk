#!/usr/bin/env python3
"""Reproduce packet-outcome stage contributions for the continuous selector.

Uses the same deterministic seed streams, codebook construction, source blocks,
packet law, risk matrix, and frozen lambda as the independent action-risk
validation. No packet/state/noise replay is needed because this is an exact
pre-transmission expectation decomposition.
"""
from __future__ import annotations
import argparse, importlib.util, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
DEFAULT_VALIDATION_CODE = HERE / "run_action_risk_predictive_validation.py"

def load_validation(path: Path):
    spec = importlib.util.spec_from_file_location("action_risk_validation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import validation code: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation-code", type=Path, default=DEFAULT_VALIDATION_CODE)
    ap.add_argument("--out", type=Path, default=Path("selector_stage_decomposition.csv"))
    ap.add_argument("--clusters", type=int, default=40)
    ap.add_argument("--blocks", type=int, default=50)
    args = ap.parse_args()
    v = load_validation(args.validation_code)
    B, w, centers, actions = v.geometry()
    L, _, _ = v.risk_matrix(B, w, centers, actions)
    records=[]
    for seed in range(240, 240 + args.clusters):
        for n in v.N_VALUES:
            srng=np.random.default_rng(1100000+10007*seed+101*n)
            crng=np.random.default_rng(1200000+10007*seed+103*n)
            frng=np.random.default_rng(1300000+10007*seed+107*n)
            b,c,g=v.codebooks(n,crng)
            flat=frng.integers(0,4,size=(v.M_FLAT,n),dtype=np.int8)
            for scenario,q_tuple in v.SCENARIOS.items():
                q=np.asarray(q_tuple,float); q0,q1,q2=q
                stage_prob=np.array([q0,(1-q0)*q1,(1-q0)*(1-q1)*q2,
                                     (1-q0)*(1-q1)*(1-q2)])
                qflat=(math.ceil(math.log2(16))*q0+
                       math.ceil(math.log2(4))*q1+
                       math.ceil(math.log2(4))*q2)/8
                acc=np.zeros(6)
                for _ in range(args.blocks):
                    src=srng.integers(0,4,size=n,dtype=np.int8)
                    D,Risk,_=v.path_predictions(src,b,c,g,q,L)
                    idx=int(np.argmin(D+v.LAMBDA*Risk))
                    path_recs=(np.zeros(n,dtype=np.int8),b[idx],c[idx],g[idx])
                    cont=np.array([stage_prob[k]*np.mean(L[src,path_recs[k]])
                                   for k in range(4)])
                    flat_idx=int(np.argmax((flat==src[None,:]).sum(axis=1)))
                    flat_rec=flat[flat_idx]
                    flat_fallback=qflat*np.mean(L[src,np.zeros(n,dtype=np.int8)])
                    flat_received=(1-qflat)*np.mean(L[src,flat_rec])
                    acc += np.r_[cont,-flat_fallback,-flat_received]
                means=acc/args.blocks
                records.append({
                    "seed_cluster":seed,"N":n,"scenario":scenario,
                    "continuous_fallback":means[0],"continuous_base_only":means[1],
                    "continuous_base_plus_E1":means[2],"continuous_full_reception":means[3],
                    "flat_fallback_subtracted":means[4],
                    "flat_received_subtracted":means[5],
                    "predicted_difference":means.sum(),
                    "fallback_probability":stage_prob[0],
                    "base_only_probability":stage_prob[1],
                    "base_plus_E1_probability":stage_prob[2],
                    "full_reception_probability":stage_prob[3],
                    "flat_fallback_probability":qflat,
                })
    out=pd.DataFrame(records)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out,index=False)
    print(f"wrote {args.out} ({len(out)} cluster-condition rows)")
    cols=["continuous_fallback","continuous_base_only","continuous_base_plus_E1",
          "continuous_full_reception","flat_fallback_subtracted",
          "flat_received_subtracted","predicted_difference"]
    for (n,scenario),grp in out.groupby(["N","scenario"]):
        print(f"\nN={n}, scenario={scenario}")
        for col in cols:
            x=grp[col].to_numpy(); mean=x.mean()
            half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))
            print(f"{col}: {mean:.9f} [{mean-half:.9f}, {mean+half:.9f}]")

if __name__ == "__main__":
    main()
