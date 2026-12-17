#!/usr/bin/env python3
"""Fresh-seed closed-loop rollout of the frozen Route B V2 operational mechanism.

The layered arm uses the operational V2 encoder/decoder and block-level
three-packet erasures. The flat arm is the matched-rate comparator from the
same operational experiment. Semantic source blocks are exogenous inputs;
only the initial state is sampled from the source-conditioned four-region construction.
No state-to-region feedback classifier is introduced.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

H = np.array([[3.0, 1.2, 0.6], [1.2, 2.0, 0.7], [0.6, 0.7, 1.0]], dtype=float)
RADIUS = math.sqrt(1.52)
DELTA = 0.01
RHO = 0.02
SIGMA_Y = 0.005
N_VALUES = (24, 48, 96)
SCENARIOS = {
    "none": (0.0, 0.0, 0.0),
    "mild_progressive": (0.05, 0.10, 0.20),
    "base_loss_stress": (0.25, 0.10, 0.05),
}
# Frozen A2 selection; do not reselect on these fresh seeds.
ALLOCATION = (16, 4, 4)
D_CHILD = 0.15
D_GRANDCHILD = 0.05
FLAT_SIZE = 256
HORIZON_DEFAULT = 100
SEED_START_DEFAULT = 300
SEED_COUNT_DEFAULT = 40


def geometry():
    vals, vecs = np.linalg.eigh(H)
    hinv = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    B = np.eye(3) - 0.5 * hinv
    v2, v3 = vecs[:, 1], vecs[:, 2]
    w = np.stack([v3, -0.5*v3 + (math.sqrt(3)/2)*v2,
                  -0.5*v3 - (math.sqrt(3)/2)*v2])
    centers = RADIUS * w
    actions = np.vstack([np.zeros(3), (B @ centers.T).T])
    return B, centers, actions


def mutate(parent, d, rng):
    child = parent.copy()
    mask = rng.random(parent.shape) < d
    alt = rng.integers(0, 3, size=parent.shape)
    child[mask] = (alt + (alt >= parent))[mask]
    return child


def make_codebooks(n, rng):
    m0, m1, m2 = ALLOCATION
    base = rng.integers(0, 4, size=(m0, n), dtype=np.int8)
    child = np.empty((m0, m1, n), dtype=np.int8)
    grand = np.empty((m0, m1, m2, n), dtype=np.int8)
    for i in range(m0):
        for j in range(m1):
            child[i, j] = mutate(base[i], D_CHILD, rng)
            for k in range(m2):
                grand[i, j, k] = mutate(child[i, j], D_GRANDCHILD, rng)
    return base, child, grand


def encode(source, base, child, grand, q):
    q0, q1, q2 = q
    w0 = (1-q0)*q1
    w1 = (1-q0)*(1-q1)*q2
    w2 = (1-q0)*(1-q1)*(1-q2)
    d0 = np.count_nonzero(base != source, axis=1)
    d1 = np.count_nonzero(child != source[None, None, :], axis=2)
    d2 = np.count_nonzero(grand != source[None, None, None, :], axis=3)
    cost = w0*d0[:, None, None] + w1*d1[:, :, None] + w2*d2
    i, j, k = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return base[i].copy(), child[i, j].copy(), grand[i, j, k].copy()


def decode_layered(u, q, recs):
    if u[0] < q[0]:
        return np.zeros(recs[0].shape, dtype=np.int8)
    if u[1] < q[1]:
        return recs[0]
    if u[2] < q[2]:
        return recs[1]
    return recs[2]


def nearest_flat(source, flat):
    matches = (flat == source[None, :]).sum(axis=1)
    return flat[int(np.argmax(matches))].copy()


def sample_states(labels, rng, centers):
    y = np.empty((len(labels), 3), dtype=float)
    for t, label in enumerate(labels):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        if label == 0:
            radius = RHO * rng.random() ** (1/3)
            y[t] = radius * direction
        else:
            w = centers[label - 1] / RADIUS
            radius = (DELTA/2) * rng.random() ** (1/3)
            y[t] = (RADIUS - DELTA/2) * w + radius * direction
    return y


def region_labels(y, centers):
    """Diagnostic membership in the four semantic regions; -1 means outside their union."""
    out = np.full(y.shape[0], -1, dtype=np.int8)
    norms = np.linalg.norm(y, axis=1)
    center = norms <= RHO + 1e-12
    out[center] = 0
    for label in (1, 2, 3):
        hit = ((out < 0) & (np.linalg.norm(y-centers[label-1], axis=1) <= DELTA + 1e-12)
               & (norms <= RADIUS + 1e-12))
        out[hit] = label
    return out


def ci95(values):
    x = np.asarray(values, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float('nan'), float('nan')
    h = float(student_t.ppf(0.975, n-1) * x.std(ddof=1) / math.sqrt(n))
    return m, m-h, m+h


def simulate_one(seed, n, horizon, B, centers, actions):
    # Separate deterministic streams; the seed/codebook cluster is the unit of inference.
    src_rng = np.random.default_rng(710000 + 10007*seed + 101*n)
    sources = src_rng.integers(0, 4, size=(horizon, n), dtype=np.int8)
    state_rng = np.random.default_rng(720000 + 10007*seed + 103*n)
    y0 = sample_states(sources[0], state_rng, centers)
    channel_rng = np.random.default_rng(730000 + 10007*seed + 107*n)
    erasures = channel_rng.random((horizon, len(SCENARIOS), 3))
    noise_rng = np.random.default_rng(740000 + 10007*seed + 109*n)
    noise = noise_rng.normal(0.0, SIGMA_Y, size=(horizon, n, 3))
    flat_rng = np.random.default_rng(810000 + 10009*seed + 103*n)
    flat = flat_rng.integers(0, 4, size=(FLAT_SIZE, n), dtype=np.int8)
    code_rng = np.random.default_rng(
        910000 + 1000003*seed + 1009*n + 97*ALLOCATION[0] + 31*ALLOCATION[1]
        + 13*ALLOCATION[2] + int(D_CHILD*10000) + int(D_GRANDCHILD*100000)
    )
    base, child, grand = make_codebooks(n, code_rng)
    flat_recs = [nearest_flat(sources[t], flat) for t in range(horizon)]
    b0, b1, b2 = (int(math.ceil(math.log2(x))) for x in ALLOCATION)
    btotal = b0+b1+b2
    rows, traj_rows, costate_rows = [], [], []

    for si, (scenario, q_tuple) in enumerate(SCENARIOS.items()):
        q = np.asarray(q_tuple, dtype=float)
        q_flat = (b0*q[0] + b1*q[1] + b2*q[2]) / btotal
        arm = {}
        for name in ('layered', 'flat'):
            y_hist = np.empty((horizon+1, n, 3), dtype=float)
            u_hist = np.empty((horizon, n, 3), dtype=float)
            j_hist = np.empty((horizon, n), dtype=np.int8)
            lyap_hist = np.zeros((horizon, n), dtype=bool)
            region_hist = np.full((horizon+1, n), -1, dtype=np.int8)
            y = y0.copy()
            y_hist[0] = y
            region_hist[0] = region_labels(y, centers)
            stage = np.zeros(n)
            state_stage = np.zeros(n)
            action_stage = np.zeros(n)
            semerr = np.zeros(n, dtype=np.int64)
            for t in range(horizon):
                src = sources[t].astype(np.int64)
                if name == 'layered':
                    recs = encode(sources[t], base, child, grand, q)
                    decoded = decode_layered(erasures[t, si], q, recs)
                else:
                    decoded = flat_recs[t] if erasures[t, si, 0] >= q_flat else np.zeros(n, dtype=np.int8)
                j = decoded.astype(np.int64)
                u = actions[j]
                xi = noise[t]
                v0 = 0.5*np.sum(y*y, axis=1)
                y_next = u - y @ B.T + xi
                v1 = 0.5*np.sum(y_next*y_next, axis=1)
                lyap_hist[t] = v1 > (0.7*v0 + 0.15)
                state_cost = np.einsum('bi,ij,bj->b', y, H, y)
                action_cost = np.einsum('bi,bi->b', u, u)
                state_stage += state_cost
                action_stage += action_cost
                stage += state_cost + action_cost
                semerr += (j != src)
                y_hist[t+1] = y_next
                region_hist[t+1] = region_labels(y_next, centers)
                u_hist[t] = u
                j_hist[t] = j
                y = y_next
            arm[name] = {
                'y': y_hist, 'u': u_hist, 'j': j_hist,
                'stage': stage, 'state_stage': state_stage, 'action_stage': action_stage,
                'semerr': semerr, 'lyap': lyap_hist, 'region': region_hist,
            }
            rows.append({
                'seed': seed, 'N': n, 'scenario': scenario, 'arm': name,
                'horizon': horizon, 'sigma_y': SIGMA_Y,
                'allocation': 'base_heavy', 'M0': ALLOCATION[0], 'm1': ALLOCATION[1], 'm2': ALLOCATION[2],
                'd_child': D_CHILD, 'd_grandchild': D_GRANDCHILD,
                'offered_bits_per_block': btotal, 'offered_bits_per_symbol': btotal/n,
                'q0': q[0], 'q1': q[1], 'q2': q[2], 'q_flat': q_flat,
                'semantic_distortion': float(semerr.sum()/(horizon*n)),
                'lyapunov_event_rate_per_transition': float(lyap_hist.mean()),
                'trajectory_any_lyapunov_event_rate': float(np.mean(lyap_hist.any(axis=0))),
                'mean_cumulative_lqr_cost_per_trajectory': float(stage.mean()),
                'mean_state_cost_per_trajectory': float(state_stage.mean()),
                'mean_action_cost_per_trajectory': float(action_stage.mean()),
                'initial_region_coverage': float(np.mean(region_hist[0] >= 0)),
                'post_initial_region_occupancy': float(np.mean(region_hist[1:] >= 0)),
                'initial_region_source_match': float(np.mean(region_hist[0] == sources[0])),
                'source_region_feedback_assumed': False,
            })
            for k in range(n):
                traj_rows.append({
                    'seed': seed, 'N': n, 'scenario': scenario, 'arm': name, 'trajectory_id': k,
                    'cumulative_lqr_cost': float(stage[k]),
                    'state_cost': float(state_stage[k]), 'action_cost': float(action_stage[k]),
                    'semantic_error_count': int(semerr[k]),
                    'semantic_distortion': float(semerr[k]/horizon),
                    'lyapunov_event_count': int(lyap_hist[:, k].sum()),
                    'trajectory_any_lyapunov_event': int(lyap_hist[:, k].any()),
                    'post_initial_region_occupancy': float(np.mean(region_hist[1:, k] >= 0)),
                })

        # Exact paired costate identity for layered minus flat.
        lay, flt = arm['layered'], arm['flat']
        e = lay['y'] - flt['y']
        v = lay['u'] - flt['u']
        lam = np.zeros((horizon+1, n, 3), dtype=float)
        for t in range(horizon-1, -1, -1):
            lam[t] = flt['y'][t] @ H.T - lam[t+1] @ B
        alignment = -float(np.sum((flt['u'] + lam[1:]) * v))
        action_energy = float(np.sum(v*v))
        state_energy = float(np.einsum('tbi,ij,tbj->', e[:-1], H, e[:-1]))
        delta_j = float(np.sum(lay['stage'] - flt['stage']))
        rhs = -2*alignment + action_energy + state_energy
        costate_rows.append({
            'seed': seed, 'N': n, 'scenario': scenario,
            'alignment_A': alignment, 'twice_alignment_2A': 2*alignment,
            'action_deviation_energy': action_energy, 'state_deviation_energy': state_energy,
            'total_deviation_energy': action_energy+state_energy,
            'delta_lqr_total_layered_minus_flat': delta_j,
            'identity_rhs': rhs, 'identity_residual': delta_j-rhs,
        })

    return rows, traj_rows, costate_rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def summarize(rows, costate_rows):
    metrics = ('semantic_distortion', 'lyapunov_event_rate_per_transition',
               'trajectory_any_lyapunov_event_rate', 'mean_cumulative_lqr_cost_per_trajectory',
               'mean_state_cost_per_trajectory', 'mean_action_cost_per_trajectory',
               'post_initial_region_occupancy')
    arm_summary = []
    for n in N_VALUES:
        for scenario in SCENARIOS:
            for arm in ('layered', 'flat'):
                g = [r for r in rows if r['N']==n and r['scenario']==scenario and r['arm']==arm]
                row = {'N':n, 'scenario':scenario, 'arm':arm, 'seed_clusters':len(g)}
                for m in metrics:
                    mean, lo, hi = ci95([r[m] for r in g])
                    row[m+'_mean'], row[m+'_ci95_low'], row[m+'_ci95_high'] = mean, lo, hi
                arm_summary.append(row)
    paired = []
    for n in N_VALUES:
        for scenario in SCENARIOS:
            L = {r['seed']:r for r in rows if r['N']==n and r['scenario']==scenario and r['arm']=='layered'}
            F = {r['seed']:r for r in rows if r['N']==n and r['scenario']==scenario and r['arm']=='flat'}
            common = sorted(set(L)&set(F))
            for m in metrics:
                diffs = [L[s][m]-F[s][m] for s in common]
                mean, lo, hi = ci95(diffs)
                paired.append({'N':n,'scenario':scenario,'contrast':'layered-flat','metric':m,
                               'seed_clusters':len(common),'mean_difference':mean,
                               'ci95_low':lo,'ci95_high':hi})
    csum=[]
    for n in N_VALUES:
        for scenario in SCENARIOS:
            g=[r for r in costate_rows if r['N']==n and r['scenario']==scenario]
            row={'N':n,'scenario':scenario,'seed_clusters':len(g)}
            for m in ('alignment_A','twice_alignment_2A','action_deviation_energy',
                      'state_deviation_energy','total_deviation_energy',
                      'delta_lqr_total_layered_minus_flat','identity_residual'):
                mean,lo,hi=ci95([r[m] for r in g])
                row[m+'_mean'],row[m+'_ci95_low'],row[m+'_ci95_high']=mean,lo,hi
            csum.append(row)
    return arm_summary, paired, csum


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed-start',type=int,default=SEED_START_DEFAULT)
    ap.add_argument('--seed-count',type=int,default=SEED_COUNT_DEFAULT)
    ap.add_argument('--horizon',type=int,default=HORIZON_DEFAULT)
    ap.add_argument('--output-dir',default='results/route_b_v2_disjoint_closed_loop_seed300_339')
    a=ap.parse_args()
    if a.seed_count<2 or a.horizon<1: ap.error('seed-count must be >=2 and horizon >=1')
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    B,centers,actions=geometry()
    all_rows=[]; all_traj=[]; all_costate=[]
    for seed in range(a.seed_start,a.seed_start+a.seed_count):
        for n in N_VALUES:
            print(f'[run] seed={seed} N={n}',flush=True)
            r,t,c=simulate_one(seed,n,a.horizon,B,centers,actions)
            all_rows.extend(r); all_traj.extend(t); all_costate.extend(c)
    arm,paired,costate=summarize(all_rows,all_costate)
    write_csv(out/'seed_level_results.csv',all_rows)
    write_csv(out/'trajectory_level_results.csv',all_traj)
    write_csv(out/'costate_seed_results.csv',all_costate)
    write_csv(out/'arm_summary.csv',arm)
    write_csv(out/'paired_differences.csv',paired)
    write_csv(out/'costate_summary.csv',costate)
    meta={
        'study':'Fresh-seed Route B V2 operational-mechanism closed-loop rollout',
        'seed_start':a.seed_start,'seed_count':a.seed_count,
        'N_values':list(N_VALUES),'horizon':a.horizon,
        'scenarios':{k:list(v) for k,v in SCENARIOS.items()},
        'allocation':list(ALLOCATION),'d_child':D_CHILD,'d_grandchild':D_GRANDCHILD,
        'flat_codewords':FLAT_SIZE,'offered_bits_per_block':8,'sigma_y':SIGMA_Y,
        'source_law':'iid uniform on {0,1,2,3} at each time and coordinate',
        'initial_state_law':'A2 source-conditioned sampler applied to the first source block; support lies in the four semantic regions',
        'source_semantics':'exogenous task labels at each time; not inferred from the current state after t=0',
        'plant':'y_next = actions[decoded] - B @ y + xi',
        'layered_channel':'one shared erasure uniform per packet and time block, matching the operational V2 block channel',
        'flat_channel':'one packet with q_flat equal to the layered expected erased-bit fraction',
        'paired_randomness':'same source blocks, initial states, packet uniforms and plant noise across layered and flat arms',
        'inference_unit':'seed/codebook cluster; symbols and time steps are not independent replicates',
        'theorem_scope':'The region/action-separation conditions are checked at initialization; trajectory metrics are measured directly',
        'max_abs_costate_identity_residual':max(abs(r['identity_residual']) for r in all_costate),
    }
    (out/'study_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps({'output_dir':str(out),'seed_clusters':a.seed_count,
        'seed_level_records':len(all_rows),'trajectory_records':len(all_traj),
        'costate_records':len(all_costate),
        'max_abs_costate_identity_residual':meta['max_abs_costate_identity_residual']},indent=2))

if __name__=='__main__': main()
