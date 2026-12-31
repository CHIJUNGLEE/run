"""Benchmark: original vs vectorized build_events / val_state, plus catalog ceiling."""
import sys, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from harness.core.context import load_context
from harness.core.paths import CACHE

T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

NS = load_context()          # gives train/val/ix/F/pop + notebook helpers
train, val, ix = NS['train'], NS['val'], NS['ix']
CATALOG_MAX = NS['CATALOG_MAX']

# ---------- 1. catalog ceiling analysis ----------
vc = train.parent_asin.value_counts()
tot_hi = val.shape[0] * 0  # placeholder
test_hi = NS['test'][NS['test'].rating >= 4]
n_hi = len(test_hi)
rows = []
for cap in (30000, 60000, 100000, 200000):
    keep = set(vc.index[:cap])
    rows.append(dict(catalog=cap, train_rows_cover=float(vc.iloc[:cap].sum() / vc.sum()),
                     test_high_in_catalog=float(test_hi.parent_asin.isin(keep).mean())))
ceil_df = pd.DataFrame(rows)
log('catalog ceiling:\n' + ceil_df.to_string())
ceil_df.to_csv(str(CACHE / 'catalog_ceiling.csv'), index=False)

# ---------- 2. original build_events / val_state timing ----------
def build_events(df, min_hist):
    seqs, ev = [], []
    for u, g in (df[df.parent_asin.isin(ix)]
                 .sort_values(['timestamp', 'parent_asin'])
                 .groupby('user_id', sort=False)):
        seq = g.parent_asin.map(ix).to_numpy(dtype=np.int64)
        if len(seq) <= min_hist:
            continue
        base = len(seqs); seqs.append(seq)
        for pos in range(min_hist, len(seq)):
            ev.append((base, pos, int(seq[pos])))
    return seqs, np.asarray(ev, dtype=np.int64)

t = time.time(); seqs_old, ev_old = build_events(train, 1)
t_old = time.time() - t
log(f'original build_events: {t_old:.1f}s  seqs={len(seqs_old):,}  events={len(ev_old):,}')

# ---------- 3. vectorized build_events ----------
def build_events_fast(df, min_hist):
    d = df[df.parent_asin.isin(ix)][['user_id', 'parent_asin']]
    d = d.assign(_i=d.parent_asin.map(ix).to_numpy(dtype=np.int64))
    d = d.sort_values(['user_id', '_i'], kind='stable')  # group by user
    ucode, users = pd.factorize(d.user_id, sort=False)
    order = np.argsort(ucode, kind='stable')
    book = d._i.to_numpy()[order]
    ucode = ucode[order]
    counts = np.bincount(ucode)
    starts = np.concatenate([[0], np.cumsum(counts)])
    keep = counts > min_hist
    lens = counts[keep]
    starts_k = starts[:-1][keep]
    seqs = [book[starts_k[j]:starts_k[j] + lens[j]] for j in range(len(lens))]
    # events for every kept user: positions min_hist .. L-1
    n_ev = int((lens - min_hist).sum())
    base = np.repeat(np.arange(len(lens)), lens - min_hist)
    offs = np.concatenate([[0], np.cumsum(lens - min_hist)])
    pos = np.arange(n_ev) - np.repeat(offs[:-1], lens - min_hist) + min_hist
    tgt = np.empty(n_ev, dtype=np.int64)
    # gather targets
    for b in np.unique(base):
        pass
    allseq = np.concatenate(seqs)
    seq_start_all = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    tgt = allseq[seq_start_all[base] + pos]
    ev = np.stack([base, pos, tgt], axis=1).astype(np.int64)
    return seqs, ev

t = time.time(); seqs_new, ev_new = build_events_fast(train, 1)
t_new = time.time() - t
log(f'vectorized build_events: {t_new:.1f}s  seqs={len(seqs_new):,}  events={len(ev_new):,}  speedup={t_old/max(t_new,1e-9):.1f}x')

# equivalence check
assert len(seqs_old) == len(seqs_new)
assert all(np.array_equal(a, b) for a, b in zip(seqs_old[:200], seqs_new[:200]))
assert np.array_equal(ev_old, ev_new)
log('build_events equivalence: OK')

# ---------- 4. val_state timing (original: python groupby loop over val users) ----------
val_users = set(train.user_id.unique()) & set(val.user_id.unique())
log('val candidate users', len(val_users))
t = time.time()
tr = train[train.parent_asin.isin(ix)].sort_values(['timestamp', 'parent_asin'])
val_state_old = {}
for u, g in tr[tr.user_id.isin(val.user_id.unique())].groupby('user_id'):
    seqix = [ix[a] for a in g.parent_asin]
    if len(seqix) < 2: continue
    seen = set(seqix)
    gv = val[val.user_id == u].sort_values(['timestamp', 'parent_asin'])
    tg = [ix[a] for a in gv.parent_asin if a in ix and ix[a] not in seen]
    if tg: val_state_old[u] = (seqix, seen, tg)
t_vold = time.time() - t
log(f'original val_state: {t_vold:.1f}s  users={len(val_state_old):,}')
pickle.dump(dict(t_old=t_old, t_new=t_new, t_vold=t_vold,
                 n_events=int(len(ev_new)), n_seqs=len(seqs_new),
                 speedup=t_old/max(t_new,1e-9)), open(str(CACHE / 'bench_prep.pkl'),'wb'))
log('done')
