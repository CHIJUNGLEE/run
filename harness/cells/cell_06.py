COLS = ['user_id', 'parent_asin', 'rating', 'timestamp']
DTYPE = dict(user_id='string', parent_asin='string', rating='float32', timestamp='int64')

def fetch_csv():
    if LOCAL_CSV is not None:
        return Path(LOCAL_CSV)
    dst = WORK / 'Books.csv.gz'
    if not dst.exists():
        assert shutil.disk_usage(WORK).free > 10**9, '空き容量を確保してください'
        part = dst.with_suffix('.part')
        try:
            with requests.get(URL, stream=True, timeout=(20, 120)) as res:
                res.raise_for_status()
                print('取得中…')
                with part.open('wb') as f:
                    for chunk in res.iter_content(2**20): f.write(chunk)
                size = res.headers.get('Content-Length')
                if size and not res.headers.get('Content-Encoding'):
                    assert part.stat().st_size == int(size), '受信サイズ不一致'
            part.replace(dst)
        finally:
            part.unlink(missing_ok=True)
    return dst

def smoke_csv():
    # 実データと同じ読込処理を通す、小さなクラスタ付き合成データ。
    rng = np.random.default_rng(SEED)
    rows = []
    for u in range(360):
        fav = np.arange((u % 6) * 30, (u % 6 + 1) * 30)
        a = rng.choice(fav, 14, replace=False)
        b = rng.choice(np.setdiff1d(np.arange(180), a), 10, replace=False)
        for j, i in enumerate(np.r_[a, b]):
            t = T1 - 1000 + j if j < 14 else (T1 if j < 19 else T2) + (j % 5) // 2
            rows.append((f'u{u}', f'b{i:03}', float(rng.integers(3, 6)), t))
    dst = WORK / 'synthetic.csv.gz'
    pd.DataFrame(rows, columns=COLS).to_csv(dst, index=False)
    return dst

def load_sample(path, permille):
    raw = bad = 0; parts = []
    key = format(SEED, '016x')[-16:]
    for c in pd.read_csv(path, usecols=COLS, dtype=DTYPE, chunksize=250000):
        raw += len(c)
        ok = (c.user_id.notna() & c.parent_asin.notna() & c.rating.between(1, 5) &
              c.timestamp.between(800_000_000_000, 2_000_000_000_000))
        bad += int((~ok).sum()); c = c[ok]
        h = pd.util.hash_pandas_object(c.user_id, index=False, hash_key=key)
        parts.append(c.loc[(h % 1000) < permille].copy())
    d = pd.concat(parts, ignore_index=True); sampled = len(d); del parts
    d = (d.sort_values(['timestamp', 'rating'], kind='stable')
         .drop_duplicates(['user_id', 'parent_asin'], keep='first').reset_index(drop=True))
    a = d[d.timestamp < T1].copy()
    v = d[(d.timestamp >= T1) & (d.timestamp < T2)].copy()
    t = d[d.timestamp >= T2].copy()
    assert min(map(len, (a, v, t))) > 0, '分割が空です'
    return a, v, t, dict(raw_rows=raw, invalid_rows=bad, sampled_rows=sampled,
                         duplicate_rows=sampled - len(d), train=len(a),
                         validation=len(v), test=len(t))

input_path = fetch_csv() if MODE == 'BOOKS' else smoke_csv()
with input_path.open('rb') as f:
    input_sha256 = hashlib.file_digest(f, 'sha256').hexdigest() if sys.version_info >= (3, 11) else None
train, val, test, source_counts = load_sample(input_path, USER_PERMILLE if MODE == 'BOOKS' else 1000)
assert train.timestamp.max() < val.timestamp.min() <= val.timestamp.max() < test.timestamp.min()
print(MODE, json.dumps(source_counts))