import os
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
import json, hashlib, shutil, sys, time, zipfile
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import requests, scipy, sklearn
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD, PCA
from threadpoolctl import threadpool_limits
from IPython.display import display

MODE = "BOOKS"                    # BOOKS または SMOKE
USER_PERMILLE = 50
SEED = 42
T1, T2 = 1628643414042, 1658002729837
VAL_USERS, TEST_USERS = 500, 1500
MAX_GROUPS = 20
CATALOG_MAX, DIM = 30000, 48
K, M, Q = 2, 100, 20
PERIOD = 4
MIN_HISTORY = 3
POS = 4.0
FIX_GRID = (0., 1., 2., 4., 8.)
DYN_GRID = ((0., 2.), (0., 4.), (1., 4.), (2., 8.), (4., 8.))
ILD_WEIGHT = .02
RIDGE = 1e-5
B = 1000
URL = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/rating_only/Books.csv.gz'
WORK = Path('amazon_books_dpp'); WORK.mkdir(exist_ok=True)
LOCAL_CSV = None
assert MODE in ('BOOKS', 'SMOKE') and 0 < USER_PERMILLE <= 1000
assert T1 < T2 and 2 <= K <= Q <= M and PERIOD >= 1 and B >= 1 and RIDGE > 0
pd.set_option('display.width', 160)