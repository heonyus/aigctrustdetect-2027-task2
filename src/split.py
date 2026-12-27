"""Fixed splits, made once: 5 folds and 5 topic clusters (k-means on the cleaned human text) per language. Passages that share a run of 40 letters (12 Chinese characters) stay together in both."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
R = load(); rng = np.random.default_rng(2027); fold = np.zeros(4000, int); topic = np.zeros(4000, int)
for li in range(4):
    H = [r for r in R if r['lang'] == li and r['y'] == 0]; g = np.array([r['group'] for r in H]); T = [clean(r['text']) for r in H]
    X = TfidfVectorizer(analyzer='char', ngram_range=(1, 2), sublinear_tf=True, min_df=5, max_df=.5).fit_transform(T) if li == 2 else TfidfVectorizer(sublinear_tf=True, min_df=5, max_df=.3).fit_transform(T)
    Z = TruncatedSVD(50, random_state=0).fit_transform(X); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    topic[g] = KMeans(5, n_init=10, random_state=0).fit_predict(Z); 
    n = 12 if li == 2 else 40; par = {k: k for k in g.tolist()}; first = {}
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for k, t in zip(g.tolist(), T):
        for i in range(len(t) - n + 1):
            o = first.setdefault(t[i:i + n], k)
            if o != k: par[f(k)] = f(o)
    comp = {}; [comp.setdefault(f(k), []).append(k) for k in g.tolist()]; c = sorted(comp.values(), key=lambda v: (-len(v), v[0])); c = c[:20] + [c[i] for i in 20 + rng.permutation(len(c) - 20)]; size = np.zeros(5, int)
    for v in c: k = int(size.argmin()); fold[v] = k; size[k] += len(v); topic[v] = np.bincount(topic[v]).argmax()
    print(LANGS[li], 'components', len(c), 'folds', size.tolist(), 'topics', np.bincount(topic[g]).tolist())
os.makedirs(HERE + '/work', exist_ok=True); json.dump(dict(fold=fold.tolist(), topic=topic.tolist()), open(HERE + '/work/split.json', 'w')); print('work/split.json is the same as values/split.json:', json.load(open(HERE + '/work/split.json')) == json.load(open(HERE + '/values/split.json')))
