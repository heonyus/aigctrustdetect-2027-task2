"""Builds the complete log of the reader again: puts the texts of the task, from your own copy of the official files, where the published log has placeholders, and compares every line with the SHA-256 of the line of the complete log.
  python src/restore_log.py            needs data/test/2_test.json and data/train/2_train.json; writes work/test_texts.jsonl.gz and work/training_texts.jsonl.gz"""
import gzip, hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sha = lambda t: hashlib.sha256(t.encode('utf8')).hexdigest()
OFFICIAL = {'2_test.json': ('data/test/2_test.json', '45d9d3d405680b63881de039e69f568f1f0035aa04a0d2f85699f5fecb4c6d4e'), '2_train.json': ('data/train/2_train.json', '260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840')}
PLACE = re.compile(r'\[\[TEXT (\S+) \| ([^|\]]+) \| (\w+) \| sha256 ([0-9a-f]{64}) \| (\d+) characters\]\]')
def official(name):      # record id -> record
    path, want = OFFICIAL[name]; path = HERE + '/' + path
    if not os.path.exists(path): sys.exit('Put the official file at %s first (README, section 1).' % OFFICIAL[name][0])
    b = open(path, 'rb').read(); assert hashlib.sha256(b).hexdigest() == want, '%s is not the official file' % path; return {str(x['id']): x for x in json.loads(b)}
def lines(name):      # the published log, line by line
    with gzip.open('%s/api_logs/%s.jsonl.gz' % (HERE, name), 'rt', encoding='utf8', newline='\n') as f:
        for l in f: yield l.rstrip('\n')
if __name__ == '__main__':
    os.makedirs(HERE + '/work', exist_ok=True); bad = 0; X = {}
    for name in ('test_texts', 'training_texts'):
        want = [l.split() for l in open('%s/api_logs/%s.sha256' % (HERE, name))]; n = texts = same = 0
        def put(m):
            global texts; file, i, field, h, k = m.groups(); t = X.setdefault(file, None) or X.update({file: official(file)}) or X[file]; t = t[i][field]; assert sha(t) == h and len(t) == int(k), 'another text for %s' % i; texts += 1; return json.dumps(t, ensure_ascii=False)[1:-1]      # as the text stands inside a JSON string
        with gzip.open('%s/work/%s.jsonl.gz' % (HERE, name), 'wt', encoding='utf8', newline='\n') as out:
            for l in lines(name):
                if l.startswith('{"about":'): continue      # the first line only explains the placeholders
                l = PLACE.sub(put, l); json.loads(l); same += sha(l) == want[n][0]; out.write(l + '\n'); n += 1
        assert n == len(want); bad += n - same; print('%-15s lines %d (one note and %d calls) | texts put back %d | lines with the expected SHA-256 %d | written to work/%s.jsonl.gz' % (name, n, n - 1, texts, same, name))
    print('The complete log is restored.' if not bad else '%d LINES DIFFER' % bad); sys.exit(bool(bad))
