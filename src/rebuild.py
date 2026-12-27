"""The submitted file again, from the stored scores of the four models and the stored answers of the reader. No model, no network, a few seconds.
  python src/rebuild.py                     the entry; compares every step with the SHA-256 of the file we built
  python src/rebuild.py <folder>            the same steps with other scores: <folder> holds f_qa, f_qb, t_ma, t_mb, each with scores.npz and test_scores.npz
Needs data/test/2_test.json (only the ids are read). Writes to work/."""
import hashlib, json, os, subprocess, sys, zipfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE); os.makedirs('work', exist_ok=True)
own = len(sys.argv) > 1 or os.environ.get('READER') == 'new'; S = sys.argv[1] if len(sys.argv) > 1 else 'scores/final'; TEST = 'data/test/2_test.json'; sha = lambda b: hashlib.sha256(b).hexdigest()
if not os.path.exists(TEST): sys.exit('Put the official test file at %s first (README, section 1).' % TEST)
assert sha(open(TEST, 'rb').read()) == '45d9d3d405680b63881de039e69f568f1f0035aa04a0d2f85699f5fecb4c6d4e', 'not the official test file'
def run(*c):
    p = subprocess.run([sys.executable, *c], capture_output=True, text=True); print('  ' + p.stdout.strip().replace('\n', '\n  '))
    if p.returncode: sys.exit(p.stderr)
WANT = {      # SHA-256 of prediction.json and of the ZIP file, as we built them
 'interim_q': ('14f96cfa443c8a5e33fc6c53a7adf07e54c5fdc2fb8d7d99f75ce2c618866679', '472a5d1cee79b87346664582cfed73f87a07f94b3f3d9e177857fdc122d2024c'),
 'final_v1': ('d34561125bba0ff27b54d658b16cf7f1d22806a83ef9b796ad0ad7e55b4e2548', '76bb3a302c71c2fd3b6bdd25f351c033bfc93ac298d08634a7c2e57ced4a2c32'),
 'final_v2': ('fbcb188003a09fbeee4086eb1ebbf2b55939522afc8478b79809f01fc3aac409', '288d4e836a0fb6dbfc7ce062e29d46ca77eceb9e5283bff1009c17e72181244e'),
 'final_v3': ('aa0bf7be53de66c840ed5d4b25348524fcd10fd5e3222fb2d2aa4249d02041b8', 'e421e68527199d6498dbdb356b18d32b38aba1b8a5f57f7af902cb2a9fb52ab6')}
def pack(labels, name): p = 'work/%s.zip' % name; run('src/make_zip.py', labels, TEST, p); return sha(zipfile.ZipFile(p).read('prediction.json')), sha(open(p, 'rb').read())
got = {}; Q, M = [S + '/f_qa:both', S + '/f_qb:both'], [S + '/t_ma:norm', S + '/t_mb:norm']
print('1. the two Qwen models alone (Chinese, Latin, Sanskrit)'); run('src/finish.py', 'values/cuts_last.json', TEST, 'work/interim_q.json', *Q); got['interim_q'] = pack('work/interim_q.json', 'interim_q')
print('2. all four models (Arabic, Greek)'); run('src/finish.py', 'values/cuts_last.json', TEST, 'work/labels.json', *Q, *M); got['final_v1'] = pack('work/labels.json', 'final_v1')
print('3. one of the two per language'); run('src/by_language.py', 'work/interim_q.zip', 'work/final_v1.zip', 'work/labels_by_language.json'); got['final_v2'] = pack('work/labels_by_language.json', 'final_v2')
print('4. the answers of the reader'); run('src/reader_file.py', 'work/labels_reader.json'); got['final_v3'] = pack('work/labels_reader.json', 'final_v3')
new = zipfile.ZipFile('work/final_v3.zip').read('prediction.json'); old = open('submission/prediction.json', 'rb').read(); open('work/prediction.json', 'wb').write(new)
if own: a, b = json.loads(new), json.loads(old); print('\nother scores or answers than those of the entry: %d of %d labels differ from the submitted file' % (sum(x['label'] != y['label'] for x, y in zip(a, b)), len(b))); sys.exit()
print('\n%-10s %-22s %s' % ('step', 'same prediction.json', 'same ZIP file')); [print('%-10s %-22s %s' % (n, got[n][0] == WANT[n][0], got[n][1] == WANT[n][1])) for n in WANT]
print('\nprediction.json is byte for byte the submitted one: %s' % (new == old)); print('SHA-256 of prediction.json   %s' % sha(new)); print('SHA-256 of the ZIP file      %s' % got['final_v3'][1])
if new == old and got['final_v3'][1] != WANT['final_v3'][1]: print('Only the packing of the ZIP file differs: another version of zlib compresses the same prediction.json to other bytes. Ours had %s' % WANT['final_v3'][1])
sys.exit(new != old)
