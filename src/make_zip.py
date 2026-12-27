"""labels.json -> prediction.json at the root of a ZIP, then an independent check of the ZIP against the ids of the test file.  python src/make_zip.py <labels.json> <2_test.json> <out.zip>
Prints counts of ids only; no text and no label statistics."""
import json, sys, zipfile, hashlib
lab, test, dst = sys.argv[1:4]; L = json.load(open(lab)); ids = [x['id'] for x in json.load(open(test, encoding='utf8'))]
assert len(ids) == len(set(ids)), 'the test file repeats an id'; rows = [dict(id=i, label=int(L[str(i)])) for i in ids]
zi = zipfile.ZipInfo('prediction.json', (2026, 12, 25, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
with zipfile.ZipFile(dst, 'w') as z: z.writestr(zi, json.dumps(rows, ensure_ascii=False))
with zipfile.ZipFile(dst) as z:
    assert z.namelist() == ['prediction.json'] and z.testzip() is None; p = json.loads(z.read('prediction.json').decode('utf8'))
assert type(p) is list and all(type(x) is dict and set(x) == {'id', 'label'} and type(x['label']) is int and x['label'] in (0, 1) for x in p); assert [x['id'] for x in p] == ids and all(type(x['id']) is type(i) for x, i in zip(p, ids))
print('valid:', len(p), 'records, every id once, sha256', hashlib.sha256(open(dst, 'rb').read()).hexdigest())
