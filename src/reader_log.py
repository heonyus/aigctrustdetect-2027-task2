"""The calls of the reader, as the other scripts see them. Normally they come from the published log (api_logs). With READER=new in the environment they come from calls you made yourself (work/reader/<set>.jsonl)."""
import functools, gzip, json, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NEW = os.environ.get('READER') == 'new'
@functools.lru_cache(None)
def published(name):      # set -> its calls in the order they were started
    out = {}
    with gzip.open('%s/api_logs/%s.jsonl.gz' % (HERE, name), 'rt', encoding='utf8') as f:
        for r in map(json.loads, f):
            if 'set' in r: out.setdefault(r['set'], []).append(dict(id=r['id'], version=r['instruction'], state=r['state'], answer=r['answer']))
    return out
def calls(name, new=NEW):      # sets: test, unseen (Sanskrit) | invented, cost, c1, c2, lolo, wide (training texts)
    if not new: return published('test_texts' if name in ('test', 'unseen') else 'training_texts').get(name, [])
    path = '%s/work/reader/%s.jsonl' % (HERE, name); return [json.loads(l) for l in open(path, encoding='utf8')] if os.path.exists(path) else []
