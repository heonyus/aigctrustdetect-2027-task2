"""Shared pieces: loading, groups, normalisation views. Uses the official training set only."""
import json, re, unicodedata as U, hashlib, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(HERE, 'data/train/2_train.json')
SHA = '260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840'
LANGS = ['Arabic', 'Ancient Greek', 'Classical Chinese', 'Latin']

def load(path=TRAIN):
    b = open(path, 'rb').read(); assert hashlib.sha256(b).hexdigest() == SHA
    d = json.loads(b); rows = []; gid = {}
    for i, x in enumerate(d):
        li = i // 5000; assert LANGS[li] == x['language']
        k = (li, x['HWT'])
        if k not in gid:
            gid[k] = len(gid); rows.append(dict(text=x['HWT'], y=0, lang=li, gen=-1, group=gid[k]))
        rows.append(dict(text=x['LGT'], y=1, lang=li, gen=(i % 5000) // 1000, group=gid[k]))
    assert len(gid) == 4000 and len(rows) == 24000
    return rows

# --- Views. raw: as is. clean: every surface trait that logs/choices/shortcuts.txt shows to be an artefact is removed. Used only to group the passages (split.py, final_hold.py).
AR_MARKS = re.compile('[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]')
def clean(t):
    t = U.normalize('NFKC', t)
    if re.search('[\u0600-\u06ff]', t): t = AR_MARKS.sub('', t); t = re.sub('[\u0622\u0623\u0625\u0671]', '\u0627', t)
    else:
        t = U.normalize('NFD', t); t = ''.join(c for c in t if not U.combining(c))
    t = t.lower().replace('j', 'i').replace('v', 'u').replace('\u03c2', '\u03c3')
    han = len(re.findall('[\u4e00-\u9fff]', t)) > len(t) * .3
    t = ''.join(c if c.isalpha() else ' ' for c in t)
    if not re.match(r'\s*[a-z]', t) or sum('a' <= c <= 'z' for c in t) < len(t) * .5: t = re.sub('[a-z]', ' ', t)
    return re.sub(r'\s+', '' if han else ' ', t).strip()

# norm: what the neural models read. Every formatting trait of logs/choices/shortcuts.txt goes away in the same fixed way for every text; words, word order and plain punctuation stay.
T2S = {ord(a): b for a, b in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 't2s.json'), encoding='utf8')).items()}  # Unicode 17 Unihan kSimplifiedVariant
QUOTES = re.compile('[\u201c\u201d\u201e\u2018\u2019\u02bc\u1fbd\u300c-\u300f"\u00ab\u00bb\u2039\u203a\'`\u00b4]'); OTHER = re.compile(r'[\[\](){}<>\u3008-\u300b\u3010\u3011\u27e8\u27e9\uff08\uff09\u2020\u2021*#_|=+~^\\/\u2013\u2014\u2015\u2026\-]')
DEVA = re.compile('[\u0900-\u0963\u0966-\u097f]'); SA_MARKS = re.compile('[\u0951-\u0954\u1cd0-\u1cff\ua8e0-\ua8f1\u200b-\u200d]')      # Devanagari letters and signs; accents of Vedic editions
def script(t):
    n = dict(ar=len(re.findall('[\u0600-\u06ff]', t)), el=len(re.findall('[\u0370-\u03ff\u1f00-\u1fff]', t)), zh=len(re.findall('[\u3400-\u9fff]', t)), la=len(re.findall('[A-Za-z]', t)) / 2, sa=len(DEVA.findall(t))); return max(n, key=n.get)
def norm(t):
    t = U.normalize('NFC', U.normalize('NFKC', t)) if script(t) != 'el' else U.normalize('NFC', t); s = script(t); t = re.sub('\\.{2,}', ' ', t); t = QUOTES.sub('' if s != 'zh' else ' ', t); t = OTHER.sub(' ', t); t = ''.join(' ' if c.isdigit() or U.category(c)[0] in 'CZ' else c for c in t)
    if s == 'ar': t = AR_MARKS.sub('', U.normalize('NFC', t)); t = re.sub('[A-Za-z]', ' ', t)
    elif s == 'el': t = re.sub('[A-Za-z]', ' ', t).lower()
    elif s == 'zh': t = re.sub('[A-Za-z]', ' ', t.translate(T2S))
    elif s == 'sa': t = re.sub('[\u0964\u0965]+', '\u0964', SA_MARKS.sub('', re.sub('[A-Za-z]', ' ', t))); t = re.sub('\\s*\u0964(\\s*\u0964)*', '\u0964', t)      # verse numbers and Latin letters go, one kind of full stop stays
    else: t = ''.join(c for c in U.normalize('NFD', t.lower()) if not U.combining(c)).replace('j', 'i').replace('v', 'u').replace('\u00e6', 'ae').replace('\u0153', 'oe')
    t = re.sub(r'\s+', '' if s == 'zh' else ' ', t); t = re.sub(r'\s+([,.;:!?\u0387\u00b7\u060c\u061b\u061f])', r'\1', t); t = re.sub(r'([,.;:!?\u0387\u00b7\u060c\u061b\u061f\u3002\uff0c\uff1b\uff1a\uff01\uff1f\u3001])[,.;:!?\u0387\u00b7\u060c\u061b\u061f\u3002\uff0c\uff1b\uff1a\uff01\uff1f\u3001]+', r'\1', t)
    i, j = 0, len(t)
    while i < j and not t[i].isalpha(): i += 1
    while j > i and not (t[j - 1].isalpha() or U.combining(t[j - 1]) or s == 'sa' and U.category(t[j - 1])[0] == 'M'): j -= 1
    return t[i:j]
VIEWS = dict(raw=lambda t: t, clean=clean, norm=norm)
def quiet(t):  # norm without any punctuation: only words and their order
    sep = '' if script(t) == 'zh' else ' '; sa = script(t) == 'sa'      # vowel signs of Devanagari are no letters for isalpha
    return re.sub(r'\s+', ' ', ''.join(c if c.isalpha() or U.combining(c) or c == ' ' or sa and U.category(c)[0] == 'M' else sep for c in norm(t))).strip()
VIEWS['quiet'] = quiet
FIELD = {'Arabic': 'ar', 'Ancient Greek': 'el', 'Classical Chinese': 'zh', 'Latin': 'la', 'Sanskrit': 'sa'}      # sa has no training text (report, section 6)
def language(x):  # the language of a test record; stops when the field is unknown or does not fit the writing of the text
    s = FIELD.get(x['language']); w = script(x['text'])      # a few Sanskrit records stand in Latin letters
    if s is None or s != w and (s, w) != ('sa', 'la') or not any(c.isalpha() for c in x['text']): raise SystemExit('STOP: record %s, language field %r, writing %r: this program does not know what to do with it' % (x['id'], x['language'], w))
    return s
