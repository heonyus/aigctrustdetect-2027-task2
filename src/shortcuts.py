# Formatting traits in the official training set, nothing else is read (python src/shortcuts.py data/train/2_train.json): share of texts with each surface trait, human vs each generator.
import json,sys,re,unicodedata as U,collections
d=json.load(open(sys.argv[1]))
q=re.compile('[\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f"\u00ab\u00bb\']')
F={
 'newline':lambda t:'\n' in t,
 'blank line':lambda t:'\n\n' in t,
 'space before newline':lambda t:bool(re.search(r'[ \u3000]\n',t)),
 'double space':lambda t:'  ' in t,
 'any space':lambda t:' ' in t,
 'quote mark':lambda t:bool(q.search(t)),
 'bracket ()[]<>{}':lambda t:bool(re.search(r'[\[\](){}<>\u3008-\u300b\u27e8\u27e9]',t)),
 'digit':lambda t:any(c.isdigit() for c in t),
 'asterisk/dagger':lambda t:bool(re.search('[*\u2020\u2021#_|]',t)),
 'dash':lambda t:bool(re.search('[\u2013\u2014\u2015]|--',t)),
 'ellipsis':lambda t:'\u2026' in t or '...' in t,
 'latin letters':lambda t:bool(re.search('[A-Za-z]',t)),
 'starts lowercase':lambda t:t.strip()[:1].islower(),
 'ends in stop':lambda t:t.strip()[-1:] in '.!?\u3002\uff01\uff1f\u201d\u300d\u00b7;:\u061f',
 'ends in letter':lambda t:t.strip()[-1:].isalpha(),
 'not NFC':lambda t:U.normalize('NFC',t)!=t,
 'combining marks':lambda t:sum(U.combining(c)>0 for c in t)/len(t)>.05,
 'letter v (Latin)':lambda t:'v' in t,
 'letter j (Latin)':lambda t:'j' in t,
 'edge space':lambda t:t!=t.strip(),
}
for li in range(4):
    base=li*5000; print('\n##',d[base]['language']); 
    H=list({x['HWT'] for x in d[base:base+5000]}); G=[[x['LGT'] for x in d[base+b*1000:base+b*1000+1000]] for b in range(5)]
    print('%-22s %6s | %s'%('trait','human',' '.join('  gen%d'%b for b in range(5))))
    for n,f in F.items():
        r=[100*sum(map(f,T))/len(T) for T in [H]+G]
        if max(r)>.5: print('%-22s %6.1f | %s'%(n,r[0],' '.join('%6.1f'%x for x in r[1:])))
