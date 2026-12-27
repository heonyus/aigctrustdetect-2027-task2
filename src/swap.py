"""Stress test for formatting, made from training texts only: a human text gets the formatting habits of the LLM texts and the other way round (rates in logs/choices/shortcuts.txt). Words and their order stay."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
def swap(t, y, li, rng):
    if y == 0:      # human text in the dress of an LLM text
        if li == 2:     # the lost quotation marks come back where their blanks are; paragraphs with a blank line
            t = re.sub(r'([\uff1a:]) ?([^ \n]{1,120}?[\u3002\uff01\uff1f!?])(?= |\n|$)', '\\1\u201c\\2\u201d', t); t = re.sub(r'[ \u3000]+', '', t); t = re.sub(r'\n+', '\n\n', t)
        else:
            t = U.normalize('NFC', t); t = re.sub(r'[\[\](){}<>\u27e8\u27e9|*\u2020\u2021]|\d+', '', t)
            if li == 1: t = re.sub('[A-Za-z]+', '', t)
            t = re.sub(r'[ \t]{2,}', ' ', t).strip()
            if li in (1, 3): t = t[:1].upper() + t[1:]; t = t[:int(len(t) * rng.uniform(.85, 1))] if li == 1 and rng.random() < .4 else t
        return t.strip()
    if li == 2: t = re.sub('[\u201c\u201d\u2018\u2019\u300c-\u300f"\']', ' ', t); return re.sub(r'\n\s*\n', '\n', t).strip()      # LLM text in the dress of a human text
    t = re.sub(r'\n\s*\n', '\n', t).strip()
    if li == 0: return re.sub(' *\n *', '\n', re.sub('([\u064b-\u0650\u0652])(\u0651)', '\\2\\1', re.sub('(\u0651)([\u064b-\u0650\u0652])', '\\1\\2', re.sub('\\*|[.\u060c]$', '', t))))
    t = re.sub(r'\s*\n\s*', ' ', t); k = max(t.rfind(c) for c in '.;\u00b7\u0387?!'); t = t[:k + 1] if k > len(t) * .5 else t; t = t[:1].lower() + t[1:]
    if li == 1: t = ''.join({'\u03ac': '\u1f71', '\u03ad': '\u1f73', '\u03ae': '\u1f75', '\u03af': '\u1f77', '\u03cc': '\u1f79', '\u03cd': '\u1f7b', '\u03ce': '\u1f7d'}.get(c, c) for c in t) if rng.random() < .45 else t      # the second accent coding of Greek, as in 46% of the human texts
    return t

# Punctuation the other way round, a check that the entry does not use: human texts get marks at random word ends, LLM texts lose all of theirs. Words and their order stay.
MARKS = re.compile('[,.;:!?\u0387\u00b7\u060c\u061b\u061f\u3002\uff0c\uff1b\uff1a\uff01\uff1f\u3001]')
KIND = [('\u060c.:\u061f', (.6, .25, .1, .05)), (',.\u00b7;', (.6, .3, .07, .03)), ('\uff0c\u3002\uff1a\uff1f', (.65, .24, .06, .05)), (',.;:', (.65, .25, .05, .05))]; RATE = (1.5, 2.6, 19., 3.2)      # kinds and marks per 100 letters: Arabic like printed modern editions, the others like the LLM texts of the training set
def repunct(t, y, li, rng):
    t = MARKS.sub(' ' if li != 2 else '', t); t = re.sub(r' {2,}', ' ', t)
    if y: return t.strip()
    k, p = KIND[li]; L = sum(c.isalpha() for c in t); n = max(1, int(round(L / 100 * RATE[li] * rng.uniform(.6, 1.4))))
    spot = [i for i in range(1, len(t)) if (t[i] == ' ' if li != 2 else t[i].isalpha()) and t[i - 1].isalpha()] or [len(t)]; hit = set(rng.choice(spot, min(n, len(spot)), replace=False).tolist())
    return ''.join((k[int(rng.choice(len(k), p=p))] if i in hit else '') + c for i, c in enumerate(t)).strip() + ('' if li == 0 and rng.random() < .5 else k[1])
