"""Which bold body values no record holds.

Every value the manuscript sets in bold is compared with every record the pipeline writes. A
value no record holds cannot be checked against anything, so the list this writes is the
statement of what the audits do not reach.

The scan once read its own output as a record, which made the result circular and hid four
values that a figure's data file did in fact hold. Two rules follow from that, and both are
enforced here rather than left to memory. An analysis intermediate carries the key
"_not_a_record" and is skipped, so no output of this kind is ever counted as evidence; a
hard-coded list of names to skip would fail the next time a file is added. And the record
globs below are the whole set of places the pipeline writes to, figure data files included,
because a glob that omits one overstates what is unheld.

Usage: body_record_scan.py
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import re, os, json, glob, collections

HOME = _R
OUT = HOME + '/audit/body_values_without_record.json'

BODY = ['ms/results.tex', 'ms/methods.tex', 'ms/discussion.tex', 'ms/introduction.tex',
        'ms/abstract.tex', 'ms/table1.tex'] + ['fig%d/caption_fig%d.tex' % (i, i) for i in range(1, 6)]

RECORD_GLOBS = ['audit/*.json', 'audit/*.csv', 'final/*.json', 'final/*.csv',
                'stat25/*.json', 'stat22/*.json', 'poc60/*.json', 'rebuild/*.json',
                'pcmrf_stat/*.csv', 'fig*/*_data.json', 'figS1/*_data.json',
                'si/si.tex', 'proto25/claims_v25.tex']


def norm(s):
    s = str(s).replace(',', '').replace('{', '').replace('}', '')
    try:
        return '%g' % float(s)
    except ValueError:
        return s


def load_records():
    recs = []
    for g in RECORD_GLOBS:
        for p in sorted(glob.glob(os.path.join(HOME, g))):
            try:
                txt = open(p, errors='ignore').read()
            except OSError:
                continue
            if p.endswith('.json'):
                try:
                    if isinstance(json.loads(txt), dict) and json.loads(txt).get('_not_a_record'):
                        continue
                except ValueError:
                    pass
            recs.append((os.path.relpath(p, HOME), txt.replace(',', '')))
    return recs


def main():
    bold = collections.OrderedDict()
    for f in BODY:
        s = open(os.path.join(HOME, f)).read()
        for m in re.finditer(r'\\textbf\{([-+]?[\d{},.]+)\}', s):
            e = bold.setdefault(norm(m.group(1)),
                                [m.group(1), set(), re.sub(r'\s+', ' ', s[max(0, m.start() - 70):m.end() + 20])])
            e[1].add(os.path.basename(f))

    recs = load_records()

    def held(n):
        cands = {n}
        try:
            f = float(n)
            if '.' in n:
                cands |= {('%.4f' % f).rstrip('0'), '%g' % round(f, 3)}
        except ValueError:
            pass
        for _name, txt in recs:
            for c in cands:
                if re.search(r'(?<![\d.])' + re.escape(c) + r'[\d]*(?![\d])', txt):
                    return True
        return False

    missing = [{'value': raw, 'files': sorted(fs), 'context': ctx}
               for n, (raw, fs, ctx) in bold.items() if not held(n)]
    json.dump({'_not_a_record': True,
               'records_searched': len(recs),
               'bold_values': len(bold),
               'without_record': missing},
              open(OUT, 'w'), indent=1, ensure_ascii=False)
    ceil = json.load(open(HOME + '/audit/body_record_baseline.json'))['without_record_ceiling']
    print('records searched %d | bold values %d | without record %d | recorded ceiling %d'
          % (len(recs), len(bold), len(missing), ceil))
    for m in missing:
        print('  %-10s %-14s ...%s...' % (m['value'], ','.join(m['files']), m['context'][:80]))
    if len(missing) > ceil:
        print('REGRESSION: the manuscript states a quantity that no record behind it writes down.')


if __name__ == '__main__':
    main()
