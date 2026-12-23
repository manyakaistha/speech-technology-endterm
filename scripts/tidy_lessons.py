"""python3 scripts/tidy_lessons.py   : fixes two slips in every lesson. Safe to run again.
1. A sentence typed straight after a list is swallowed by the last bullet. Put a blank line between them.
2. A link that names a page (starts with a capital) uses the page's real title."""
import glob, json, re

NAME = {t['id']: t['name'] for t in json.load(open('data/topics.json'))['topics']}; NAME['foundations'] = 'Maths you need first'

ITEM = re.compile(r'^(\s*)([-*]|\d+\.) ')
for path in sorted(glob.glob('content/learn/*.md')):
    out, in_list, fence, held, n = [], False, False, False, 0
    for line in open(path).read().split('\n'):
        if line.lstrip().startswith('```'): fence = not fence
        if '<figure' in line: held = True
        if not fence and not held:
            if ITEM.match(line): in_list = True
            elif not line.strip(): in_list = False
            elif in_list and not line.startswith((' ', '\t', ':::', '|', '$$', '#', '```', '{{')): out.append(''); in_list = False; n += 1
        if '</figure>' in line: held = False
        out.append(line)
    text = re.sub(r'\[([A-Z][^\]]*)\]\(learn-(\w+)\.html\)', lambda m: f'[{NAME[m[2]]}](learn-{m[2]}.html)', '\n'.join(out)); out = text.split('\n')
    if text != open(path).read(): open(path, 'w').write('\n'.join(out)); print(path, n, 'list breaks fixed')
