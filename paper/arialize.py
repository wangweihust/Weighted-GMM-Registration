# Authors: Hangfeng, Wei
"""Optional helper. Rename embedded Liberation Sans fonts in a matplotlib PDF to the Arial PostScript names.
Liberation Sans is metric-compatible with Arial, so Illustrator on Windows maps the text to the
installed Arial and keeps it editable (no missing-font highlight)."""
import sys, re
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, DictionaryObject, IndirectObject

MAP = {'LiberationSans-BoldItalic': 'Arial-BoldItalicMT', 'LiberationSans-Bold': 'Arial-BoldMT',
       'LiberationSans-Italic': 'Arial-ItalicMT', 'LiberationSans': 'ArialMT',
       'LiberationSans-Regular': 'ArialMT'}
FAM = 'Arial'


def newname(n):
    base = re.sub(r'^[A-Z]{6}\+', '', n.lstrip('/'))
    return MAP.get(base)


def fix_font(f, seen):
    f = f.get_object()
    if id(f) in seen:
        return []
    seen.add(id(f))
    out = []
    bf = f.get('/BaseFont')
    if bf is not None:
        nn = newname(str(bf))
        if nn:
            f[NameObject('/BaseFont')] = NameObject('/' + nn); out.append((str(bf), nn))
        elif 'Liberation' not in str(bf):
            out.append((str(bf), 'UNCHANGED'))
    for d in f.get('/DescendantFonts', []) or []:
        out += fix_font(d, seen)
    fd = f.get('/FontDescriptor')
    if fd is not None:
        fd = fd.get_object()
        fn = fd.get('/FontName')
        if fn is not None and newname(str(fn)):
            fd[NameObject('/FontName')] = NameObject('/' + newname(str(fn)))
        if '/FontFamily' in fd:
            from pypdf.generic import TextStringObject
            fd[NameObject('/FontFamily')] = TextStringObject(FAM)
    return out


def walk_resources(res, seen, log):
    if res is None:
        return
    res = res.get_object()
    for _, f in (res.get('/Font') or {}).items():
        log += fix_font(f, seen)
    for _, x in (res.get('/XObject') or {}).items():
        x = x.get_object()
        if x.get('/Subtype') == '/Form':
            walk_resources(x.get('/Resources'), seen, log)


def arialize(src, dst):
    r = PdfReader(src); w = PdfWriter(clone_from=r)
    seen, log = set(), []
    for p in w.pages:
        walk_resources(p.get('/Resources'), seen, log)
    w.write(dst)
    return log


if __name__ == '__main__':
    print(arialize(sys.argv[1], sys.argv[2]))
