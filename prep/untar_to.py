"""python3 -P prep/untar_to.py <archive.tar> <new empty dir> [substring]   Extracts regular files (optionally only names containing
substring) into a new directory after checking every member name (flat or relative, no '..', no absolute path, no links)."""
import sys, os, tarfile
t = tarfile.open(sys.argv[1]); out = sys.argv[2]; sub = sys.argv[3] if len(sys.argv) > 3 else ''; os.makedirs(out); n = 0
for m in t:
    assert not m.name.startswith('/') and '..' not in m.name.split('/') and not m.issym() and not m.islnk(), m.name
    if m.isfile() and sub in m.name:
        p = os.path.join(out, m.name); os.makedirs(os.path.dirname(p), exist_ok=True)
        with t.extractfile(m) as a, open(p, 'wb') as b:
            while (blk := a.read(1 << 24)): b.write(blk)
        n += 1
print('extracted', n, 'files to', out)
