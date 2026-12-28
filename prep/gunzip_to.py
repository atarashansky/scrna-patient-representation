"""python3 -P prep/gunzip_to.py <in.gz> <out>   Stream-decompress one gzip file (no archive members, so no path traversal)."""
import sys, gzip, shutil, os
assert not os.path.exists(sys.argv[2]); shutil.copyfileobj(gzip.open(sys.argv[1], 'rb'), open(sys.argv[2], 'wb'), 1 << 24); print(os.path.getsize(sys.argv[2]))
