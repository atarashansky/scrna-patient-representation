"""python3 -I prep/run_isolated.py <script.py> [args]
Runs a script in Python's isolated mode (-I: no current directory, no script directory, no PYTHON* variables on sys.path), which is how
downloaded files are read in this repo, while still finding the packages installed in the user site directory (h5py lives there).
Only that one directory is added, by its absolute path, after the standard ones."""
import sys, os, site, runpy
u = site.getusersitepackages()
if os.path.isdir(u) and u not in sys.path: sys.path.append(u)
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')
