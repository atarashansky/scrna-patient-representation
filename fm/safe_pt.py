"""Read a torch zip checkpoint (.pt) with a strict allow-list, into numpy arrays. No code from the file can run: only numpy array
reconstruction, OrderedDict and tensor rebuilding (re-implemented here) are permitted. Needed for files that torch's own
weights_only loader refuses (object-dtype numpy arrays such as gene-name lists)."""
import pickle, zipfile, collections, numpy as np
DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16, 'LongStorage': np.int64, 'IntStorage': np.int32, 'ShortStorage': np.int16, 'CharStorage': np.int8, 'ByteStorage': np.uint8, 'BoolStorage': np.bool_}
class _S:                                   # stands in for a torch storage class
    def __init__(s, name): s.name = name
def _rebuild(storage, offset, size, stride, *a):
    if not size: return storage[offset:offset + 1].reshape(())
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=[x * storage.itemsize for x in stride]).copy()
def _param(data, requires_grad=False, hooks=None): return data
def load(path):
    z = zipfile.ZipFile(path); pk = [n for n in z.namelist() if n.endswith('data.pkl')][0]; root = pk[:-len('data.pkl')]
    class U(pickle.Unpickler):
        def find_class(s, m, n):
            if m in ('numpy.core.multiarray', 'numpy._core.multiarray') and n in ('_reconstruct', 'scalar'): return getattr(np._core.multiarray, n)
            if (m, n) == ('numpy', 'ndarray'): return np.ndarray
            if (m, n) == ('numpy', 'dtype'): return np.dtype
            if (m, n) == ('_codecs', 'encode'): import codecs; return codecs.encode          # str -> bytes, used by numpy's pickles
            if m == 'collections' and n in ('OrderedDict', 'defaultdict'): return getattr(collections, n)
            if m in ('builtins', '__builtin__') and n in ('dict', 'list', 'set', 'int', 'float', 'str', 'tuple', 'bytes', 'bool', 'frozenset'): return getattr(__import__('builtins'), n)
            if (m, n) == ('torch._utils', '_rebuild_tensor_v2'): return _rebuild
            if (m, n) == ('torch._utils', '_rebuild_parameter'): return _param
            if m == 'torch' and n in DT: return _S(n)
            raise pickle.UnpicklingError(f'blocked {m}.{n}')
        def persistent_load(s, pid):
            assert pid[0] == 'storage'; return np.frombuffer(z.read(f'{root}data/{pid[2]}'), dtype=DT[pid[1].name])
    return U(z.open(pk)).load()
