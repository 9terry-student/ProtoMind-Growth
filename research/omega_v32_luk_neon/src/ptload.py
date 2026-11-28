"""Torch-free reader for torch.save zip checkpoints (CPU tensors -> numpy arrays)."""
import pickle, zipfile, collections
import numpy as np

_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64,
       "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8, "HalfStorage": np.float16,
       "ShortStorage": np.int16, "CharStorage": np.int8, "BFloat16Storage": None}


class _StorageType:
    def __init__(self, name): self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    arr, = storage
    if len(size) == 0:
        return arr[offset].copy()
    item = arr.itemsize
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * item for s in stride)).copy()


def _rebuild_parameter(data, requires_grad, hooks, *a):
    return data


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix, self.cache = zf, prefix, {}

    def find_class(self, mod, name):
        if mod == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if mod == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _rebuild_parameter
        if mod == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if mod == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if mod == "torch" and name == "Size":
            return tuple
        if mod == "torch" and name in ("device", "dtype"):
            return lambda *a: a
        if mod.startswith("torch"):
            return lambda *a, **k: ("torch-object", mod, name, a)
        return super().find_class(mod, name)

    def persistent_load(self, pid):
        typ, stype, key, loc, numel = pid
        if key not in self.cache:
            name = stype.name if isinstance(stype, _StorageType) else str(stype)
            raw = self.zf.read(f"{self.prefix}/data/{key}")
            self.cache[key] = (np.frombuffer(raw, dtype=_DT[name]).copy(),)
        return self.cache[key]


def load(path):
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
        prefix = pkl[: -len("/data.pkl")]
        with zf.open(pkl) as f:
            return _Unpickler(f, zf, prefix).load()
