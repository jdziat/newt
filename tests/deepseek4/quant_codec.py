#!/usr/bin/env python3
"""Round-trip a float32 matrix through Llama's own ggml quantizers (ctypes on libggml-base.so), so a quality study measures the exact codec the server runs.

    from quant_codec import Codec
    c = Codec("/path/to/libggml-base.so")
    w_hat = c.roundtrip(w, "Q4_K")            # float32 [rows, cols] -> quantize each row along cols -> dequantize
    nbytes = c.row_bytes("Q4_K", cols)

The library only has to export ggml_quantize_chunk / ggml_get_type_traits (libggml-base of any build of this repo does). Row length must be a multiple of the
type's block size (32, or 256 for the K / IQ4_XS types).
"""
from __future__ import annotations

import ctypes as C
import os

import numpy as np

TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20, "IQ4_XS": 23, "MXFP4": 39}


class _Traits(C.Structure):
    _fields_ = [("type_name", C.c_char_p), ("blck_size", C.c_int64), ("blck_size_interleave", C.c_int64), ("type_size", C.c_size_t),
                ("is_quantized", C.c_bool), ("to_float", C.c_void_p), ("from_float_ref", C.c_void_p)]


class Codec:
    def __init__(self, lib_path: str | None = None):
        lib_path = lib_path or os.environ.get("GGML_BASE_LIB") or os.path.expanduser("~/dsv4/build16f/bin/libggml-base.so")
        self.lib = C.CDLL(lib_path)
        self.lib.ggml_get_type_traits.restype = C.POINTER(_Traits)
        self.lib.ggml_get_type_traits.argtypes = [C.c_int]
        self.lib.ggml_quantize_chunk.restype = C.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_void_p]
        self._tofloat = C.CFUNCTYPE(None, C.c_void_p, C.c_void_p, C.c_int64)

    def traits(self, t: str) -> _Traits:
        return self.lib.ggml_get_type_traits(TYPES[t]).contents

    def row_bytes(self, t: str, cols: int) -> int:
        tr = self.traits(t)
        assert cols % tr.blck_size == 0, f"{t}: row length {cols} is not a multiple of {tr.blck_size}"
        return cols // tr.blck_size * tr.type_size

    def quantize(self, w: np.ndarray, t: str, imatrix: np.ndarray | None = None) -> np.ndarray:
        """float32 [rows, cols] -> uint8 [rows, row_bytes]"""
        w = np.ascontiguousarray(w, dtype=np.float32)
        rows, cols = w.shape
        rb = self.row_bytes(t, cols)
        dst = np.empty((rows, rb), dtype=np.uint8)
        im = None
        if imatrix is not None:
            imatrix = np.ascontiguousarray(imatrix, dtype=np.float32)
            assert imatrix.shape == (cols,)
            im = imatrix.ctypes.data
        n = self.lib.ggml_quantize_chunk(TYPES[t], w.ctypes.data, dst.ctypes.data, 0, rows, cols, im)
        assert n == rows * rb, (n, rows * rb)
        return dst

    def dequantize(self, q: np.ndarray, t: str, cols: int) -> np.ndarray:
        """uint8 [rows, row_bytes] -> float32 [rows, cols]"""
        q = np.ascontiguousarray(q, dtype=np.uint8)
        rows = q.shape[0]
        out = np.empty((rows, cols), dtype=np.float32)
        fn = self._tofloat(self.traits(t).to_float)
        rb = self.row_bytes(t, cols)
        assert q.shape[1] == rb
        fn(q.ctypes.data, out.ctypes.data, rows * cols)   # rows are contiguous and each a whole number of blocks
        return out

    def roundtrip(self, w: np.ndarray, t: str, imatrix: np.ndarray | None = None) -> np.ndarray:
        return self.dequantize(self.quantize(w, t, imatrix), t, w.shape[1])


def rel_l2(a: np.ndarray, ref: np.ndarray) -> float:
    a = a.astype(np.float64)
    ref = ref.astype(np.float64)
    return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-30))
