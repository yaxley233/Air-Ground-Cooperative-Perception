"""Bounded lossless Zstandard frames using the installed native C API.

Each one-shot call owns its native context; no context is shared by workers.
No Python or CUDA environment upgrades are required.
"""
import ctypes
import ctypes.util

LIBRARY = ctypes.util.find_library('zstd')
if not LIBRARY:
    raise ImportError('quant8_zstd requires libzstd')
_lib = ctypes.CDLL(LIBRARY)
_size = ctypes.c_size_t
_lib.ZSTD_compressBound.argtypes = [_size]
_lib.ZSTD_compressBound.restype = _size
_lib.ZSTD_compress.argtypes = [ctypes.c_void_p, _size, ctypes.c_void_p, _size, ctypes.c_int]
_lib.ZSTD_compress.restype = _size
_lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, _size, ctypes.c_void_p, _size]
_lib.ZSTD_decompress.restype = _size
_lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, _size]
_lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
_lib.ZSTD_isError.argtypes = [_size]
_lib.ZSTD_isError.restype = ctypes.c_uint
_lib.ZSTD_getErrorName.argtypes = [_size]
_lib.ZSTD_getErrorName.restype = ctypes.c_char_p
MAX_SECTION_BYTES = 64 * 1024 * 1024


def _checked(size):
    if _lib.ZSTD_isError(size):
        raise ValueError('Zstandard: ' + _lib.ZSTD_getErrorName(size).decode())
    return size


def compress(raw, level=1):
    if len(raw) > MAX_SECTION_BYTES:
        raise ValueError('Observation section too large')
    buffer = ctypes.create_string_buffer(_checked(_lib.ZSTD_compressBound(len(raw))))
    length = _checked(_lib.ZSTD_compress(buffer, len(buffer), raw, len(raw), level))
    return buffer.raw[:length]


def decompress(frame, expected=None, limit=MAX_SECTION_BYTES):
    length = _lib.ZSTD_getFrameContentSize(frame, len(frame))
    # UNKNOWN and ERROR are large sentinel values; both are refused here.
    if length > limit or (expected is not None and length != expected):
        raise ValueError('Invalid or oversized Zstandard observation section')
    buffer = ctypes.create_string_buffer(max(1, length))
    actual = _checked(_lib.ZSTD_decompress(buffer, length, frame, len(frame)))
    if actual != length:
        raise ValueError('Zstandard decoded length mismatch')
    return buffer.raw[:length]
