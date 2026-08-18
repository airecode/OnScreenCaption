"""WASAPI loopback capture, direct against the COM API via ctypes.

Written by hand rather than taken from a library because the obvious candidate,
`soundcard`, is not memory-safe on this hardware: its `_Device` re-enumerates
the endpoint on every property access and calls methods through a device
pointer whose owning enumerator has already been released. Measured on a
Snapdragon X Plus, roughly one run in four dies with an access violation or a
heap corruption - including runs that only open a recorder and never touch a
property. A captioning tool that randomly kills its own process is not usable,
and the failure is inside a dependency, so the fix has to be to stop using it.

Doing it directly is also the lighter option: no cffi, no wheels, nothing but
the standard library, which is exactly what you want on Windows-on-ARM.

Only the pieces On Screen Caption needs are bound - enumerate render endpoints, open the
default (or a named) one in loopback mode, and pull float32 frames off it.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import POINTER, byref, c_uint32, c_uint64, c_void_p, c_wchar_p
from ctypes.wintypes import DWORD, WORD

import numpy as np

from .log import get

log = get("wasapi")

_ole32 = ctypes.oledll.ole32
_ole32_cdecl = ctypes.windll.ole32

# --------------------------------------------------------------------------- #
# COM plumbing
# --------------------------------------------------------------------------- #

COINIT_MULTITHREADED = 0x0
CLSCTX_ALL = 0x17

S_OK = 0
AUDCLNT_S_BUFFER_EMPTY = 0x08890001
AUDCLNT_E_DEVICE_INVALIDATED = -2004287480  # 0x88890004


class GUID(ctypes.Structure):
    _fields_ = [("Data1", DWORD), ("Data2", WORD), ("Data3", WORD), ("Data4", ctypes.c_ubyte * 8)]

    def __init__(self, text: str = ""):
        super().__init__()
        if text:
            _ole32.CLSIDFromString(ctypes.create_unicode_buffer(text), byref(self))


CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
IID_IMMDeviceEnumerator = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
IID_IAudioClient = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
IID_IAudioCaptureClient = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")

KSDATAFORMAT_SUBTYPE_PCM = GUID("{00000001-0000-0010-8000-00AA00389B71}")
KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = GUID("{00000003-0000-0010-8000-00AA00389B71}")

# EDataFlow / ERole / device state
E_RENDER, E_CAPTURE = 0, 1
ROLE_CONSOLE, ROLE_MULTIMEDIA = 0, 1
DEVICE_STATE_ACTIVE = 0x1

# IAudioClient
AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2

WAVE_FORMAT_PCM = 1
WAVE_FORMAT_IEEE_FLOAT = 3
WAVE_FORMAT_EXTENSIBLE = 0xFFFE

REFTIMES_PER_SEC = 10_000_000  # 100-ns units


class PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", GUID), ("pid", DWORD)]


class PROPVARIANT(ctypes.Structure):
    # Only the header plus enough payload for VT_LPWSTR, which is all we read.
    _fields_ = [
        ("vt", WORD), ("wReserved1", WORD), ("wReserved2", WORD), ("wReserved3", WORD),
        ("data", c_void_p * 2),
    ]


VT_LPWSTR = 31
PKEY_Device_FriendlyName = PROPERTYKEY()
PKEY_Device_FriendlyName.fmtid = GUID("{A45C254E-DF1C-4EFD-8020-67D146A850E0}")
PKEY_Device_FriendlyName.pid = 14


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", WORD), ("nChannels", WORD), ("nSamplesPerSec", DWORD),
        ("nAvgBytesPerSec", DWORD), ("nBlockAlign", WORD), ("wBitsPerSample", WORD),
        ("cbSize", WORD),
    ]


class WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _fields_ = [
        ("Format", WAVEFORMATEX), ("wValidBitsPerSample", WORD),
        ("dwChannelMask", DWORD), ("SubFormat", GUID),
    ]


def _method(ptr: c_void_p, index: int, *argtypes):
    """Bind vtable slot `index` of the COM object at `ptr`.

    restype=HRESULT makes ctypes raise OSError on a failed call, so every
    binding below gets error checking without an explicit test.
    """
    vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *argtypes)
    return proto(vtbl[index])


def _release(ptr: c_void_p | None) -> None:
    if ptr:
        vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
        ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(vtbl[2])(ptr)


# -- vtable indices ---------------------------------------------------------- #
# IUnknown occupies 0-2 in every interface.

class _IMMDeviceEnumerator:
    EnumAudioEndpoints = 3
    GetDefaultAudioEndpoint = 4
    GetDevice = 5


class _IMMDeviceCollection:
    GetCount = 3
    Item = 4


class _IMMDevice:
    Activate = 3
    OpenPropertyStore = 4
    GetId = 5
    GetState = 6


class _IPropertyStore:
    GetValue = 5


class _IAudioClient:
    Initialize = 3
    GetBufferSize = 4
    GetCurrentPadding = 6
    IsFormatSupported = 7
    GetMixFormat = 8
    GetDevicePeriod = 9
    Start = 10
    Stop = 11
    Reset = 12
    GetService = 14


class _IAudioCaptureClient:
    GetBuffer = 3
    ReleaseBuffer = 4
    GetNextPacketSize = 5


# --------------------------------------------------------------------------- #
# Thread-local COM lifetime
# --------------------------------------------------------------------------- #

class ComApartment:
    """CoInitializeEx/CoUninitialize as a context manager.

    COM is per-thread, so the capture thread must initialise its own apartment;
    inheriting the main thread's is not a thing.
    """

    def __init__(self) -> None:
        self._ok = False

    def __enter__(self) -> "ComApartment":
        hr = _ole32_cdecl.CoInitializeEx(None, COINIT_MULTITHREADED)
        # S_FALSE means already initialised on this thread - still ours to balance.
        self._ok = hr in (0, 1)
        if hr < 0:
            raise OSError(f"CoInitializeEx failed: 0x{hr & 0xFFFFFFFF:08X}")
        return self

    def __exit__(self, *exc) -> None:
        if self._ok:
            _ole32_cdecl.CoUninitialize()
        self._ok = False


def _enumerator() -> c_void_p:
    ptr = c_void_p()
    _ole32.CoCreateInstance(
        byref(CLSID_MMDeviceEnumerator), None, CLSCTX_ALL,
        byref(IID_IMMDeviceEnumerator), byref(ptr),
    )
    return ptr


def _device_name(device: c_void_p) -> str:
    store = c_void_p()
    _method(device, _IMMDevice.OpenPropertyStore, DWORD, POINTER(c_void_p))(
        device, 0, byref(store)
    )
    try:
        pv = PROPVARIANT()
        _method(store, _IPropertyStore.GetValue, POINTER(PROPERTYKEY), POINTER(PROPVARIANT))(
            store, byref(PKEY_Device_FriendlyName), byref(pv)
        )
        try:
            if pv.vt != VT_LPWSTR or not pv.data[0]:
                return "<unnamed device>"
            return ctypes.cast(pv.data[0], c_wchar_p).value or "<unnamed device>"
        finally:
            _ole32_cdecl.PropVariantClear(byref(pv))
    finally:
        _release(store)


def _device_id(device: c_void_p) -> str:
    out = c_wchar_p()
    _method(device, _IMMDevice.GetId, POINTER(c_wchar_p))(device, byref(out))
    value = out.value or ""
    _ole32_cdecl.CoTaskMemFree(out)
    return value


# --------------------------------------------------------------------------- #
# Public surface
# --------------------------------------------------------------------------- #

def list_render_devices() -> list[dict]:
    """Active render endpoints - every one of these can be captured in loopback."""
    with ComApartment():
        enum = _enumerator()
        try:
            default_id = ""
            try:
                dev = c_void_p()
                _method(enum, _IMMDeviceEnumerator.GetDefaultAudioEndpoint,
                        c_uint32, c_uint32, POINTER(c_void_p))(
                    enum, E_RENDER, ROLE_MULTIMEDIA, byref(dev))
                try:
                    default_id = _device_id(dev)
                finally:
                    _release(dev)
            except OSError:
                pass  # no default endpoint, e.g. everything disabled

            collection = c_void_p()
            _method(enum, _IMMDeviceEnumerator.EnumAudioEndpoints,
                    c_uint32, DWORD, POINTER(c_void_p))(
                enum, E_RENDER, DEVICE_STATE_ACTIVE, byref(collection))
            try:
                count = c_uint32()
                _method(collection, _IMMDeviceCollection.GetCount, POINTER(c_uint32))(
                    collection, byref(count))
                rows = []
                for i in range(count.value):
                    dev = c_void_p()
                    _method(collection, _IMMDeviceCollection.Item, c_uint32, POINTER(c_void_p))(
                        collection, i, byref(dev))
                    try:
                        dev_id = _device_id(dev)
                        rows.append({
                            "name": _device_name(dev),
                            "id": dev_id,
                            "is_default": dev_id == default_id,
                        })
                    finally:
                        _release(dev)
                return rows
            finally:
                _release(collection)
        finally:
            _release(enum)


class LoopbackStream:
    """An open WASAPI loopback capture on one render endpoint.

    Must be created and used on a single thread: COM apartments and the
    IAudioClient are both thread-affine.
    """

    def __init__(self, device_hint: str = "", buffer_seconds: float = 1.0):
        self.device_hint = device_hint
        self.buffer_seconds = buffer_seconds
        self.device_name = ""
        self.sample_rate = 0
        self.channels = 0

        self._com = ComApartment()
        self._enum: c_void_p | None = None
        self._device: c_void_p | None = None
        self._client: c_void_p | None = None
        self._capture: c_void_p | None = None
        self._fmt_ptr: c_void_p | None = None
        self._dtype = np.float32
        self._scale = 1.0
        self._closed = False

    # -- setup ------------------------------------------------------------- #

    def open(self) -> "LoopbackStream":
        self._com.__enter__()
        try:
            self._enum = _enumerator()
            self._device = self._select_device()
            self.device_name = _device_name(self._device)

            client = c_void_p()
            _method(self._device, _IMMDevice.Activate,
                    POINTER(GUID), DWORD, c_void_p, POINTER(c_void_p))(
                self._device, byref(IID_IAudioClient), CLSCTX_ALL, None, byref(client))
            self._client = client

            fmt_ptr = POINTER(WAVEFORMATEX)()
            _method(self._client, _IAudioClient.GetMixFormat, POINTER(POINTER(WAVEFORMATEX)))(
                self._client, byref(fmt_ptr))
            self._fmt_ptr = ctypes.cast(fmt_ptr, c_void_p)
            self._read_format(fmt_ptr)

            # Shared mode must use the engine's own mix format verbatim; there is
            # no negotiation for loopback, so we convert on our side instead.
            duration = int(self.buffer_seconds * REFTIMES_PER_SEC)
            _method(self._client, _IAudioClient.Initialize,
                    c_uint32, DWORD, ctypes.c_longlong, ctypes.c_longlong,
                    POINTER(WAVEFORMATEX), POINTER(GUID))(
                self._client, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
                duration, 0, fmt_ptr, None)

            capture = c_void_p()
            _method(self._client, _IAudioClient.GetService, POINTER(GUID), POINTER(c_void_p))(
                self._client, byref(IID_IAudioCaptureClient), byref(capture))
            self._capture = capture

            _method(self._client, _IAudioClient.Start)(self._client)
            log.info(
                "loopback open: %r @ %d Hz, %d ch",
                self.device_name, self.sample_rate, self.channels,
            )
            return self
        except BaseException:
            self.close()
            raise

    def _select_device(self) -> c_void_p:
        if not self.device_hint:
            dev = c_void_p()
            _method(self._enum, _IMMDeviceEnumerator.GetDefaultAudioEndpoint,
                    c_uint32, c_uint32, POINTER(c_void_p))(
                self._enum, E_RENDER, ROLE_MULTIMEDIA, byref(dev))
            return dev

        hint = self.device_hint.lower()
        collection = c_void_p()
        _method(self._enum, _IMMDeviceEnumerator.EnumAudioEndpoints,
                c_uint32, DWORD, POINTER(c_void_p))(
            self._enum, E_RENDER, DEVICE_STATE_ACTIVE, byref(collection))
        try:
            count = c_uint32()
            _method(collection, _IMMDeviceCollection.GetCount, POINTER(c_uint32))(
                collection, byref(count))
            for i in range(count.value):
                dev = c_void_p()
                _method(collection, _IMMDeviceCollection.Item, c_uint32, POINTER(c_void_p))(
                    collection, i, byref(dev))
                if hint in _device_name(dev).lower():
                    return dev
                _release(dev)
        finally:
            _release(collection)
        raise RuntimeError(
            f"no active output device matching {self.device_hint!r}; "
            f"run `python -m onscreencaption --list-devices`"
        )

    def _read_format(self, fmt_ptr) -> None:
        fmt = fmt_ptr[0]
        self.sample_rate = int(fmt.nSamplesPerSec)
        self.channels = int(fmt.nChannels)
        bits = int(fmt.wBitsPerSample)
        tag = int(fmt.wFormatTag)

        if tag == WAVE_FORMAT_EXTENSIBLE:
            ext = ctypes.cast(fmt_ptr, POINTER(WAVEFORMATEXTENSIBLE))[0]
            sub = ext.SubFormat
            if bytes(sub.Data4) == bytes(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.Data4) and \
                    sub.Data1 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.Data1:
                tag = WAVE_FORMAT_IEEE_FLOAT
            else:
                tag = WAVE_FORMAT_PCM

        if tag == WAVE_FORMAT_IEEE_FLOAT and bits == 32:
            self._dtype, self._scale = np.float32, 1.0
        elif tag == WAVE_FORMAT_PCM and bits == 16:
            self._dtype, self._scale = np.int16, 1.0 / 32768.0
        elif tag == WAVE_FORMAT_PCM and bits == 32:
            self._dtype, self._scale = np.int32, 1.0 / 2147483648.0
        else:
            raise RuntimeError(
                f"unsupported mix format: tag={tag}, {bits}-bit. "
                "Set the output device to 16-bit or 32-bit float in Sound settings."
            )

    # -- reading ------------------------------------------------------------ #

    def read(self) -> np.ndarray:
        """Drain every queued packet. Returns (frames, channels) float32.

        Empty when nothing is playing: WASAPI loopback emits no packets at all
        while the endpoint is idle, which is why silence costs nothing here.
        """
        if self._closed or not self._capture:
            return np.zeros((0, max(self.channels, 1)), dtype=np.float32)

        get_next = _method(self._capture, _IAudioCaptureClient.GetNextPacketSize,
                           POINTER(c_uint32))
        get_buffer = _method(
            self._capture, _IAudioCaptureClient.GetBuffer,
            POINTER(POINTER(ctypes.c_byte)), POINTER(c_uint32),
            POINTER(DWORD), POINTER(c_uint64), POINTER(c_uint64),
        )
        release = _method(self._capture, _IAudioCaptureClient.ReleaseBuffer, c_uint32)

        blocks: list[np.ndarray] = []
        packet = c_uint32()
        get_next(self._capture, byref(packet))
        while packet.value > 0:
            data = POINTER(ctypes.c_byte)()
            frames = c_uint32()
            flags = DWORD()
            get_buffer(self._capture, byref(data), byref(frames), byref(flags), None, None)
            n = frames.value
            if n:
                if flags.value & AUDCLNT_BUFFERFLAGS_SILENT:
                    blocks.append(np.zeros((n, self.channels), dtype=np.float32))
                else:
                    raw = ctypes.string_at(
                        data, n * self.channels * np.dtype(self._dtype).itemsize
                    )
                    arr = np.frombuffer(raw, dtype=self._dtype).reshape(n, self.channels)
                    blocks.append(arr.astype(np.float32) * self._scale)
            release(self._capture, n)
            get_next(self._capture, byref(packet))

        if not blocks:
            return np.zeros((0, self.channels), dtype=np.float32)
        return np.concatenate(blocks, axis=0)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._client:
                try:
                    _method(self._client, _IAudioClient.Stop)(self._client)
                except OSError:
                    pass
        finally:
            _release(self._capture)
            _release(self._client)
            _release(self._device)
            _release(self._enum)
            if self._fmt_ptr:
                _ole32_cdecl.CoTaskMemFree(self._fmt_ptr)
            self._capture = self._client = self._device = self._enum = None
            self._fmt_ptr = None
            self._com.__exit__(None, None, None)

    def __enter__(self) -> "LoopbackStream":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()


def record_for(seconds: float, device_hint: str = "") -> tuple[np.ndarray, int, str]:
    """Convenience helper used by the diagnostics: capture N seconds."""
    with LoopbackStream(device_hint) as stream:
        chunks, deadline = [], time.monotonic() + seconds
        while time.monotonic() < deadline:
            block = stream.read()
            if block.size:
                chunks.append(block)
            time.sleep(0.01)
        audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, stream.channels), np.float32)
        return audio, stream.sample_rate, stream.device_name
