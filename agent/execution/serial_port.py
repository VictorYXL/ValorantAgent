"""Runtime subset of the GameSkill Pico backend_hid module."""

import sys
import ctypes
from ctypes import wintypes

if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    DTR_CONTROL_ENABLE = 0x01
    RTS_CONTROL_ENABLE = 0x01

    class DCB(ctypes.Structure):

        _fields_ = [
            ("DCBlength", wintypes.DWORD),
            ("BaudRate", wintypes.DWORD),
            ("fBitFields", wintypes.DWORD),
            ("wReserved", wintypes.WORD),
            ("XonLim", wintypes.WORD),
            ("XoffLim", wintypes.WORD),
            ("ByteSize", wintypes.BYTE),
            ("Parity", wintypes.BYTE),
            ("StopBits", wintypes.BYTE),
            ("XonChar", ctypes.c_char),
            ("XoffChar", ctypes.c_char),
            ("ErrorChar", ctypes.c_char),
            ("EofChar", ctypes.c_char),
            ("EvtChar", ctypes.c_char),
            ("wReserved1", wintypes.WORD),
        ]

    class COMMTIMEOUTS(ctypes.Structure):
        _fields_ = [
            ("ReadIntervalTimeout", wintypes.DWORD),
            ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
            ("ReadTotalTimeoutConstant", wintypes.DWORD),
            ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
            ("WriteTotalTimeoutConstant", wintypes.DWORD),
        ]

    _k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.WriteFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    _k32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    _k32.SetCommState.argtypes = (wintypes.HANDLE, ctypes.POINTER(DCB))
    _k32.GetCommState.argtypes = (wintypes.HANDLE, ctypes.POINTER(DCB))
    _k32.SetCommTimeouts.argtypes = (wintypes.HANDLE, ctypes.POINTER(COMMTIMEOUTS))
    _k32.PurgeComm.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    PURGE_RXCLEAR = 0x0008
    PURGE_TXCLEAR = 0x0004


class SerialError(OSError):
    pass


class WinSerial:
    """Windows serial I/O (8N1)."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        if sys.platform != "win32":
            raise SerialError("WinSerial requires Windows")
        self.port = port
        path = port if port.startswith("\\\\.\\") else f"\\\\.\\{port}"
        handle = _k32.CreateFileW(
            path,
            GENERIC_READ | GENERIC_WRITE,
            0,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle == INVALID_HANDLE_VALUE or handle is None:
            err = ctypes.get_last_error()
            raise SerialError(f"Cannot open {port} (WinError={err})")
        self._h = handle
        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        if not _k32.GetCommState(self._h, ctypes.byref(dcb)):
            self.close()
            raise SerialError("GetCommState failed")

        dcb.BaudRate = baud
        dcb.ByteSize = 8
        dcb.Parity = 0  # NOPARITY
        dcb.StopBits = 0  # ONESTOPBIT
        if not _k32.SetCommState(self._h, ctypes.byref(dcb)):
            self.close()
            raise SerialError("SetCommState failed")
        to = COMMTIMEOUTS()

        to.ReadIntervalTimeout = 0xFFFFFFFF
        to.ReadTotalTimeoutMultiplier = 0
        to.ReadTotalTimeoutConstant = 0
        to.WriteTotalTimeoutMultiplier = 0
        to.WriteTotalTimeoutConstant = 500
        _k32.SetCommTimeouts(self._h, ctypes.byref(to))
        _k32.PurgeComm(self._h, PURGE_RXCLEAR | PURGE_TXCLEAR)

    def write(self, data: bytes) -> None:
        if not data:
            return
        written = wintypes.DWORD(0)
        buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
        ok = _k32.WriteFile(self._h, buf, len(data), ctypes.byref(written), None)
        if not ok or written.value != len(data):
            raise SerialError(f"WriteFile failed written={written.value}/{len(data)}")

    def read(self, max_bytes: int = 256) -> bytes:
        buf = (ctypes.c_char * max_bytes)()
        n = wintypes.DWORD(0)
        ok = _k32.ReadFile(self._h, buf, max_bytes, ctypes.byref(n), None)
        if not ok:
            return b""
        return bytes(buf[: n.value])

    def close(self) -> None:
        if getattr(self, "_h", None):
            _k32.CloseHandle(self._h)
            self._h = None

    def __enter__(self) -> "WinSerial":
        return self

    def __exit__(self, *args) -> None:
        self.close()
