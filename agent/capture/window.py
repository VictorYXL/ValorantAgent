import ctypes as c
from pathlib import Path

u = c.WinDLL("user32", use_last_error=True)
k = c.WinDLL("kernel32", use_last_error=True)
u.GetForegroundWindow.restype = k.OpenProcess.restype = c.c_void_p
k.CloseHandle.argtypes = [c.c_void_p]
k.QueryFullProcessImageNameW.argtypes = [
    c.c_void_p,
    c.c_uint,
    c.c_wchar_p,
    c.POINTER(c.c_uint),
]
u.GetAsyncKeyState.restype = c.c_short

u.SetProcessDPIAware()


def game():
    hwnd = u.GetForegroundWindow()
    pid = c.c_uint()
    u.GetWindowThreadProcessId(c.c_void_p(hwnd), c.byref(pid))
    proc = k.OpenProcess(0x1000, False, pid.value)
    if proc:
        try:
            path = c.create_unicode_buffer(1024)
            if k.QueryFullProcessImageNameW(proc, 0, path, c.byref(c.c_uint(1024))):
                if Path(path.value).name.lower() == "valorant-win64-shipping.exe":
                    return hwnd
        finally:
            k.CloseHandle(proc)
