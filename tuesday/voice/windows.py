"""Windows desktop state and local speech output."""

import ctypes
from ctypes import wintypes


def desktop_unlocked() -> bool:
    """Require the active Windows input desktop to be Default."""
    import pywintypes
    import win32ts

    session = wintypes.DWORD()
    kernel = ctypes.windll.kernel32
    if not kernel.ProcessIdToSessionId(kernel.GetCurrentProcessId(), ctypes.byref(session)):
        return False
    try:
        state = win32ts.WTSQuerySessionInformation(0, session.value, win32ts.WTSConnectState)
    except pywintypes.error:
        return False
    if state != win32ts.WTSActive:
        return False
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    user.OpenInputDesktop.restype = wintypes.HANDLE
    user.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    user.CloseDesktop.argtypes = [wintypes.HANDLE]
    desktop = user.OpenInputDesktop(0, False, 1)
    if not desktop:
        return False
    try:
        name = ctypes.create_unicode_buffer(256)
        length = wintypes.DWORD()
        return bool(
            user.GetUserObjectInformationW(desktop, 2, name, ctypes.sizeof(name), ctypes.byref(length))
            and name.value.casefold() == "default"
        )
    finally:
        user.CloseDesktop(desktop)


def speak(text: str, *, allowed=desktop_unlocked) -> None:
    from win32com.client import Dispatch

    if not allowed():
        return
    voice = Dispatch("SAPI.SpVoice")
    female_voices = voice.GetVoices("Gender=Female")
    if not female_voices.Count:
        raise RuntimeError("Install a female Windows desktop speech voice to hear replies.")
    voice.Voice = female_voices.Item(0)
    if not allowed():
        return
    # Async + plain text. Keep checking the desktop during the reply.
    voice.Speak(text[:2000], 17)
    while not voice.WaitUntilDone(100):
        if not allowed():
            voice.Speak("", 3)
            voice.WaitUntilDone(1000)
            return
