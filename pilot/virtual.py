"""Virtual (non-stealing) input: post window messages instead of using SendInput.

SendInput moves the real cursor and competes with the user's physical mouse and
keyboard.  This backend posts WM_MOUSE* / WM_KEY* messages straight into the
game window's message queue, so the user keeps full control of the desktop and
the game receives the events as if they came from its own input loop.

Nothing here calls SendInput, SetCursorPos, SetForegroundWindow or
SetActiveWindow.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_MOUSEWHEEL = 0x020A
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_CHAR = 0x0102

MK_LBUTTON = 0x0001
MK_RBUTTON = 0x0002
MK_MBUTTON = 0x0010

MAPVK_VK_TO_VSC = 0


def _lparam(x: int, y: int) -> int:
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def post(hwnd: int, msg: int, wparam: int = 0, lparam: int = 0) -> None:
    if not user32.PostMessageW(hwnd, msg, wparam, lparam):
        raise OSError(ctypes.get_last_error(), f"PostMessageW(0x{msg:04x}) failed")


def move(hwnd: int, x: int, y: int, buttons: int = 0) -> None:
    post(hwnd, WM_MOUSEMOVE, buttons, _lparam(x, y))


def click(hwnd: int, x: int, y: int, button: str = "left") -> None:
    table = {
        "left": (WM_LBUTTONDOWN, WM_LBUTTONUP, MK_LBUTTON),
        "right": (WM_RBUTTONDOWN, WM_RBUTTONUP, MK_RBUTTON),
        "middle": (WM_MBUTTONDOWN, WM_MBUTTONUP, MK_MBUTTON),
    }
    down, up, flag = table[button]
    move(hwnd, x, y)
    post(hwnd, down, flag, _lparam(x, y))
    post(hwnd, up, 0, _lparam(x, y))


def drag(hwnd: int, x0: int, y0: int, x1: int, y1: int,
         button: str = "left", steps: int = 12) -> None:
    flags = {"left": MK_LBUTTON, "right": MK_RBUTTON, "middle": MK_MBUTTON}
    down = {"left": WM_LBUTTONDOWN, "right": WM_RBUTTONDOWN,
            "middle": WM_MBUTTONDOWN}[button]
    up = {"left": WM_LBUTTONUP, "right": WM_RBUTTONUP, "middle": WM_MBUTTONUP}[button]
    move(hwnd, x0, y0)
    post(hwnd, down, flags[button], _lparam(x0, y0))
    for i in range(1, steps + 1):
        move(hwnd, x0 + (x1 - x0) * i // steps,
             y0 + (y1 - y0) * i // steps, flags[button])
    post(hwnd, up, 0, _lparam(x1, y1))


def wheel(hwnd: int, x: int, y: int, delta: int) -> None:
    post(hwnd, WM_MOUSEWHEEL, (int(delta) & 0xFFFF) << 16, _lparam(x, y))


def _key_lparam(vk: int, up: bool = False) -> tuple[int, int]:
    scan = user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC)
    lp = 1 | ((scan & 0xFF) << 16)
    if up:
        lp |= 0xC0000000
    return scan, lp


def key_tap(hwnd: int, vk: int) -> None:
    scan, down_lp = _key_lparam(vk, False)
    post(hwnd, WM_KEYDOWN, vk, down_lp)
    post(hwnd, WM_KEYUP, vk, down_lp | 0xC0000000)


def key_down(hwnd: int, vk: int) -> None:
    _, lp = _key_lparam(vk, False)
    post(hwnd, WM_KEYDOWN, vk, lp)


def key_up(hwnd: int, vk: int) -> None:
    _, lp = _key_lparam(vk, True)
    post(hwnd, WM_KEYUP, vk, lp)
