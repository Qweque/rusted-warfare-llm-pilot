"""Windows window discovery, screen capture and input injection.

This is the human-form control layer: the game sees ordinary mouse and
keyboard events, so it works in any seat (single player, host or client) and
never touches the game's player slots or command APIs.

Only the Win32 APIs shipped with Windows are used (ctypes), plus Pillow for the
screen grab.  The process is made DPI aware so client-rect pixels map 1:1 to
physical coordinates.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time

import numpy as np
from PIL import ImageGrab

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

# ------------------------------------------------------------------ structs
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]


class RECT(ctypes.Structure):
    _fields_ = [("left", wt.LONG), ("top", wt.LONG),
                ("right", wt.LONG), ("bottom", wt.LONG)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wt.LONG), ("y", wt.LONG)]


# ------------------------------------------------------------- window lookup
_E_WINDOW_ENUM = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def find_window(class_name: str = "LWJGL", title: str | None = "Rusted Warfare") -> int:
    found = []

    def callback(hwnd, _):
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        if cls.value != class_name:
            return True
        if title is not None:
            text = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, text, 256)
            if text.value != title:
                return True
        found.append(int(hwnd))
        return False

    user32.EnumWindows(_E_WINDOW_ENUM(callback), 0)
    return found[0] if found else 0


class GameWindow:
    def __init__(self, hwnd: int):
        if not hwnd:
            raise ValueError("empty window handle")
        self.hwnd = int(hwnd)

    @classmethod
    def locate(cls, class_name: str = "LWJGL",
               title: str | None = "Rusted Warfare") -> "GameWindow":
        enable_dpi_awareness()
        hwnd = find_window(class_name, title)
        if not hwnd:
            raise RuntimeError(f"game window not found (class={class_name})")
        return cls(hwnd)

    # ------------------------------------------------------------- geometry
    def client_rect(self) -> tuple[int, int, int, int]:
        """(x, y, width, height) of the client area in physical screen pixels."""
        rect = RECT()
        if not user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            raise OSError(ctypes.get_last_error(), "GetClientRect failed")
        origin = POINT(0, 0)
        if not user32.ClientToScreen(self.hwnd, ctypes.byref(origin)):
            raise OSError(ctypes.get_last_error(), "ClientToScreen failed")
        return origin.x, origin.y, rect.right - rect.left, rect.bottom - rect.top

    def is_visible(self) -> bool:
        return bool(user32.IsWindowVisible(self.hwnd))

    def is_foreground(self) -> bool:
        return int(user32.GetForegroundWindow() or 0) == self.hwnd

    def raise_to_front(self) -> None:
        user32.ShowWindow(self.hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(self.hwnd)

    def to_screen(self, client_x: float, client_y: float) -> tuple[int, int]:
        x, y, width, height = self.client_rect()
        if not (0 <= client_x < width and 0 <= client_y < height):
            raise ValueError(f"client point ({client_x:.1f},{client_y:.1f}) outside "
                             f"{width}x{height}")
        return int(round(x + client_x)), int(round(y + client_y))

    # -------------------------------------------------------------- capture
    def capture(self) -> np.ndarray:
        """Grab the client area as an RGB uint8 array (H, W, 3)."""
        x, y, width, height = self.client_rect()
        image = ImageGrab.grab(bbox=(x, y, x + width, y + height),
                               all_screens=False)
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    def capture_bgr(self) -> np.ndarray:
        return self.capture()[:, :, ::-1].copy()


# ------------------------------------------------------------------- input
def _send(inputs) -> None:
    array = (INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(inputs), array, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        raise OSError(ctypes.get_last_error(), f"SendInput sent {sent}/{len(inputs)}")


def _absolute(x: int, y: int) -> tuple[int, int]:
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)
    return int(round(x * 65535 / max(1, screen_w - 1))), \
        int(round(y * 65535 / max(1, screen_h - 1)))


def mouse_move(screen_x: int, screen_y: int) -> None:
    ax, ay = _absolute(screen_x, screen_y)
    _send([INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(ax, ay, 0,
                                                 MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                                 0, 0))])


def mouse_down(button: str = "left") -> None:
    flag = {"left": MOUSEEVENTF_LEFTDOWN, "right": MOUSEEVENTF_RIGHTDOWN,
            "middle": MOUSEEVENTF_MIDDLEDOWN}[button]
    _send([INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, flag, 0, 0))])


def mouse_up(button: str = "left") -> None:
    flag = {"left": MOUSEEVENTF_LEFTUP, "right": MOUSEEVENTF_RIGHTUP,
            "middle": MOUSEEVENTF_MIDDLEUP}[button]
    _send([INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, flag, 0, 0))])


def wheel(delta: int) -> None:
    _send([INPUT(type=INPUT_MOUSE,
                 mi=MOUSEINPUT(0, 0, delta & 0xFFFFFFFF, MOUSEEVENTF_WHEEL, 0, 0))])


def key_down(vk: int) -> None:
    _send([INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, 0, 0, 0, 0))])


def key_up(vk: int) -> None:
    _send([INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, 0))])


def key_tap(vk: int) -> None:
    key_down(vk)
    key_up(vk)


def cursor_position() -> tuple[int, int]:
    point = POINT()
    user32.GetCursorPos(ctypes.byref(point))
    return point.x, point.y
