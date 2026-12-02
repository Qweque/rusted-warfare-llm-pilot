"""Virtual input must reach the window without touching the real cursor."""

import ctypes
import ctypes.wintypes as wt
import unittest

from pilot import virtual, win32

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
HWND_MESSAGE = -3


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH),
                ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR)]


class MSG(ctypes.Structure):
    _fields_ = [("hwnd", wt.HWND), ("message", wt.UINT),
                ("wParam", wt.WPARAM), ("lParam", wt.LPARAM),
                ("time", wt.DWORD), ("pt", wt.POINT)]


class VirtualMessageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.received = []
        cls.class_name = "pilot-virtual-test"
        cls.proc = WNDPROC(cls._wndproc)
        wc = WNDCLASSW()
        wc.lpfnWndProc = cls.proc
        wc.hInstance = kernel32.GetModuleHandleW(None)
        wc.lpszClassName = cls.class_name
        if not user32.RegisterClassW(ctypes.byref(wc)):
            raise RuntimeError("RegisterClassW failed")
        cls.hwnd = user32.CreateWindowExW(
            0, cls.class_name, "pilot", 0, 0, 0, 10, 10,
            wt.HWND(HWND_MESSAGE), None, ctypes.c_void_p(wc.hInstance), None)
        if not cls.hwnd:
            raise RuntimeError("CreateWindowExW failed")

    @classmethod
    def _wndproc(cls, hwnd, msg, wparam, lparam):
        if msg in (virtual.WM_MOUSEMOVE, virtual.WM_LBUTTONDOWN,
                   virtual.WM_LBUTTONUP, virtual.WM_KEYDOWN, virtual.WM_KEYUP):
            cls.received.append((int(msg), int(wparam), int(lparam)))
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    @classmethod
    def tearDownClass(cls):
        if cls.hwnd:
            user32.DestroyWindow(cls.hwnd)
        user32.UnregisterClassW(cls.class_name,
                                ctypes.c_void_p(kernel32.GetModuleHandleW(None)))

    def _pump(self):
        message = MSG()
        while user32.PeekMessageW(ctypes.byref(message), self.hwnd, 0, 0, 1):
            user32.TranslateMessage(ctypes.byref(message))
            user32.DispatchMessageW(ctypes.byref(message))

    def setUp(self):
        self.received.clear()
        self.cursor_before = win32.cursor_position()

    def test_click_reaches_window_and_keeps_cursor(self):
        virtual.click(self.hwnd, 37, 52, "left")
        self._pump()
        kinds = [m for m, _, _ in self.received]
        self.assertIn(virtual.WM_MOUSEMOVE, kinds)
        self.assertIn(virtual.WM_LBUTTONDOWN, kinds)
        self.assertIn(virtual.WM_LBUTTONUP, kinds)
        for msg, _, lp in self.received:
            if msg == virtual.WM_LBUTTONDOWN:
                self.assertEqual((lp & 0xFFFF, (lp >> 16) & 0xFFFF), (37, 52))
        self.assertEqual(win32.cursor_position(), self.cursor_before)

    def test_key_reaches_window_and_keeps_cursor(self):
        virtual.key_tap(self.hwnd, int("E".encode()[0]))
        self._pump()
        kinds = [m for m, _, _ in self.received]
        self.assertEqual(kinds, [virtual.WM_KEYDOWN, virtual.WM_KEYUP])
        self.assertEqual(win32.cursor_position(), self.cursor_before)

    def test_drag_sequence(self):
        virtual.drag(self.hwnd, 10, 10, 40, 30, steps=4)
        self._pump()
        moves = [lp for m, _, lp in self.received if m == virtual.WM_MOUSEMOVE]
        self.assertGreaterEqual(len(moves), 4)
        last_x, last_y = moves[-1] & 0xFFFF, (moves[-1] >> 16) & 0xFFFF
        self.assertEqual((last_x, last_y), (40, 30))


if __name__ == "__main__":
    unittest.main()
