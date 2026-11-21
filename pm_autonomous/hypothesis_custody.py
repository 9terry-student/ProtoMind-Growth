"""Windows filesystem custody for the isolated hypothesis continuation."""

from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import time


def _error(path):
    return RuntimeError(f"INTEGRITY_FAILURE: unsafe custody path {path}")


class FileInfo(ctypes.Structure):
    _fields_ = [
        ("attributes", wintypes.DWORD), ("created", wintypes.FILETIME),
        ("accessed", wintypes.FILETIME), ("written", wintypes.FILETIME),
        ("volume", wintypes.DWORD), ("size_high", wintypes.DWORD),
        ("size_low", wintypes.DWORD), ("links", wintypes.DWORD),
        ("id_high", wintypes.DWORD), ("id_low", wintypes.DWORD),
    ]


def native_library():
    if os.name != "nt":
        raise RuntimeError("WAIT_PROTOCOL:Windows custody enforcement is required")
    return ctypes.WinDLL("kernel32", use_last_error=True)


@contextmanager
def pin_path(path, *, directory=False, create=False, writable=False, stream=False):
    """Reject reparses and aliases on the opened handle and deny rename/delete."""
    kernel = native_library()
    open_file = kernel.CreateFileW
    open_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    open_file.restype = wintypes.HANDLE
    info_for = kernel.GetFileInformationByHandle
    info_for.argtypes = [wintypes.HANDLE, ctypes.POINTER(FileInfo)]
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    # Request read access so Windows enforces the sharing mode while the handle is held.
    shared = 1 | (2 if directory or writable else 0)  # FILE_SHARE_READ / WRITE
    disposition = 4 if create else 3  # OPEN_ALWAYS / OPEN_EXISTING
    handle = open_file(str(path), 0x80000000, shared, None, disposition, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        number = ctypes.get_last_error()
        if number in (2, 3) and not create:
            raise FileNotFoundError(path)
        raise _error(path) from ctypes.WinError(number)
    try:
        info = FileInfo()
        if (not info_for(handle, ctypes.byref(info)) or info.attributes & 0x400
                or bool(info.attributes & 0x10) != directory or (not directory and info.links != 1)):
            raise _error(path)
        final_name = kernel.GetFinalPathNameByHandleW
        final_name.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        final_name.restype = wintypes.DWORD
        name = ctypes.create_unicode_buffer(32768)
        count = final_name(handle, name, len(name), 0)
        expected = chr(92) * 2 + "?" + chr(92) + str(path)
        if not 0 < count < len(name) or os.path.normcase(name.value) != os.path.normcase(expected):
            raise _error(path)
        if not stream:
            yield (info.volume, info.id_high, info.id_low)
        else:
            import _winapi
            import msvcrt

            this_process = _winapi.GetCurrentProcess()
            copy = _winapi.DuplicateHandle(this_process, handle, this_process, 0, False, 2)
            try:
                fd = msvcrt.open_osfhandle(copy, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                _winapi.CloseHandle(copy)
                raise
            with os.fdopen(fd, "rb") as opened:
                yield opened
    finally:
        close(handle)


class Custody:
    """Keep ancestor names stable while legacy readers open their checked paths."""

    def __init__(self, stack):
        self.stack = stack
        self.directories = {}

    def directory(self, path, *, create=False):
        if not path.is_absolute() or path.anchor != path.drive + "\\" or ".." in path.parts:
            raise _error(path)
        for parent in (*reversed(path.parents), path):
            if parent in self.directories:
                continue
            if create and parent != Path(parent.anchor) and not parent.exists():
                try:
                    parent.mkdir()
                except FileExistsError:
                    pass
            self.directories[parent] = self.stack.enter_context(pin_path(parent, directory=True))

    @contextmanager
    def file(self, path, *, create=False, writable=False, stream=False):
        self.directory(path.parent)
        if path.name.rstrip(". ") != path.name or ":" in path.name:
            raise _error(path)
        with pin_path(path, create=create, writable=writable, stream=stream) as identity:
            yield identity

    def freeze(self, path):
        self.stack.enter_context(self.file(path))

    def freeze_tree(self, root, *, skip=(), check=None):
        self.directory(root)
        for path in root.iterdir():
            if check:
                check()
            if path in skip:
                continue
            if path.is_dir() and not path.is_symlink():
                self.freeze_tree(path, skip=skip, check=check)
            else:
                self.freeze(path)

    @contextmanager
    def existing_database(self, path):
        with ExitStack() as stack:
            for suffix in ("", "-wal", "-shm", "-journal"):
                target = path.with_name(path.name + suffix)
                opened = stack.enter_context(self.file(target, stream=bool(suffix)))
                if suffix == "-journal" and any(opened.read(28)):
                    raise _error(target)
                if suffix in ("-wal", "-shm") and opened.read(1):
                    raise _error(target)
            yield

    @contextmanager
    def database(self, path):
        """Pin SQLite's concrete files for the connection lifetime."""
        self.directory(path.parent, create=True)
        with ExitStack() as stack:
            for suffix in ("", "-wal", "-shm", "-journal"):
                target = path.with_name(path.name + suffix)
                stack.enter_context(self.file(target, create=True, writable=True))
                if suffix in ("-wal", "-shm") and target.stat().st_size:
                    raise _error(target)
            yield


class CombinedStop:
    """Serialize both cooperative STOP writers against starts and publication."""

    def __init__(self, adapter, custody, copied, official):
        self.adapter = adapter
        self.custody = custody
        self.paths = tuple(sorted({copied, official}))

    def exists(self):
        for path in self.paths:
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            return True
        return False

    def check(self):
        if self.exists():
            raise RuntimeError("STOPPED:operator stop requested")

    @contextmanager
    def boundary(self):
        self.check()
        with ExitStack() as stack:
            for stop in self.paths:
                lock = stop.with_name("operator-stop.lock")
                # The official installation provisions this lock. For a new copy
                # only, callers provision it before entering this context.
                stack.enter_context(self.custody.file(lock, writable=True))
                deadline = time.monotonic() + 2
                while True:
                    self.check()
                    try:
                        stack.enter_context(self.adapter.host_lock(lock))
                        break
                    except RuntimeError as exc:
                        if str(exc) != "ALREADY_RUNNING" or time.monotonic() >= deadline:
                            raise
                        time.sleep(.015)
            self.check()
            yield
