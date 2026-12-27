"""Single foreground job across Qt workspaces and a serial subprocess queue."""
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from PySide6.QtCore import QTimer


class TaskManager:
    """Only the owning page can release the active task. All calls run on the UI thread."""

    def __init__(self, changed=None):
        self.changed = changed
        self.owner = None
        self._stop = None

    @property
    def busy(self):
        return self.owner is not None

    @property
    def can_stop(self):
        return self._stop is not None

    def begin(self, owner, stop=None):
        if self.busy:
            return False
        self.owner, self._stop = owner, stop
        if self.changed:
            self.changed()
        return True

    def finish(self, owner):
        if not self.busy or owner != self.owner:
            return False
        self.owner = self._stop = None
        if self.changed:
            self.changed()
        return True

    def stop(self):
        if self._stop:
            self._stop()


@dataclass
class Job:
    command: list
    description: str
    on_done: object = None
    on_start: object = None


class JobRunner:
    """Drain each process fully before the next starts, including quick exits and launch failures."""

    def __init__(self, on_line=None, on_exit=None):
        self.on_line = on_line or (lambda line: None)
        self.on_exit = on_exit or (lambda code: None)
        self.pending = deque()
        self.current = None
        self.proc = None
        self.stopped_by_user = False
        self.last_elapsed = 0.0
        self.desc = ""
        self.q = queue.Queue()

    @property
    def is_running(self):
        return self.current is not None

    @property
    def queue_len(self):
        return int(self.is_running) + len(self.pending)

    def start(self, cmd_list, desc="", on_done=None, on_start=None):
        self.pending.append(Job(list(cmd_list), desc, on_done, on_start))
        if not self.is_running:
            self._launch_next()

    def _launch_next(self):
        self.current = job = self.pending.popleft()
        self.desc = job.description
        self.stopped_by_user = False
        self.start_time = time.monotonic()
        if job.on_start:
            job.on_start()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            self.proc = proc = subprocess.Popen(
                job.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env,
                cwd=Path(__file__).resolve().parent,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, ValueError) as exc:
            self.q.put(f"JOB_ERROR: 无法启动进程：{exc}")
            self.q.put(-1)
        else:
            threading.Thread(target=self._read, args=(proc,), daemon=True).start()
        QTimer.singleShot(50, self._poll)

    def _read(self, proc):
        try:
            with proc.stdout:
                for line in proc.stdout:
                    if "%|" not in line:
                        self.q.put(line.rstrip("\r\n"))
        except OSError as exc:
            self.q.put(f"JOB_ERROR: 读取进程输出失败：{exc}")
        finally:
            # EOF may precede CUDA teardown. Never wait for the child on the UI thread.
            self.q.put(proc.wait())

    def _poll(self):
        for _ in range(200):
            try:
                event = self.q.get_nowait()
            except queue.Empty:
                QTimer.singleShot(50, self._poll)
                return
            if isinstance(event, str):
                self.on_line(event)
                continue
            self.last_elapsed = time.monotonic() - self.start_time
            self.proc = None
            job, self.current = self.current, None
            try:
                if not self.stopped_by_user and event == 0 and job.on_done:
                    try:
                        job.on_done()
                    except Exception as exc:
                        self.on_line(f"JOB_ERROR: 收尾失败：{exc}")
                        event = -1
                self.on_exit(event)
            finally:
                if self.pending and not self.is_running:
                    self._launch_next()
            return
        QTimer.singleShot(0, self._poll)

    def stop(self):
        self.pending.clear()
        if self.stopped_by_user or not self.is_running:
            return
        self.stopped_by_user = True
        proc = self.proc
        if proc and proc.poll() is None:
            threading.Thread(target=self._terminate, args=(proc,), daemon=True).start()

    @staticmethod
    def _terminate(proc):
        # Keep the original handle. A delayed stop must never target the next job.
        if os.name == "nt" and proc.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, timeout=5,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            except OSError:
                pass
