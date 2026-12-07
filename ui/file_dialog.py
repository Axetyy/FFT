import subprocess
import sys


_DIALOG_SCRIPT = """
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
kind = sys.argv[1]
if kind == "audio":
    types = [("Audio files", "*.mp3 *.wav *.ogg *.flac"), ("All files", "*.*")]
else:
    types = [("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")]
path = filedialog.askopenfilename(filetypes=types)
sys.stdout.buffer.write(path.encode("utf-8"))
"""


class FileDialog:
    def __init__(self):
        self.process = None
        self.error = None

    def open(self, kind):
        if self.process is not None:
            return
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-c", _DIALOG_SCRIPT, kind],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as error:
            self.error = str(error)

    def poll(self):
        if self.error is not None:
            error, self.error = self.error, None
            raise RuntimeError(error)
        if self.process is None or self.process.poll() is None:
            return None
        output, error = self.process.communicate()
        return_code = self.process.returncode
        self.process = None
        if return_code:
            detail = error.decode("utf-8", errors="replace").strip()
            raise RuntimeError(detail or f"File dialog exited with status {return_code}")
        return output.decode("utf-8").strip() or None
