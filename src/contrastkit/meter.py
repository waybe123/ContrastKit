import threading
import time

import psutil
import torch


class Meter:
    """Sample resident process bytes and track CUDA allocator high water."""

    def __init__(self, device: str = "cpu"):
        self.gpu = str(device).startswith("cuda")
        self.device = device
        self.stop = threading.Event()
        self.proc = psutil.Process()
        self.ram = self.proc.memory_info().rss

    def sample(self) -> None:
        while not self.stop.wait(0.005):
            self.ram = max(self.ram, self.proc.memory_info().rss)

    def elapsed(self) -> float:
        if self.gpu:
            torch.cuda.synchronize(self.device)
        return time.perf_counter() - self.start

    def __enter__(self):
        if self.gpu:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        t = self.elapsed()
        self.stop.set()
        self.thread.join()
        self.stats = dict(
            seconds=t,
            peak_ram=max(self.ram, self.proc.memory_info().rss),
            peak_vram=torch.cuda.max_memory_allocated(self.device) if self.gpu else None,
        )
