import time
import os

try:
    import psutil
except ImportError:
    psutil = None

class ResourceMonitor:
    def __init__(self, sample_interval=0.05):
        self.sample_interval = sample_interval
        self._rss_samples = []
        self._running = False

    def _get_rss_mb(self):
        if psutil is None:
            return None
        p = psutil.Process(os.getpid())
        return p.memory_info().rss / (1024**2)

    def start(self):
        self._rss_samples = []
        self._running = True
        self._t0 = time.perf_counter()

    def sample(self):
        if not self._running:
            return
        rss = self._get_rss_mb()
        if rss is not None:
            self._rss_samples.append(rss)

    def stop(self):
        self._running = False
        t = time.perf_counter() - self._t0
        if len(self._rss_samples) == 0:
            return {"elapsed_s": t, "avg_rss_mb": None, "peak_rss_mb": None}
        return {
            "elapsed_s": t,
            "avg_rss_mb": sum(self._rss_samples) / len(self._rss_samples),
            "peak_rss_mb": max(self._rss_samples),
        }
