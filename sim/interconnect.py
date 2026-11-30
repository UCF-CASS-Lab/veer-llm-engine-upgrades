"""KV transfers between nodes over GPUDirect RDMA (README.md): time = latency + bytes ÷ bandwidth,
one flow per request. The flows of a node share its link: they leave one after another, so the last finishes when
fair sharing would finish it."""


class Link:
    def __init__(self, gbit_s: float, latency_s: float):
        self.bytes_s, self.latency_s, self.free_at = gbit_s * 1e9 / 8, latency_s, 0.0

    def send(self, now: float, nbytes: float) -> float:
        """When a flow of `nbytes` sent at `now` has arrived."""
        self.free_at = max(now, self.free_at) + nbytes / self.bytes_s
        return self.free_at + self.latency_s
