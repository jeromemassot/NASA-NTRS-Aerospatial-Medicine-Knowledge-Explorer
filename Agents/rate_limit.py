"""
agents/rate_limit.py

Per-client token bucket for GET /api/ask. Each question runs several Gemini,
Spanner and Firestore calls, so one client must not be able to fire them in a
tight loop.

The limiter is in-memory and per process: on Cloud Run every instance keeps
its own buckets, so the service-wide allowance is the per-client limit times
the number of instances. A global limit needs shared state (Redis) or an edge
policy (Cloud Armor rate-based rules); this is the demo-sized version.

Client identity is the caller's IP. Behind a proxy the socket address is the
proxy's, so the IP is read from X-Forwarded-For, counting `proxy_hops` entries
from the right: proxies append, so the rightmost entries are the only ones a
client cannot forge. Cloud Run appends the caller's address (1 hop); an
external HTTPS load balancer in front adds its own after it (2 hops). IPv6
clients are keyed by their /64 prefix, the block one host usually controls,
so rotating addresses within it does not buy a fresh budget.
"""

import ipaddress
import logging
import math
import threading
import time
from collections.abc import Callable

from starlette.requests import HTTPConnection

logger = logging.getLogger(__name__)

_warned_missing_hops = False


class TokenBucketLimiter:
    """`capacity` requests per `per_seconds` per key, refilled continuously."""

    def __init__(self, capacity: int, per_seconds: float,
                 clock: Callable[[], float] = time.monotonic, max_clients: int = 10_000) -> None:
        """
        :param capacity: Burst size and the number of requests allowed per
            window; 0 disables limiting.
        :param per_seconds: Window length: the time to refill an empty bucket.
        :param clock: Monotonic time source (injectable for tests).
        :param max_clients: Number of buckets kept before idle (refilled) ones
            are dropped; if none are idle, the least recently used half goes.
            This bounds memory, and halving keeps pruning amortized O(1).
        """
        self.capacity = capacity
        self.refill_per_second = capacity / per_seconds if capacity else 0.0
        self.clock = clock
        self.max_clients = max_clients
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, updated_at)
        self._lock = threading.Lock()

    def _tokens(self, key: str, now: float) -> float:
        tokens, updated_at = self._buckets.get(key, (float(self.capacity), now))
        return min(float(self.capacity), tokens + (now - updated_at) * self.refill_per_second)

    def _wait_for_one(self, tokens: float) -> float:
        return (1.0 - tokens) / self.refill_per_second

    def acquire(self, key: str) -> float:
        """
        Spend one token for `key` if one is available.

        :param key: The client identity (IP address).
        :return: 0.0 when the request may proceed, otherwise the seconds until
            a token is available. A refused request spends nothing.
        """
        if not self.capacity:
            return 0.0
        with self._lock:
            now = self.clock()
            tokens = self._tokens(key, now)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return self._wait_for_one(tokens)
            if key not in self._buckets and len(self._buckets) >= self.max_clients:
                self._prune(now)
            self._buckets[key] = (tokens - 1.0, now)
            return 0.0

    def retry_after(self, key: str) -> float:
        """
        Seconds until `key` may ask again, without spending a token.

        :param key: The client identity (IP address).
        :return: 0.0 when a request would be accepted now.
        """
        if not self.capacity:
            return 0.0
        with self._lock:
            tokens = self._tokens(key, self.clock())
            return 0.0 if tokens >= 1.0 else self._wait_for_one(tokens)

    def _prune(self, now: float) -> None:
        """
        Forget clients whose bucket has refilled: they carry no state worth
        keeping. If every client is still active (e.g. a flood of distinct
        addresses), also forget the least recently used half, so the next
        prune is at least max_clients / 2 new clients away.
        """
        active = {
            key: bucket for key, bucket in self._buckets.items()
            if self._tokens(key, now) < self.capacity
        }
        if len(active) >= self.max_clients:
            by_last_use = sorted(active.items(), key=lambda item: item[1][1])
            active = dict(by_last_use[len(by_last_use) // 2:])
        self._buckets = active


def client_ip(request: HTTPConnection, proxy_hops: int) -> str:
    """
    The caller's IP address, trusting only the last `proxy_hops` proxies.

    :param request: The incoming request (a Starlette Request is an HTTPConnection).
    :param proxy_hops: Trusted proxies in front of this server; 0 ignores
        X-Forwarded-For entirely (local development, where anyone can set it).
    :return: The IP from X-Forwarded-For when enough entries exist, else the
        socket address, else "unknown". An IPv6 address becomes its /64.
    """
    global _warned_missing_hops
    forwarded = request.headers.get("x-forwarded-for")
    if proxy_hops > 0:
        entries = [entry.strip() for entry in (forwarded or "").split(",") if entry.strip()]
        if len(entries) >= proxy_hops:
            return _client_key(entries[-proxy_hops])
        if not _warned_missing_hops:
            # Falling back to the socket address puts every caller behind the
            # same proxy into one bucket: usually a misconfigured hop count.
            _warned_missing_hops = True
            logger.warning(
                "X-Forwarded-For has %d entries but RATE_LIMIT_PROXY_HOPS=%d; rate-limiting "
                "by the socket address, which may be shared by every client.",
                len(entries), proxy_hops,
            )
    return _client_key(request.client.host) if request.client else "unknown"


def _client_key(address: str) -> str:
    """The address itself for IPv4, its /64 network for IPv6, or the raw string if not an IP."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if ip.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return address


def retry_after_header(seconds: float) -> str:
    """Retry-After value: whole seconds, rounded up so a client never retries too early."""
    return str(math.ceil(seconds))
