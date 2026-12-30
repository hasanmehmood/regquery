"""Request limits for a public deployment.

Per-visitor windows are kept in memory, which is right for one instance. The
daily budget of paid answers is kept in Elasticsearch so that a restart or a
redeploy does not hand out a fresh budget.
"""
import ipaddress
import logging
import threading
import time
from collections import defaultdict, deque

log = logging.getLogger("regquery")
_lock = threading.Lock()
_hits = defaultdict(deque)
WINDOW = 600  # seconds
USAGE_INDEX = "regquery_usage"


def _normalise(value):
    """A validated key for one visitor. IPv6 visitors are keyed by their /64,
    because one visitor usually controls that whole range."""
    try:
        ip = ipaddress.ip_address(value.strip())
    except ValueError:
        return None
    if ip.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address)
    return str(ip)


def client_ip(request):
    # Behind a proxy the visitor's address is in a header the proxy sets.
    # X-Real-IP, or failing that the last X-Forwarded-For hop, is written by
    # the proxy itself; earlier hops can be forged by the caller.
    candidates = [
        request.headers.get("x-real-ip", ""),
        request.headers.get("x-forwarded-for", "").split(",")[-1],
        request.client.host if request.client else "",
    ]
    for value in candidates:
        key = _normalise(value) if value else None
        if key:
            return key
    return "unknown"


def allow(kind, ip, limit):
    """True if this visitor is under `limit` requests of `kind` per window."""
    now = time.time()
    with _lock:
        q = _hits[(kind, ip)]
        while q and now - q[0] > WINDOW:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        if len(_hits) > 20000:  # forget idle visitors
            for key in [k for k, v in _hits.items() if not v or now - v[-1] > WINDOW]:
                del _hits[key]
        return True


def allow_today(es, limit):
    """Count one written answer against today's budget; False once it is spent.

    The increment is a single scripted update, so concurrent requests cannot
    both take the last slot. If the counter cannot be reached the answer is
    refused: failing closed costs a visitor an answer, failing open costs money.
    """
    today = time.strftime("%Y-%m-%d", time.gmtime())
    try:
        r = es.update(
            index=USAGE_INDEX, id=today,
            script={"source": "ctx._source.count += 1"},
            upsert={"count": 1}, retry_on_conflict=5, source=True,
        )
        return r["get"]["_source"]["count"] <= limit
    except Exception:
        log.exception("daily budget counter unavailable")
        return False
