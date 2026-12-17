"""URL checks shared by search and extract. Internal: use tool_bag._web.search / extract."""

import ipaddress
import socket
from urllib.parse import urlsplit


def is_web_url(url: str) -> bool:
    """True for an http(s) URL with a host name. Used to drop broken search results."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def check_public_url(url: str) -> str:
    """Return `url` if it is safe to fetch, else raise ValueError.

    Safe = http(s), and the host resolves only to public internet addresses. This stops the model
    (or a page it read) from making the crawler open localhost, the LAN or cloud metadata
    (169.254.169.254), e.g. the SearXNG instance itself.
    Note: the browser resolves the name again when it loads the page, so a DNS name that changes
    its answer in between could still slip through. Fine for a local agent; not a hard sandbox."""
    if not is_web_url(url):
        raise ValueError(f"not an http(s) URL: {url!r}")
    host = urlsplit(url).hostname
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve host {host!r}: {e}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise ValueError(f"refusing non-public address {ip} for host {host!r}")
    return url
