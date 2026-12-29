import httpx


class BackendError(Exception):
    """A speech or language backend failed. The message is shown to people in the channel."""


async def responds(http: httpx.AsyncClient, url: str) -> bool:
    """Whether there is a server at all; that it says 404 or wants a key is good enough."""
    try:
        return (await http.get(url, timeout=3)).status_code < 500
    except httpx.HTTPError:
        return False
