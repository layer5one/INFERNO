"""ntfy.sh push notification wrapper."""
from __future__ import annotations
import logging
import httpx

_log = logging.getLogger(__name__)

_SEVERITY_PRIORITY = {
    "info": "2",
    "warning": "3",
    "alert": "4",
    "critical": "5",
}


async def notify(
    title: str,
    body: str,
    severity: str = "info",
    url: str | None = None,
    ntfy_url: str = "https://ntfy.sh",
    ntfy_topic: str = "jaraxxus",
) -> bool:
    """POST a notification to ntfy.sh. Returns True on success, False on any error."""
    priority = _SEVERITY_PRIORITY.get(severity, "3")
    headers = {
        "Title": title,
        "Priority": priority,
        "Tags": f"robot,{severity}",
    }
    if url:
        headers["Click"] = url
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{ntfy_url}/{ntfy_topic}",
                content=body.encode(),
                headers=headers,
            )
            return 200 <= resp.status_code < 300
    except Exception as e:
        _log.warning("ntfy notification failed: %s", e)
        return False
