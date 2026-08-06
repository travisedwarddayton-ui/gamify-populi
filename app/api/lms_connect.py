"""LMS connect: the PopuliWeb side of "gamify your homework".

This service is a fork of Apostles, standing on its own. The upstream repo at
``~/code/Apostles`` is never touched by anything here.

What this router adds is a clean, front-end-facing contract for one job:
**connect a student to their PopuliWeb campus and hand back their real
coursework**, so a gamified client can turn it into something playable.

The login itself is not reimplemented. Apostles already carries a validated
LangGraph for it (``app/populi/get_current_courses_graph.py``:
login -> MFA gate -> open courses -> extract -> validate) driving a shared
headless Chrome over CDP. Wrapping a working graph in a second graph would be
ceremony; this router owns the things the graph deliberately does not:

* **Concurrency.** There is ONE headless browser. Ten thousand students cannot
  each drive it, so connects run as bounded jobs behind a semaphore and the
  caller polls. The queue is explicit and observable rather than hidden inside
  a browser that starts thrashing.
* **Idempotency.** A job key is derived from (school, username), so a student
  hammering "connect" converges on one job instead of spawning a browser login
  per click.
* **Credential hygiene.** Credentials are held in locals for the duration of one
  login and are never written to the job record, the logs, or the response.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, Field

from app.rate_limit import clear_portal_login_limit, enforce_portal_login_limit

log = logging.getLogger(__name__)
router = APIRouter()

# One shared headless Chrome upstream. This is the real ceiling, so name it
# here rather than discovering it as timeouts under load.
_MAX_CONCURRENT_LOGINS = 2
_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_LOGINS)

# Job records. No credentials ever land in here.
_jobs: dict[str, dict[str, Any]] = {}
_JOB_TTL_S = 900

_SCHOOL = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------

PROVIDERS = [
    {
        "id": "populiweb",
        "label": "PopuliWeb",
        "description": "Colleges and seminaries running Populi.",
        "fields": [
            {"name": "school", "label": "School code", "placeholder": "gme", "type": "text"},
            {"name": "username", "label": "Populi username", "type": "text"},
            {"name": "password", "label": "Password", "type": "password"},
        ],
        "service": "self",
        "status": "live",
    },
]


@router.get("/lms/providers")
async def providers() -> dict[str, Any]:
    """What this service can connect to.

    The client's connect screen renders straight off this, so adding a provider
    is a registry entry rather than a front-end change.
    """
    return {"providers": PROVIDERS}


# ---------------------------------------------------------------------------
# connect
# ---------------------------------------------------------------------------

class PopuliConnectRequest(BaseModel):
    school: str = Field(..., min_length=2, max_length=63, description="Populi subdomain, e.g. 'gme'")
    username: str = Field(..., min_length=1, max_length=256)
    password: str = Field(..., min_length=1, max_length=256)
    student_email: str | None = Field(
        None, description="Who to file the courses under. Defaults to <username>@<school>.populiweb.com"
    )


def _job_key(school: str, username: str) -> str:
    """Stable per (school, user). Hashed so no identifier leaks through a URL."""
    return hashlib.sha256(f"{school}:{username}".lower().encode()).hexdigest()[:24]


def _reap() -> None:
    cutoff = time.time() - _JOB_TTL_S
    for k in [k for k, v in _jobs.items() if v.get("finished_at", v["started_at"]) < cutoff]:
        _jobs.pop(k, None)


def _public(job: dict[str, Any]) -> dict[str, Any]:
    """The view a caller is allowed. Whitelist, not blacklist: a field added to
    the job record is invisible until someone decides it should be public."""
    return {
        "job_id": job["job_id"],
        "provider": "populiweb",
        "state": job["state"],
        "school": job["school"],
        "portal_url": job["portal_url"],
        "student_email": job["student_email"],
        "mfa_required": job.get("mfa_required", False),
        "courses": job.get("courses", []),
        "course_count": len(job.get("courses", [])),
        "courses_persisted": job.get("written", 0),
        "error": job.get("error"),
        "queued_ahead": job.get("queued_ahead", 0),
        "started_at": job["started_at"],
        "finished_at": job.get("finished_at"),
    }


async def _run_connect(job_id: str, portal_url: str, student_email: str,
                       username: str, password: str, rl_token: str) -> None:
    """Drive one login. Credentials live in this frame and nowhere else."""
    job = _jobs[job_id]
    try:
        async with _semaphore:
            job["state"] = "running"
            job["queued_ahead"] = 0
            # ingest_current_courses runs the SAME graph and then persists
            # what it returns. run_populi_current_courses only returns; calling
            # it directly meant a successful connect left nothing in the graph,
            # so /courses answered empty and every downstream screen had no
            # data to render.
            from app.populi.ingest import ingest_current_courses

            result = await ingest_current_courses(
                email=student_email,
                username=username,
                password=password,
            )

        status = result.get("status")
        job["mfa_required"] = bool(result.get("mfa_required"))
        job["courses"] = result.get("courses") or []
        job["written"] = int(result.get("written") or 0)

        if status == "ok":
            job["state"] = "connected"
            # Credentials were accepted, so this attempt should not count
            # against the student's rate-limit budget.
            await clear_portal_login_limit(rl_token)
        elif job["mfa_required"]:
            job["state"] = "mfa_required"
            job["error"] = "Populi asked for a security device code."
        elif status == "no_credentials":
            job["state"] = "failed"
            job["error"] = "Populi rejected the credentials."
        elif status == "empty":
            # Logged in fine, but the term has no current courses. That is a
            # real answer, not a failure, and the client should say so.
            job["state"] = "connected_empty"
        else:
            job["state"] = "failed"
            job["error"] = result.get("error") or f"login did not complete ({status})"

    except Exception as e:
        # Never surface an exception body: it can carry the portal URL, the
        # username, or a stack frame holding the password.
        log.exception("populi connect job %s failed", job_id)
        job["state"] = "failed"
        job["error"] = f"{type(e).__name__} while connecting to Populi"
    finally:
        job["finished_at"] = time.time()
        del password  # noqa: F821 - explicit, even though the frame is dying


@router.post("/lms/populi/connect", status_code=202)
async def populi_connect(
    request: Request, body: PopuliConnectRequest, background: BackgroundTasks
) -> dict[str, Any]:
    """Start a PopuliWeb connect. Returns immediately with a job to poll.

    202 and not 200 on purpose: a browser login takes tens of seconds, and
    pretending it is synchronous is how a front end ends up with a 60 second
    spinner and a gateway timeout.
    """
    school = body.school.strip().lower()
    if not _SCHOOL.fullmatch(school):
        raise HTTPException(400, "school must be a Populi subdomain, e.g. 'gme'")

    # Brute-force guard, shared with the portal login path. Fail-open by design
    # there: a limiter must never become a login outage.
    rl_token = await enforce_portal_login_limit(request, body.username)

    portal_url = f"https://{school}.populiweb.com"
    student_email = (body.student_email or f"{body.username}@{school}.populiweb.com").strip().lower()

    _reap()
    job_id = _job_key(school, body.username)
    existing = _jobs.get(job_id)
    if existing and existing["state"] in ("queued", "running"):
        # Idempotent: a second click joins the job in flight rather than
        # queueing another browser login behind it.
        return _public(existing)

    _jobs[job_id] = {
        "job_id": job_id,
        "state": "queued",
        "school": school,
        "portal_url": portal_url,
        "student_email": student_email,
        "courses": [],
        "error": None,
        "queued_ahead": max(0, _MAX_CONCURRENT_LOGINS - _semaphore._value),
        "started_at": time.time(),
    }
    log.info("populi connect queued job=%s school=%s", job_id, school)

    background.add_task(
        _run_connect, job_id, portal_url, student_email, body.username, body.password, rl_token
    )
    return _public(_jobs[job_id])


@router.get("/lms/populi/connect/{job_id}")
async def populi_connect_status(job_id: str) -> dict[str, Any]:
    """Poll a connect. 404 once the job has aged out."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "no such connect job (it may have expired)")
    return _public(job)


@router.get("/lms/populi/courses")
async def populi_courses(student_email: str) -> dict[str, Any]:
    """The student's ingested courses, read back from the graph.

    Separate from the connect job on purpose: once a student is connected, a
    client should read coursework from storage rather than driving a browser
    login every time it wants a course list.
    """
    from app.populi.ingest import read_current_courses

    courses = read_current_courses(student_email.strip().lower())
    return {"student_email": student_email, "courses": courses, "count": len(courses)}


@router.get("/lms/health")
async def lms_health() -> dict[str, Any]:
    _reap()
    states: dict[str, int] = {}
    for j in _jobs.values():
        states[j["state"]] = states.get(j["state"], 0) + 1
    return {
        "status": "ok",
        "service": "gamify-populi",
        "providers": [p["id"] for p in PROVIDERS],
        "max_concurrent_logins": _MAX_CONCURRENT_LOGINS,
        "slots_free": _semaphore._value,
        "jobs": states,
    }
