"""populi_get_current_courses_langgraph
=====================================

A genuine, resumable LangGraph that reads a student's **Current Courses** from
Populi (e.g. ``gme.populiweb.com``) by driving a headless Chrome and extracting
the course rows with a DOM-validated XPath.

Why a browser (not the ``api2`` bearer path): Populi's student surface is a JS
SPA behind a username/password (+ optional MFA "Security Device Code") login;
the student-session route is the one Apostles can actually use for a portal
login. See ``docs/HANDOFF.md``.

Layout confirmed live (2026-07-07, tdayton25@gme.populiweb.com):
  /router/user/my_course_offerings  →  <h1>Current Courses</h1> … <h1>Past Courses</h1>
  each course:  <strong class="column_item_title">
                   <a class="remote_nav" href="/router/courseofferings/<ID>/show">CODE: Title</a>

The extraction XPath scopes to *current* courses only by anchoring on the
nearest preceding <h1>:

    //strong[contains(@class,"column_item_title")]/a[
        contains(@href,"courseofferings")
        and preceding::h1[1][normalize-space()="Current Courses"]
    ]

Graph:  login ──(mfa? / failed?)──▶ END        (fail-closed, no OTP invented)
                └──ok──▶ open_courses ─▶ extract ─▶ validate ─▶ END

Credentials are supplied by the caller (sourced from the student's stored
PortalSession / env) — never hard-coded, never logged, never persisted here.
The browser is the shared headless Chrome reached over CDP (``POPULI_CDP_URL``);
Chrome's remote-debug host-check requires an IP, so a hostname is resolved to
one at runtime.
"""
from __future__ import annotations

import logging
import os
import socket
from typing import Optional, TypedDict
from urllib.parse import urlparse

from langgraph.graph import END, StateGraph

logger = logging.getLogger(__name__)

# ── The DOM-validated XPath (see module docstring) ──────────────────────────
CURRENT_COURSES_XPATH = (
    '//strong[contains(@class,"column_item_title")]/a['
    'contains(@href,"courseofferings") '
    'and preceding::h1[1][normalize-space()="Current Courses"]]'
)

# In-page extractor: run the XPath, then parse each row's `.column_item` text
# into structured fields. Kept in one evaluate() so a row is read atomically.
_EXTRACT_JS = r"""
() => {
  const XP = __XPATH__;
  const snap = document.evaluate(XP, document, null, XPathResult.ORDERED_NODE_SNAPSHOT_TYPE, null);
  const out = [];
  for (let i = 0; i < snap.snapshotLength; i++) {
    const a = snap.snapshotItem(i);
    const href = a.getAttribute('href') || '';
    const m = href.match(/courseofferings\/(\d+)/);
    const item = a.closest('.column_item');
    const txt = item ? item.innerText.replace(/\s+/g, ' ').trim() : '';
    const status = (txt.match(/\b(In Progress|Finalized|Not Started|Completed|Upcoming)\b/) || [])[1] || null;
    const dates = txt.match(/([A-Z][a-z]{2} \d{1,2}, \d{4}) - ([A-Z][a-z]{2} \d{1,2}, \d{4})/) || [];
    const fac = (txt.match(/Primary faculty ([^·]+?)(?: Enrolled| Auditing|·|$)/) || [])[1];
    const prog = (txt.match(/(?:Lesson progress|Grade)\s*([\d.]+%)/) || [])[1] || null;
    const title = a.textContent.trim();
    out.push({
      title,
      code: (title.split(':')[0] || '').trim(),
      offering_id: m ? m[1] : null,
      url: new URL(href, location.origin).href,
      status,
      term_start: dates[1] || null,
      term_end: dates[2] || null,
      faculty: fac ? fac.trim() : null,
      progress: prog,
    });
  }
  return out;
}
""".replace("__XPATH__", "'" + CURRENT_COURSES_XPATH.replace("'", "\\'") + "'")


class PopuliState(TypedDict):
    student_email: str
    portal_url: str
    status: str            # starting | logged_in | mfa_required | login_failed | courses_open | ok | empty
    mfa_required: bool
    courses: list
    error: Optional[str]


def _cdp_endpoint() -> str:
    """Resolve the CDP HTTP endpoint of the shared headless Chrome.

    Chrome's remote-debugging host-check rejects non-IP Host headers, so we
    resolve a container name to its IP and build an IP-based URL.
    """
    url = os.environ.get("POPULI_CDP_URL")
    if url:
        return url
    # THIS fork resolves only its own compose service. The upstream list
    # included pac-chromium, which on this box is the Apostles tenant's live
    # browser; reaching it from here would put two tenants on one Chrome.
    for host in ("chromium",):
        try:
            ip = socket.gethostbyname(host)
            return f"http://{ip}:9222"
        except OSError:
            continue
    return "http://127.0.0.1:9222"


# ── Nodes ───────────────────────────────────────────────────────────────────
async def _login(state: PopuliState, config) -> dict:
    ctx = config["configurable"]["ctx"]
    page = ctx["page"]
    await page.goto(state["portal_url"], wait_until="domcontentloaded", timeout=30000)
    await page.wait_for_selector("#username-field", timeout=15000)
    await page.fill("#username-field", ctx["username"])
    await page.fill("#password-field", ctx["password"])
    await page.click("#loginForm button[type=submit], #loginForm input[type=submit]")
    try:
        await page.wait_for_load_state("networkidle", timeout=20000)
    except Exception:
        pass
    st = await page.evaluate(
        """() => {
            const otp = document.querySelector('#multifactor_auth_otp');
            return {
                url: location.href,
                otpVisible: !!(otp && otp.offsetParent !== null),
                onLogin: /\\/router\\/logins\\/login/.test(location.href) || !!document.querySelector('#loginForm'),
                errs: [...document.querySelectorAll('.error,.flash,[class*=alert]')]
                        .map(e => (e.textContent || '').trim()).filter(Boolean).slice(0, 2),
            };
        }"""
    )
    if st["otpVisible"] and st["onLogin"]:
        # Fail closed — we never invent or brute-force an OTP.
        return {"status": "mfa_required", "mfa_required": True,
                "error": "Populi requested a security device code (MFA); provide it to continue."}
    if st["onLogin"]:
        return {"status": "login_failed",
                "error": "Login did not complete: " + ("; ".join(st["errs"]) or "still on the login page")}
    return {"status": "logged_in"}


async def _open_courses(state: PopuliState, config) -> dict:
    page = config["configurable"]["ctx"]["page"]
    base = f"{urlparse(state['portal_url']).scheme}://{urlparse(state['portal_url']).netloc}"
    await page.goto(base + "/router/user/my_course_offerings",
                    wait_until="domcontentloaded", timeout=30000)
    try:
        await page.wait_for_selector('h1', timeout=15000)
    except Exception:
        pass
    return {"status": "courses_open"}


async def _extract(state: PopuliState, config) -> dict:
    page = config["configurable"]["ctx"]["page"]
    courses = await page.evaluate(_EXTRACT_JS)
    return {"courses": courses or [], "status": "extracted"}


async def _validate(state: PopuliState, config) -> dict:
    good = [c for c in (state.get("courses") or []) if c.get("offering_id") and c.get("title")]
    if not good:
        return {"status": "empty", "courses": [],
                "error": "No current courses found (XPath matched nothing)."}
    return {"status": "ok", "courses": good, "error": None}


def _route_after_login(state: PopuliState) -> str:
    if state.get("mfa_required") or state.get("status") == "login_failed":
        return "stop"
    return "go"


def build_graph():
    g = StateGraph(PopuliState)
    g.add_node("login", _login)
    g.add_node("open_courses", _open_courses)
    g.add_node("extract", _extract)
    g.add_node("validate", _validate)
    g.set_entry_point("login")
    g.add_conditional_edges("login", _route_after_login, {"stop": END, "go": "open_courses"})
    g.add_edge("open_courses", "extract")
    g.add_edge("extract", "validate")
    g.add_edge("validate", END)
    return g.compile()


async def run_populi_current_courses(
    student_email: str,
    portal_url: str,
    username: str,
    password: str,
    cdp_url: Optional[str] = None,
) -> dict:
    """Log into Populi and return the student's current courses.

    Returns the final graph state: ``{status, mfa_required, courses, error}``.
    ``status == "ok"`` means ``courses`` is a validated non-empty list of
    ``{title, code, offering_id, url, status, term_start, term_end, faculty, progress}``.
    Credentials are used transiently and never persisted by this module.
    """
    from playwright.async_api import async_playwright

    endpoint = cdp_url or _cdp_endpoint()
    ctx: dict = {"username": username, "password": password}
    async with async_playwright() as pw:
        browser = await pw.chromium.connect_over_cdp(endpoint)
        context = None
        try:
            context = await browser.new_context()
            await context.clear_cookies()
            ctx["page"] = await context.new_page()
            graph = build_graph()
            final = await graph.ainvoke(
                {
                    "student_email": student_email,
                    "portal_url": portal_url,
                    "status": "starting",
                    "mfa_required": False,
                    "courses": [],
                    "error": None,
                },
                config={"configurable": {"ctx": ctx}},
            )
            # never return credentials
            return {
                "student_email": student_email,
                "status": final.get("status"),
                "mfa_required": final.get("mfa_required", False),
                "courses": final.get("courses", []),
                "error": final.get("error"),
            }
        finally:
            # We connected to a shared browser — close only our context, never the browser.
            if context is not None:
                try:
                    await context.close()
                except Exception:
                    pass


if __name__ == "__main__":
    # Manual live test:  POPULI_USERNAME=… POPULI_PASSWORD=… POPULI_PORTAL_URL=… python -m app.populi.get_current_courses_graph
    import asyncio
    import json

    async def _main():
        result = await run_populi_current_courses(
            student_email=os.environ["POPULI_STUDENT_EMAIL"],
            portal_url=os.environ["POPULI_PORTAL_URL"],
            username=os.environ["POPULI_USERNAME"],
            password=os.environ["POPULI_PASSWORD"],
        )
        print(json.dumps(result, indent=2))

    asyncio.run(_main())
