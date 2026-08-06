import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app.demo import DemoModeMiddleware
from app.auth.router import router as auth_router
from app.sync.router import router as sync_router
from app.graph.router import router as graph_router
from app.nudges.router import router as nudges_router
from app.api.chat import router as chat_router
from app.api.emails import router as emails_router
from app.api.portal import router as portal_router
from app.api.charts import router as charts_router
from app.api.alerts import router as alerts_router
from app.api.calendar import router as calendar_api_router
from app.api.gmail_actions import router as gmail_actions_router
from app.api.profile import router as profile_router
from app.api.brightspace import router as brightspace_router
from app.api.lms import router as lms_router
from app.api.coach import router as coach_router
from app.api.dio import router as dio_router
from app.api.skills import router as skills_router
from app.api.agency import router as agency_router
from app.api.portfolio import router as portfolio_router
from app.api.anthropic_shim import router as anthropic_shim_router
from app.api.syllabus import router as syllabus_router
from app.api.landing import router as landing_router
from app.api.channel import router as channel_router
# v5 semantic-layer surfaces — first-class concepts, today brief, thread dock
from app.api.concepts import router as concepts_router
from app.api.today import router as today_router
from app.api.threads import router as threads_router
from app.api.homework import router as homework_router
from app.api.sync import router as sync_api_router
from app.api.mastery import router as mastery_router
from app.api.paper import router as paper_router
from app.api.initiative import router as initiative_router
from app.api.library import router as library_router
from app.api.lms_connect import router as lms_connect_router
from app.api.game_map import router as game_map_router
from app.api.quizlets import router as quizlets_router
from app.neo4j_driver import get_student_graph
from app.config import settings
from app.store import get_student_by_email
from app.branding_config import branding_for_institution
from app.graph.queries import get_courses, get_upcoming_deadlines
from app.nudges.engine import generate_nudges


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio, logging, os
    log = logging.getLogger(__name__)
    try:
        from app.schema.migrate import run_migrations
        await run_migrations()
    except Exception as e:
        log.warning(f"Migration warning: {e}")

    try:
        from app.patristics.schema import ensure_corpus_indexes
        ensure_corpus_indexes()
    except Exception as e:
        log.warning(f"Corpus index ensure warning: {e}")

    try:
        from app.branding_config import load_dynamic_branding
        await load_dynamic_branding()
    except Exception as e:
        log.warning(f"Dynamic branding load warning: {e}")

    # FalkorDB ships a 1000ms query timeout that silently killed corpus-wide
    # keyword scans (except-swallowed → empty grounding). GRAPH.CONFIG SET is
    # runtime-only, so re-assert at every boot — the falkordb container must
    # NEVER be recreated (dump lives in its overlay), so this is the safe
    # persistence point.
    try:
        from app.neo4j_driver import falkor_client
        for k in ("TIMEOUT_MAX", "TIMEOUT_DEFAULT"):
            falkor_client.connection.execute_command("GRAPH.CONFIG", "SET", k, "15000")
    except Exception as e:
        log.warning(f"Graph timeout config warning: {e}")

    try:
        from app.mongo_driver import ensure_mongo_indexes
        await ensure_mongo_indexes()
    except Exception as e:
        log.warning(f"Mongo index ensure warning: {e}")

    try:
        from app.homework.paper_store import ensure_paper_indexes
        await ensure_paper_indexes()
    except Exception as e:
        log.warning(f"Paper store index ensure warning: {e}")

    # Tenant composite key (institution_id, student_email) — mandatory on
    # all student-state collections: ensure compound indexes and heal any
    # docs that landed without the key (census → heal → provenance).
    try:
        from app.schema.tenant_keys import enforce_tenant_keys
        res = await enforce_tenant_keys()
        if res.get("healed") or res.get("missing_before"):
            log.warning(f"Tenant-key enforcement: {res}")
    except Exception as e:
        log.warning(f"Tenant-key enforcement warning: {e}")

    # Pre-warm the embedder + reranker so the first user chat doesn't
    # eat the 10-30 s model-load tax. Both are sentence-transformers /
    # transformers models that lazy-load via @lru_cache on first call —
    # we just trigger that call here. Run off the event loop so a slow
    # GPU init doesn't block startup probes.
    async def _warm_models():
        import asyncio
        def _do():
            try:
                from app.graph.embedder import get_model
                get_model()
                log.info("embedder warmed")
            except Exception as e:
                log.warning(f"embedder warmup failed: {e}")
            try:
                from app.graph import reranker
                reranker.warmup()
                log.info("reranker warmed")
            except Exception as e:
                log.warning(f"reranker warmup failed: {e}")
        await asyncio.to_thread(_do)
    asyncio.create_task(_warm_models())

    # Material-extractor daemon — keeps sweeping LMS resources/assignments
    # Retired: material_extractor.run_daemon (was crash-looping). Replaced
    # by ContentExtractor LangGraph, triggered on-demand via
    # POST /api/sync/extract-content. Set MATERIAL_DAEMON=1 to re-enable
    # the old daemon for debugging.
    extractor_task = None
    if os.environ.get("MATERIAL_DAEMON") == "1":
        from app.sync.material_extractor import run_daemon
        extractor_task = asyncio.create_task(
            run_daemon(fastapi_url="http://localhost:8000")
        )
        log.info("material_extractor daemon started (legacy mode)")
    else:
        log.info("material_extractor daemon disabled — use POST /api/sync/extract-content")

    # Grade-sync daemon — pulls Canvas submission scores hourly so the
    # Coach's weakness signals stay current.
    async def _grade_loop():
        from app.sync.grade_sync import sync_all_students
        await asyncio.sleep(15)  # let the app finish booting
        while True:
            try:
                out = await sync_all_students()
                if out.get("total_graded"):
                    log.info("grade_sync swept %d grades across %d students",
                             out["total_graded"], out["students"])
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("grade_sync loop error")
            await asyncio.sleep(int(os.environ.get("GRADE_SYNC_INTERVAL", "3600")))

    grade_task = None
    if os.environ.get("GRADE_DAEMON", "1") != "0":
        grade_task = asyncio.create_task(_grade_loop())
        log.info("grade_sync daemon started")

    # Goal-alignment daemon — re-runs Qwen alignment of every onboarded
    # student's :LearningGoal nodes against their current coursework graph.
    # Daily by default; new concepts/skills land on the right goals without
    # requiring the student to re-save.
    async def _align_loop():
        from app.api.agency import _align_goals_to_graph
        await asyncio.sleep(60)  # let extractor + grade-sync go first
        while True:
            try:
                graph = get_student_graph("dummy@example.com")
                result = graph.query(
                    "MATCH (g:LearningGoal) "
                    "RETURN DISTINCT g.student_email AS email"
                )
                emails = [r[1] for r in result.result_set]
                aligned_total = edges_total = 0
                for email in emails:
                    try:
                        out = await _align_goals_to_graph(email)
                        aligned_total += out.get("goals_aligned", 0)
                        edges_total += out.get("edges", 0)
                    except Exception:
                        log.exception("align loop failed for %s", email)
                if emails:
                    log.info("agency_realign: %d students, %d goals, %d edges",
                             len(emails), aligned_total, edges_total)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("align loop error")
            await asyncio.sleep(int(os.environ.get("AGENCY_REALIGN_INTERVAL", "86400")))

    align_task = None
    if os.environ.get("AGENCY_DAEMON", "1") != "0":
        align_task = asyncio.create_task(_align_loop())
        log.info("agency_realign daemon started")

    # Calendar auto-scheduler daemon — re-runs the study-block scheduler
    # for every onboarded student on a recurring cadence so new
    # assignments + concept edges land in the calendar without the
    # student having to click "Auto-schedule" by hand.  Idempotent:
    # auto-source blocks are wiped and rewritten; manual edits survive.
    async def _schedule_loop():
        from app.sync.study_scheduler import auto_populate
        await asyncio.sleep(20)  # let the app finish booting
        while True:
            try:
                graph = get_student_graph("dummy@example.com")
                result = graph.query(
                    "MATCH (st:Student)-[:ENROLLED_IN]->(:LMSCourse) "
                    "RETURN DISTINCT st.email AS email"
                )
                emails = [r[1] for r in result.result_set]
                created_total = 0
                for email in emails:
                    try:
                        out = auto_populate(email)
                        created_total += int(out.get("created") or 0)
                    except Exception:
                        log.exception("auto_populate failed for %s", email)
                if emails:
                    log.info("study_scheduler swept %d students, %d blocks",
                             len(emails), created_total)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("study_scheduler loop error")
            await asyncio.sleep(int(os.environ.get("STUDY_SCHEDULER_INTERVAL", "3600")))

    schedule_task = None
    if os.environ.get("STUDY_SCHEDULER_DAEMON", "1") != "0":
        schedule_task = asyncio.create_task(_schedule_loop())
        log.info("study_scheduler daemon started")

    try:
        yield
    finally:
        for t in (extractor_task, grade_task, align_task, schedule_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        # neo4j_driver.close() removed — per-student FalkorDB client manages its own pool.


# Interactive API docs + the OpenAPI schema expose every route path and its
# docstring (which describe internal integrations). Keep them OFF in production;
# set APOSTLES_ENABLE_DOCS=1 locally when you need them.
_ENABLE_DOCS = os.getenv("APOSTLES_ENABLE_DOCS") == "1"

app = FastAPI(
    title="Apostles Platform",
    description="AI student assistant with semantic knowledge graph",
    version="0.4.0",
    lifespan=lifespan,
    docs_url="/docs" if _ENABLE_DOCS else None,
    redoc_url="/redoc" if _ENABLE_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_DOCS else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# Registered BEFORE SessionMiddleware so it ends up INSIDE it (Starlette runs
# the last-added middleware outermost) and can read/write request.session.
# No-ops entirely unless DEMO_MODE is on.
app.add_middleware(DemoModeMiddleware)
app.add_middleware(SessionMiddleware, secret_key=settings.secret_key)
app.mount("/static", StaticFiles(directory="app/templates/static"), name="static")
templates = Jinja2Templates(directory="app/templates")
# Templates need to know when they are rendering the public demo — e.g. the
# top nav hides "Sign out", which has nothing to sign out of there.
templates.env.globals["demo_mode"] = settings.demo_mode

app.include_router(auth_router, prefix="/auth", tags=["auth"])
app.include_router(sync_router, prefix="/sync", tags=["sync"])
app.include_router(graph_router, prefix="/graph", tags=["graph"])
app.include_router(nudges_router, prefix="/nudges", tags=["nudges"])
app.include_router(chat_router, prefix="/api", tags=["chat"])
app.include_router(emails_router, prefix="/api", tags=["emails"])
app.include_router(portal_router, prefix="/api", tags=["portal"])
app.include_router(charts_router, prefix="/api", tags=["charts"])
app.include_router(alerts_router, prefix="/api", tags=["alerts"])
app.include_router(calendar_api_router, prefix="/api", tags=["calendar"])
app.include_router(gmail_actions_router, prefix="/api", tags=["gmail"])
app.include_router(profile_router, prefix="/api", tags=["profile"])
app.include_router(brightspace_router, prefix="/api", tags=["brightspace"])
app.include_router(lms_router, prefix="/api", tags=["lms"])
app.include_router(coach_router, prefix="/api", tags=["coach"])
app.include_router(dio_router, prefix="/api", tags=["dio"])
app.include_router(skills_router, prefix="/api", tags=["skills"])
app.include_router(agency_router, prefix="/api", tags=["agency"])
app.include_router(portfolio_router, prefix="/api", tags=["portfolio"])
# Anthropic-shaped proxy that forwards to local Qwen.  The agents service
# points its ANTHROPIC_BASE_URL here so no agent code has to change.
app.include_router(anthropic_shim_router, prefix="/anthropic-shim", tags=["llm"])
app.include_router(syllabus_router, prefix="/api", tags=["syllabus"])
# v5 semantic-layer surfaces — concepts, today brief, dock data
app.include_router(concepts_router, prefix="/api", tags=["concepts"])
app.include_router(today_router,    prefix="/api", tags=["today"])
app.include_router(threads_router,  prefix="/api", tags=["threads"])
app.include_router(homework_router, prefix="/api", tags=["homework"])
app.include_router(sync_api_router, prefix="/api", tags=["sync"])
app.include_router(paper_router, prefix="/api", tags=["paper"])
app.include_router(mastery_router, prefix="/api", tags=["mastery"])
app.include_router(initiative_router, prefix="/api", tags=["initiative"])
app.include_router(library_router, prefix="/api", tags=["library"])
app.include_router(lms_connect_router, prefix="/api", tags=["lms-connect"])
app.include_router(game_map_router, prefix="/api", tags=["game-map"])
app.include_router(quizlets_router, prefix="/api", tags=["quizlets"])
# public acquisition surfaces — /for/<school>, sitemap, robots, referrals
app.include_router(landing_router, tags=["landing"])
# channel-layer brain: OpenAI-compatible endpoint the Hermes gateway calls
app.include_router(channel_router, prefix="/channel-llm", tags=["channel"])
# Telegram chat-native product surface (webhook owns the update stream)
from app.api.telegram_webhook import router as telegram_router
app.include_router(telegram_router, prefix="/api", tags=["telegram"])


@app.get("/health")
async def health():
    return {"status": "ok", "service": "apostles-platform"}


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    # In demo mode there is nothing to sign out of: the next request would be
    # re-bound to the demo student anyway, so send the visitor back into the
    # app rather than through a sign-out flicker.
    if settings.demo_mode:
        return RedirectResponse("/dashboard")
    return RedirectResponse("/")


async def _resolve_school_slug(slug: str) -> dict | None:
    """Resolve a login-URL school slug to {subdomain, display_name}.

    Order: curated alias (dio.school_aliases) -> seeded institution
    (dio.institutions, keyed domain:<sub>.populiweb.com) -> the slug itself
    as a Populi subdomain. The slug never grants anything — it only prefills
    the school step; credentials are still verified against Populi.
    """
    import re
    slug = (slug or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9-]{2,63}", slug):
        return None
    from app.mongo_driver import get_db
    db = get_db()
    try:
        alias = await db["school_aliases"].find_one({"_id": slug})
    except Exception:
        alias = None
    sub = (alias or {}).get("subdomain") or slug
    name = (alias or {}).get("display_name")
    if not name:
        try:
            inst = await db["institutions"].find_one({"_id": f"domain:{sub}.populiweb.com"})
            name = (inst or {}).get("display_name")
        except Exception:
            name = None
    return {"subdomain": sub, "display_name": name or ""}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    if request.session.get("student_email"):
        return RedirectResponse("/dashboard")
    preset = None
    school = request.query_params.get("school")
    if school:
        preset = await _resolve_school_slug(school)
    return templates.TemplateResponse("login.html", {
        "request": request,
        "preset_school": (preset or {}).get("subdomain", ""),
        "preset_name": (preset or {}).get("display_name", ""),
    })


@app.get("/s/{school_slug}", response_class=HTMLResponse)
async def school_login(school_slug: str, request: Request):
    """Per-school login URL (e.g. /s/lighthouse) — prefills the Populi school step."""
    if request.session.get("student_email"):
        return RedirectResponse("/dashboard")
    preset = await _resolve_school_slug(school_slug)
    if not preset:
        return RedirectResponse("/")
    return templates.TemplateResponse("login.html", {
        "request": request,
        "preset_school": preset["subdomain"],
        "preset_name": preset["display_name"],
    })


@app.get("/course/{offering_id}", response_class=HTMLResponse)
async def course_page(offering_id: str, request: Request):
    """Course details in the editorial theme — course header + downloaded materials."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    from app.populi.materials import read_course, read_course_files
    from app.populi.lessons import build_course_weeks
    course = read_course(email, offering_id)
    if not course:
        return RedirectResponse("/dashboard")
    files = read_course_files(email, offering_id)   # only to detect "never synced"
    lessons = build_course_weeks(email, offering_id)
    titles = " ".join((l.get("title") or "").lower() for l in lessons)
    group_label = ("Course by week" if "week" in titles
                   else "Course by lesson" if "lesson" in titles
                   else "Course outline")
    student = {
        "email": email,
        "name": email.split("@")[0],
        "domain": email.split("@")[1] if "@" in email else "",
    }
    resp = templates.TemplateResponse(
        "course.html",
        {"request": request, "student": student, "course": course,
         "files": files, "lessons": lessons, "offering_id": offering_id,
         "group_label": group_label,
         "institution": branding_for_institution(student["domain"])},
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/courses", response_class=HTMLResponse)
async def courses_page(request: Request):
    """Courses catalog — indigo 'study OS' design, cards driven by the Populi
    LangGraph data (title/instructor/status/progress/term + captured cover art)."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    from app.populi.ingest import read_current_courses
    courses = read_current_courses(email)
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "courses.html", {"request": request, "student": student, "courses": courses,
                         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/library", response_class=HTMLResponse)
async def library_page(request: Request):
    """The Library — browse the shared Church-Fathers canon the student's
    confession entitles, grouped by tradition → Father. Works appear here only
    once fully embedded (searchable). Content is loaded client-side from
    /api/library/data so the page stays fast as the corpus grows."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "library.html", {"request": request, "student": student,
                         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/quizlets", response_class=HTMLResponse)
async def quizlets_page(request: Request):
    """Quizlets — flip-tile study decks written ONLY from each course's own
    ingested material (grounding rule: no card the material can't settle).
    Decks and grading are served by /api/quizlets/*; attempts are recorded."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "quizlets.html", {"request": request, "student": student,
                          "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/library/{source_key}/{work_slug}", response_class=HTMLResponse)
async def library_reader_page(source_key: str, work_slug: str, request: Request):
    """Reading view — the SAME study reader as coursework (material.html): the
    Father's text on the right, grounded chat on the left, and select-text →
    Explain / Define / Say-it-simpler / How-the-Fathers-read-this. Only the data
    endpoints differ (api_base points at the entitlement-gated library API)."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    from app.patristics import library as _lib
    graph_name, _src = await _lib.entitled_graph_for_key(email, source_key)
    if not graph_name:
        return RedirectResponse("/library")
    meta = _lib.work_meta(graph_name, work_slug)
    if not meta:
        return RedirectResponse("/library")
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    doc = {"file_id": work_slug, "name": meta["title"], "is_pdf": False,
           "crumb": f"· {meta['father']}" + (f" · {meta['era']}" if meta.get("era") else "")}
    api_base = f"/api/library/work/{source_key}/{work_slug}"
    resp = templates.TemplateResponse(
        "material.html",
        {"request": request, "student": student, "doc": doc,
         "api_base": api_base, "back_url": "/library",
         "back_label": "← Back to the Library",
         "download_url": meta.get("source_url") or "",
         "download_label": "Source", "download_new_tab": True,
         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/branding/logo/{domain}")
async def branding_logo(domain: str):
    """Serve a harvested institution logo from GridFS (localized at first
    login — no external hotlink at render time)."""
    from motor.motor_asyncio import AsyncIOMotorGridFSBucket
    from app.mongo_driver import get_db
    db = get_db()
    doc = await db.institution_branding.find_one({"domain": domain.lower().strip()})
    if not doc:
        return Response(status_code=404)
    bucket = AsyncIOMotorGridFSBucket(db, bucket_name="institution_branding")
    from bson import ObjectId
    try:
        stream = await bucket.open_download_stream(ObjectId(doc["grid_id"]))
        data = await stream.read()
    except Exception:
        return Response(status_code=404)
    return Response(content=data, media_type=doc.get("content_type") or "image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/mastery", response_class=HTMLResponse)
async def mastery_page(request: Request):
    """Mastery Map — the student's own trajectory, week by week."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "mastery.html", {"request": request, "student": student,
                         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/assignments", response_class=HTMLResponse)
async def assignments_page(request: Request):
    """Every assignment the student has, grouped by course (Student-anchored)."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    graph = get_student_graph(email)
    res = graph.query(
        """
        MATCH (s:Student {email:$email})-[:ENROLLED_IN]->(c:LMSCourse)
              -[:HAS_ASSIGNMENT]->(a:LMSAssignment)
        RETURN c.lms_id AS course_id, coalesce(c.code,'') AS code,
               coalesce(c.title,'Course') AS course_title,
               a.lms_id AS id, coalesce(a.title,'Assignment') AS title,
               coalesce(a.due_date,'') AS due,
               coalesce(a.points_possible, a.points, '') AS points,
               coalesce(a.status,'') AS status, a.submission_score AS score
        ORDER BY course_title ASC, coalesce(a.due_date,'9999') ASC, title ASC
        """, {"email": email})
    groups: dict = {}
    order: list = []
    for cid, code, ctitle, aid, title, due, points, status, score in res.result_set:
        key = cid or ctitle
        if key not in groups:
            groups[key] = {"course_id": cid, "code": code, "title": ctitle, "assignments": []}
            order.append(key)
        graded = score is not None and str(score).strip() != ""
        groups[key]["assignments"].append({
            "id": aid, "title": title, "due": due, "points": points,
            "status": status, "score": score, "graded": graded})
    grouped = [groups[k] for k in order]
    total = sum(len(g["assignments"]) for g in grouped)
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "assignments.html",
        {"request": request, "student": student, "groups": grouped, "total": total,
         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/coach", response_class=HTMLResponse)
async def coach_page(request: Request):
    """Study Coach — concept mastery grounded in the student's course materials
    + the shared patristic corpus. Drives app/api/coach.py + app/api/concepts.py."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "coach.html", {"request": request, "student": student,
                       "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/course/{offering_id}/week/{lesson_id}", response_class=HTMLResponse)
async def week_page(offering_id: str, lesson_id: str, request: Request):
    """One week of the course, complete: the professor's summary in full, the
    week's assignments with live Socratic-paper status, and every reading
    (files + captured links) opening in the in-app reader."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    from app.populi.materials import read_course
    from app.populi.lessons import build_course_weeks, read_week
    course = read_course(email, offering_id)
    week = read_week(email, offering_id, lesson_id)
    if not course or not week:
        return RedirectResponse(f"/course/{offering_id}")
    weeks = [w for w in build_course_weeks(email, offering_id) if w.get("id")]
    idx = next((i for i, w in enumerate(weeks) if w["id"] == lesson_id), -1)
    prev_week = weeks[idx - 1] if idx > 0 else None
    next_week = weeks[idx + 1] if 0 <= idx < len(weeks) - 1 else None
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else ""}
    resp = templates.TemplateResponse(
        "week.html",
        {"request": request, "student": student, "course": course, "week": week,
         "offering_id": offering_id, "prev_week": prev_week, "next_week": next_week,
         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/material/{file_id}", response_class=HTMLResponse)
async def material_page(file_id: str, request: Request):
    """Two-pane document workspace: grounded chat (left) + the document (right).

    Opens in its own window from a course's materials list. The chat is
    grounded strictly on this one document's 4096-d chunks."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    graph = get_student_graph(email)
    res = graph.query(
        """
        MATCH (s:Student {email:$email})-[:ENROLLED_IN]->(c:LMSCourse)
              -[:HAS_RESOURCE]->(r:LMSResource {lms_id:$fid})
        RETURN r.name, r.content_type, c.lms_id, c.code, c.title,
               coalesce(r.chunk_count,0), coalesce(r.embed_status,'none')
        """, {"email": email, "fid": file_id})
    if not res.result_set:
        return RedirectResponse("/dashboard")
    name, ctype, off, code, title, chunks, estatus = res.result_set[0]
    ctype = ctype or ""
    doc = {"file_id": file_id, "name": name, "content_type": ctype,
           "is_pdf": ("pdf" in ctype.lower() or (name or "").lower().endswith(".pdf")),
           "offering_id": off, "course_code": code, "course_title": title,
           "chunk_count": chunks, "embed_status": estatus}
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else ""}
    resp = templates.TemplateResponse(
        "material.html",
        {"request": request, "student": student, "doc": doc,
         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/paper/{assignment_id}", response_class=HTMLResponse)
async def paper_page(assignment_id: str, request: Request):
    """Paper generator for one assignment. Drafts a grounded first paper from
    the assignment's requirements + the student's learning material (all
    courses), via the homework LangGraphs. Student-anchored."""
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")
    graph = get_student_graph(email)
    res = graph.query(
        """
        MATCH (s:Student {email:$email})-[:ENROLLED_IN]->(c:LMSCourse)
              -[:HAS_ASSIGNMENT]->(a:LMSAssignment {lms_id:$aid})
        RETURN a.title, coalesce(coalesce(a.description_clean, a.description),''),
               coalesce(a.due_date,''),
               coalesce(a.points,''), c.lms_id, c.code, c.title
        """, {"email": email, "aid": assignment_id})
    if not res.result_set:
        return RedirectResponse("/dashboard")
    title, descr, due, points, off, code, ctitle = res.result_set[0]
    assignment = {"id": assignment_id, "title": title or "Assignment",
                  "description": descr or "", "due": due or "", "points": points or "",
                  "offering_id": off, "course_code": code, "course_title": ctitle}
    student = {"email": email, "name": email.split("@")[0],
               "domain": email.split("@")[1] if "@" in email else "",
               "school": "Student Accelerator"}
    resp = templates.TemplateResponse(
        "paper.html",
        {"request": request, "student": student, "assignment": assignment,
         "institution": branding_for_institution(student["domain"])})
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    email = request.session.get("student_email")
    if not email:
        return RedirectResponse("/")

    # Look up student from Neo4j (single source of truth)
    student = await get_student_by_email(email)
    if not student:
        # Portal-login students may not be in the OAuth store — check Neo4j directly
        graph = get_student_graph(email)
        result = graph.query(
            "MATCH (st:Student {email: $email}) RETURN st.email AS email, st.name AS name, st.university_domain AS domain",
            {"email": email},
        )
        if result.result_set:
            r = result.result_set[0]
            student = {
                "email": email,
                "name": r[1] or email.split("@")[0],
                "domain": r[2] or "",
                "provider": "portal",
                "sync_status": "active",
            }

    if not student:
        request.session.clear()
        return RedirectResponse("/")

    # Name resolution: prefer a real name from the LMS profile (when the
    # CourseAgent's profile-fetch has landed it on the Student node) over
    # the email-prefix fallback. Order of preference:
    #   1. Mongo students.name           (set by OAuth flows that captured it)
    #   2. Student.profile_full_name     (LMS profile, when ingested)
    #   3. Student.profile_preferred_name
    #   4. Student.profile_first_name
    #   5. Student.name                  (legacy)
    #   6. email.split('@')[0]           (final, ugly but truthful)
    if not student.get("name"):
        try:
            g = get_student_graph(email)
            r = g.query(
                """
                MATCH (s:Student {email: $email})
                RETURN coalesce(s.profile_full_name, '')      AS full,
                       coalesce(s.profile_preferred_name, '') AS preferred,
                       coalesce(s.profile_first_name, '')     AS first,
                       coalesce(s.name, '')                   AS legacy
                """,
                {"email": email},
            )
            if r.result_set:
                full, preferred, first, legacy = r.result_set[0]
                resolved = (full or preferred or first or legacy or "").strip()
                if resolved:
                    student["name"] = resolved
        except Exception:
            # Non-fatal: fall through to email-prefix fallback below.
            pass
    if not student.get("name"):
        student["name"] = email.split("@")[0]

    # The dashboard now IS the new indigo Courses design (the supplied mockup is
    # the app's primary UI). Cards are LangGraph-driven; same template as /courses.
    from app.populi.ingest import read_current_courses
    student.setdefault("school", "Student Accelerator")
    response = templates.TemplateResponse(
        "courses.html",
        {
            "request": request,
            "student": student,
            "courses": read_current_courses(email),
            "institution": branding_for_institution(
                student.get("domain") or (email.split("@")[1] if "@" in email else "")),
        },
    )
    # The dashboard inlines its JS, so any browser-cached copy will pin stale
    # behavior across deploys.  Tell the browser not to cache the HTML.
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response
