"""Background worker: periodic sync + mining for all active students.

Scales to thousands of students via:
- Concurrent processing (CONCURRENCY students at a time)
- Priority queue: new students first, then by last_sync_at
- Budget-aware: stops mining if LLM token budget exceeded
- GDS runs on a separate 6-hour cycle, not blocking sync
"""

import asyncio
import logging
import os
from datetime import datetime, timezone

from app.mongo_driver import get_students_collection
from app.neo4j_driver import get_student_graph
from app.sync.run import run_sync_for_student
from app.mining.email_miner import run_mining_for_student
from app.mining.briefing import cache_agent_briefing
from app.mining.gds_runner import run_gds_for_student
from app.schema.migrate import run_migrations

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SYNC_INTERVAL_SECONDS = 900       # 15 minutes
CONCURRENCY = 5                    # Process N students at a time
GDS_INTERVAL_HOURS = 6
POPULI_RESYNC_HOURS = float(os.environ.get("POPULI_RESYNC_HOURS", "6"))

# Clock-driven Populi re-login: OFF by default, opt-in only (Travis, 2026-08-17).
# Every cycle opened a fresh cookie jar (sync_all_graph clears cookies before the
# login node), so Populi treated each re-sync as a new-device sign-in and mailed
# the account holder a login notice roughly four times a day. Drift now heals at
# the student's next portal login, which is a login they actually made.
# Re-arm deliberately with POPULI_AUTO_RESYNC=1, and only alongside a persisted
# PortalSession cookie jar so it stops re-authenticating from scratch.
POPULI_AUTO_RESYNC = os.environ.get("POPULI_AUTO_RESYNC", "0") == "1"


async def _process_student(email: str):
    """Full pipeline for one student: sync → mine → brief (event-driven)."""
    # Step 1: Sync new emails
    try:
        await run_sync_for_student(email)
    except Exception:
        logger.exception(f"Sync failed for {email}")

    # Step 2: Mine unmined emails
    new_entities = 0
    try:
        result = await run_mining_for_student(email)
        new_entities = result.get("entities", 0)
        if new_entities > 0:
            logger.info(f"Mining: {new_entities} entities for {email}")
    except Exception:
        logger.exception(f"Mining failed for {email}")

    # Step 3: Regenerate briefing if new data was found, or no briefing exists yet
    graph = get_student_graph(email)
    result = graph.query(
        "MATCH (st:Student {email: $email}) RETURN st.briefing AS briefing",
        {"email": email}
    )
    has_briefing = bool(result.result_set and result.result_set[0][0])
    if new_entities > 0 or not has_briefing:
        try:
            await cache_agent_briefing(email)
        except Exception:
            logger.exception(f"Briefing failed for {email}")


async def _process_student_gds(email: str):
    """Run GDS for one student if due (every 6 hours)."""
    try:
        graph = get_student_graph(email)
        result = graph.query(
            "MATCH (s:Student {email: $email}) RETURN s.last_gds_run AS last_run",
            {"email": email}
        )
        last_run = result.result_set[0][0] if result.result_set else None

        should_run = True
        if last_run:
            if hasattr(last_run, 'to_native'):
                last_run = last_run.to_native()
            hours = (datetime.now(timezone.utc) - last_run.replace(tzinfo=timezone.utc)).total_seconds() / 3600
            should_run = hours >= GDS_INTERVAL_HOURS

        if should_run:
            logger.info(f"GDS running for {email}")
            result = run_gds_for_student(email)
            logger.info(f"GDS complete for {email}: {result.get('knn_relationships', 0)} KNN, {result.get('pagerank_contacts', 0)} PR")
    except Exception:
        logger.exception(f"GDS failed for {email}")


async def _process_student_populi(email: str):
    """Periodic Populi drift heal (every POPULI_RESYNC_HOURS) — the same full
    pipeline the login sync runs, on a clock, so a professor publishing a new
    lesson mid-week reaches every student without waiting for their next login.
    General by construction: any student whose graph holds Populi courses and
    whose credentials resolve; fail-closed otherwise (next login heals).

    Disarmed by default: returns immediately unless POPULI_AUTO_RESYNC=1."""
    if not POPULI_AUTO_RESYNC:
        return
    from app.populi.gap import course_gaps, heal_gaps
    from app.populi.ingest import _resolve_credentials, ingest_all
    students = get_students_collection()
    doc = await students.find_one({"email": email}, {"populi_resynced_at": 1})
    last = (doc or {}).get("populi_resynced_at")
    if last is not None:
        hours = (datetime.now(timezone.utc)
                 - last.replace(tzinfo=timezone.utc)).total_seconds() / 3600
        if hours < POPULI_RESYNC_HOURS:
            return
    graph = get_student_graph(email)
    rs = graph.query(
        "MATCH (:Student {email:$e})-[:ENROLLED_IN]->(c:LMSCourse) "
        "WHERE c.platform = 'populi' AND coalesce(c.is_current, true) "
        "RETURN count(c)", {"e": email}).result_set
    if not rs or not rs[0][0]:
        return
    _u, pwd = _resolve_credentials(email, None, None)
    if not pwd:
        return  # no standing credentials — drift heals at next portal login
    try:
        logger.info(f"Populi re-sync for {email}")
        res = await ingest_all(email, do_embed=True)
        if res.get("status") != "ok":
            logger.warning(f"Populi re-sync for {email}: {res.get('status')} {res.get('error')}")
            return
        healed = await heal_gaps(email)
        gaps = sum(g["gap_count"] for g in course_gaps(email))
        await students.update_one(
            {"email": email},
            {"$set": {"populi_resynced_at": datetime.now(timezone.utc),
                      "populi_gaps_remaining": gaps}})
        logger.info(f"Populi re-sync complete for {email}: "
                    f"{res.get('course_count')} courses, {res.get('files_stored')} files, "
                    f"healed={healed}, gaps_remaining={gaps}")
    except Exception:
        logger.exception(f"Populi re-sync failed for {email}")


async def sync_loop():
    """Main worker loop — processes all students concurrently."""
    try:
        await run_migrations()
    except Exception:
        logger.exception("Migration warning")

    while True:
        cycle_start = datetime.now(timezone.utc)
        logger.info("Starting sync cycle")
        emails = []

        try:
            # Get all students with refresh tokens, ordered by last_sync_at
            students = get_students_collection()
            emails = [doc['email'] async for doc in students.find({'refresh_token': {'$ne': None}}, {'email': 1}).sort('last_sync_at', 1)]

            if not emails:
                logger.info("No students to sync")
            else:
                logger.info(f"Processing {len(emails)} students (concurrency={CONCURRENCY})")

                # Process in batches of CONCURRENCY
                for i in range(0, len(emails), CONCURRENCY):
                    batch = emails[i:i + CONCURRENCY]
                    await asyncio.gather(
                        *[_process_student(email) for email in batch],
                        return_exceptions=True,
                    )

                # GDS runs sequentially (memory-intensive, can't parallelize projections)
                for email in emails:
                    await _process_student_gds(email)

            # Populi drift heal — over ALL students (portal-credential students
            # have no refresh_token, so the OAuth list above misses them).
            # Sequential: one CDP browser, and embed swaps the single GPU.
            # Disarmed by default; each pass is a fresh Populi sign-in that the
            # account holder gets emailed about. See POPULI_AUTO_RESYNC above.
            if POPULI_AUTO_RESYNC:
                all_emails = [doc['email'] async for doc in
                              students.find({}, {'email': 1})]
                for email in all_emails:
                    await _process_student_populi(email)

        except Exception:
            logger.exception("Sync cycle failed")

        duration = (datetime.now(timezone.utc) - cycle_start).total_seconds()
        logger.info(f"Cycle complete: {len(emails)} students in {duration:.0f}s. Sleeping {SYNC_INTERVAL_SECONDS}s")
        await asyncio.sleep(SYNC_INTERVAL_SECONDS)


if __name__ == "__main__":
    asyncio.run(sync_loop())
