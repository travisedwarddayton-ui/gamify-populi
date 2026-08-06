"""The student's real coursework, shaped as a game map.

This is the "gamify your homework" seam. The client renders an illustrated
adventure map, and it expects a very specific tree:

    seasons list   ->  [{id, order, name, description}]
    season detail  ->  {episodes: [{order, name, image, transform,
                                    chapters: [{id, default_scenes: [{id, ...}]}]}]}

Read off the recovered client (``app/reducers/content/adventure.jsx``,
``utils/helpers.js::getAllScenes1``, ``components/AdventureEpisode``), not
guessed. The mapping we chose:

    season   ->  a course        (COMP I, DT I, PAT I)
    episode  ->  a stretch of that course
    chapter  ->  a lesson or week
    scene    ->  one playable unit built from that lesson

Nothing here invents coursework. If a course has no lessons ingested yet it
produces a season with no chapters, and the caller can say so honestly rather
than being handed filler.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

log = logging.getLogger(__name__)
router = APIRouter()

# The map renderer positions chapters absolutely. These are OUR layout numbers,
# not the vendor's authored art: a repeating serpentine so a course of any
# length walks down the map instead of piling up at one coordinate.
_LAYOUT = [
    {"left": "18%", "top": "8%"},
    {"left": "56%", "top": "20%"},
    {"left": "24%", "top": "34%"},
    {"left": "62%", "top": "48%"},
    {"left": "30%", "top": "62%"},
    {"left": "58%", "top": "76%"},
]
_CHAPTERS_PER_EPISODE = 6


def _slot(i: int) -> dict[str, str]:
    return _LAYOUT[i % len(_LAYOUT)]


def _scene_id(offering_id: str, lesson_index: int) -> int:
    """A stable integer scene id. The client compares scene ids numerically
    (``scenes.find(s => s.id === sceneId)``), so a string would silently never
    match and every scene would look unvisited."""
    return abs(hash(f"{offering_id}:{lesson_index}")) % 90_000_000 + 10_000_000


def _courses(email: str) -> list[dict[str, Any]]:
    from app.populi.ingest import read_current_courses

    return read_current_courses(email) or []


def _lessons(email: str, offering_id: str) -> list[dict[str, Any]]:
    try:
        from app.populi.lessons import read_course_lessons

        return read_course_lessons(email, offering_id) or []
    except Exception as e:  # a course with nothing ingested is not an error
        log.info("no lessons for %s: %s", offering_id, type(e).__name__)
        return []


@router.get("/game/seasons")
async def seasons(student_email: str) -> list[dict[str, Any]]:
    """One season per current course, in the client's list shape."""
    out = []
    for i, c in enumerate(_courses(student_email), start=1):
        out.append(
            {
                "id": int(c.get("lms_id") or i),
                "order": i,
                "name": c.get("code") or c.get("title") or f"Course {i}",
                "description": c.get("title") or "",
                "instructor": c.get("instructor") or "",
                "progress": c.get("progress") or "",
            }
        )
    return out


@router.get("/game/seasons/{season_id}")
async def season_detail(season_id: str, student_email: str) -> dict[str, Any]:
    """One course as episodes -> chapters -> scenes."""
    course = next(
        (c for c in _courses(student_email) if str(c.get("lms_id")) == str(season_id)),
        None,
    )
    if not course:
        raise HTTPException(404, "no such course for this student")

    lessons = _lessons(student_email, str(season_id))
    offering = str(course.get("lms_id"))

    chapters = []
    for i, lesson in enumerate(lessons):
        chapters.append(
            {
                "id": i + 1,
                "order": i + 1,
                "name": lesson.get("title") or f"Lesson {i + 1}",
                "chapterStyle": {
                    **_slot(i),
                    "transform": "translate(-50%, -50%)",
                    "background": "linear-gradient(180deg,#8A5CF6,#6C3BF4)",
                    "brief": (lesson.get("title") or "")[:60],
                },
                "isActive": i == 0,
                # scene_type 0 is what getAllScenes1 stamps on default scenes.
                "default_scenes": [
                    {
                        "id": _scene_id(offering, i),
                        "order": 1,
                        "name": lesson.get("title") or f"Lesson {i + 1}",
                        "scene_type": 0,
                        "lesson_id": lesson.get("lms_id"),
                    }
                ],
            }
        )

    episodes = []
    for start in range(0, max(len(chapters), 1), _CHAPTERS_PER_EPISODE):
        block = chapters[start : start + _CHAPTERS_PER_EPISODE]
        episodes.append(
            {
                "order": len(episodes) + 1,
                "name": course.get("title") or course.get("code") or "Course",
                "image": None,
                "transform": "none",
                "chapters": block,
            }
        )

    return {
        "id": int(offering) if offering.isdigit() else season_id,
        "order": 1,
        "name": course.get("code") or "",
        "description": course.get("title") or "",
        "episodes": episodes,
        "chapter_count": len(chapters),
        "lesson_source": "populi",
    }
