from pathlib import Path
import json
import shutil
import uuid
import re
from typing import Literal, Optional
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agents.agent_1_frame_selector.agent import FrameSelectorAgent
from agents.agent_2_context_analyzer.agent import ContextAnalyzerAgent
from agents.agent_3_ad_placer.agent import AdPlacerAgent, PLACEMENT_SURFACE_TYPES, SURFACE_SYNONYMS
from agents.agent_3_ad_placer.schemas import AdPlacerConfig
from agents.agent_3_ad_placer.tracking import FrameSource

# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="VPP AI API",
    description="Virtual Product Placement AI API",
    version="1.0.0"
)


# ============================================================
# CORS - FRONTEND CONNECTION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # React + Vite
        "http://127.0.0.1:5173",
        "http://localhost:3000",  # React
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


agent2_instance = None


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
JOBS_DIR = BASE_DIR / "jobs"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)


class PlacementRequest(BaseModel):
    mode: Literal["direct", "recommendation"] = Field(
        description="direct resolves the prompt against detected surfaces; recommendation locks to the selected candidate."
    )
    selected_surface_id: Optional[str] = Field(
        default=None,
        description="Required for recommendation mode; optional for the matched candidate from the prompt in the first /jobs/analyze request."
    )
    prompt: Optional[str] = Field(
        default=None,
        description="Natural-language target preference used to select a detected surface in direct mode."
    )


def _job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{8}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    path = JOBS_DIR / job_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="Job not found.")
    return path


def _candidate_explanation(candidate, rank: int) -> dict:
    parts = candidate.score_breakdown
    points = {key: round(float(value) * 100, 1) for key, value in parts.items()}
    scene_fit = points.get("scene_compatibility", 0.0)
    clarity = points.get("sharpness", 0.0)
    if scene_fit >= 18:
        reason = f"{candidate.surface_type} matches the scene context well"
    elif candidate.surface_type in ("tv", "television", "monitor", "screen", "display"):
        reason = f"{candidate.surface_type} is a preferred display surface"
    else:
        reason = f"{candidate.surface_type} is a detected usable surface"
    if clarity < 4:
        reason += "; the preview frame may be relatively blurry"
    score = round(float(candidate.score) * 100, 1)
    risks = []
    if candidate.confidence < 0.55:
        risks.append("Agent 1 has low confidence in this surface detection; check the preview edges.")
    if candidate.area_ratio < 0.003:
        risks.append("The detected surface is small; fine ad text may be hard to read.")
    if score < 60:
        risks.append("This candidate has a lower suitability score than the stronger options.")
    return {
    "candidate_id": str(candidate.object_id),
    "rank": rank,
    "surface_type": candidate.surface_type,

    # Add this
    "polygon_points": np.asarray(
        candidate.quad,
        dtype=np.int32
    ).reshape(-1, 2).tolist(),

    "frame_id": candidate.frame_id,
    "timestamp_sec": candidate.timestamp_sec,
    "suitability_score": score,
    "score_breakdown_points": points,
    "detection_confidence": round(float(candidate.confidence), 3),
    "reason": reason,
    "risk_notes": risks,
}


def _make_recommendation_previews(
    job_id: str, video_path: Path, ad_path: Path, candidates: list,
    agent1_path: Path, agent2_path: Path,
) -> list:
    job_dir = _job_dir(job_id)
    results = []
    with FrameSource(video_path) as source:
        for rank, candidate in enumerate(candidates, start=1):
            filename = f"recommendation_{rank}.jpg"
            preview_path = job_dir / filename
            if candidate.object_id is not None:
                preview_config = AdPlacerConfig(
                    agent1_output_path=agent1_path,
                    agent2_output_path=agent2_path,
                    output_image_path=preview_path,
                )
                preview_result = AdPlacerAgent(preview_config).run(
                    ad_image_path=ad_path,
                    video_path=video_path,
                    render_video=False,
                    agent1_output_path=agent1_path,
                    agent2_output_path=agent2_path,
                    selected_surface_id=str(candidate.object_id),
                )
                if preview_result.blending_status.success and preview_path.is_file():
                    item = _candidate_explanation(candidate, rank)
                    item["risk_notes"].extend(
                        str(warning) for warning in
                        preview_result.placement_metrics.get("anchor_warnings", [])
                    )
                    item["preview_url"] = f"/jobs/{job_id}/files/{filename}"
                    item["preview_type"] = "ad_composite"
                    item["preview_scope"] = "anchor_frame_only"
                    results.append(item)
                    continue

            frame = source.read(candidate.frame_id, candidate.timestamp_sec)
            if frame is None:
                continue
            quad = np.asarray(candidate.quad, dtype=np.int32).reshape(-1, 1, 2)
            preview = frame.copy()
            cv2.polylines(preview, [quad], True, (0, 220, 80), 4, cv2.LINE_AA)
            x, y = candidate.quad[0]
            label = f"#{rank} {candidate.surface_type} | score {candidate.score * 100:.0f}/100"
            cv2.putText(preview, label, (max(8, int(x)), max(30, int(y) - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 80), 2, cv2.LINE_AA)
            if not cv2.imwrite(str(job_dir / filename), preview):
                continue
            item = _candidate_explanation(candidate, rank)
            item["preview_url"] = f"/jobs/{job_id}/files/{filename}"
            item["preview_type"] = "highlighted_surface"
            results.append(item)
    return results


def _candidate_bbox(candidate):
    points = np.asarray(candidate.quad, dtype=np.float32).reshape(-1, 2)
    return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())


def _same_screen_region(a, b) -> bool:
    """Detect duplicate labels/track IDs that refer to the same physical display rectangle."""
    ax0, ay0, ax1, ay1 = _candidate_bbox(a)
    bx0, by0, bx1, by1 = _candidate_bbox(b)
    aw, ah = max(1.0, ax1 - ax0), max(1.0, ay1 - ay0)
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    intersection = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = aw * ah + bw * bh - intersection
    if union > 0 and intersection / union >= 0.45:
        return True
    scale = max(1.0, min(max(aw, ah), max(bw, bh)))
    center_a = np.asarray([(ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5])
    center_b = np.asarray([(bx0 + bx1) * 0.5, (by0 + by1) * 0.5])
    area_ratio = (aw * ah) / max(bw * bh, 1.0)
    return float(np.linalg.norm(center_a - center_b)) < 0.12 * scale and 0.5 <= area_ratio <= 2.0


def _deduplicate_prompt_screens(candidates: list, prompt: str = "") -> list:
    """Collapse overlapping TV/laptop labels for one physical screen before left-to-right counting."""
    screen_types = {"tv", "television", "monitor", "screen", "display", "billboard", "signboard", "laptop", "tablet"}
    screens = [c for c in candidates if str(c.surface_type).strip().lower() in screen_types]
    if not screens:
        return candidates
    non_screens = [c for c in candidates if str(c.surface_type).strip().lower() not in screen_types]
    requested = set(AdPlacerAgent._requested_surface_types(prompt))

    def rank(candidate):
        kind = str(candidate.surface_type).strip().lower()
        if kind in requested:
            kind_priority = 3
        elif kind == "laptop" and not ({"laptop", "tablet"} & requested):
            kind_priority = 1
        else:
            kind_priority = 2
        return kind_priority, float(candidate.confidence), float(candidate.score)

    unique = []
    for candidate in sorted(screens, key=rank, reverse=True):
        if not any(_same_screen_region(candidate, existing) for existing in unique):
            unique.append(candidate)
    return unique + non_screens


def _prompt_candidate_payload(candidates: list, frame_w: int, frame_h: int) -> list:
    display_names = {"tv", "television", "monitor", "screen", "display", "laptop", "tablet", "billboard", "signboard"}
    displays = [c for c in candidates if str(c.surface_type).strip().lower() in display_names]
    displays.sort(key=lambda c: float(np.asarray(c.quad, dtype=np.float32)[:, 0].mean()))
    display_order = {str(c.object_id): index + 1 for index, c in enumerate(displays)}
    # Present candidates in visual order, not Agent 3's suitability order; its score is
    # only a tie-breaker and must not prime the language model toward the first item.
    visual_order = sorted(
        candidates,
        key=lambda c: (
            float(np.asarray(c.quad, dtype=np.float32)[:, 1].mean()),
            float(np.asarray(c.quad, dtype=np.float32)[:, 0].mean()),
            str(c.object_id),
        ),
    )
    payload = []
    for candidate in visual_order:
        center = np.asarray(candidate.quad, dtype=np.float32).mean(axis=0)
        x_ratio = float(center[0] / max(frame_w, 1))
        y_ratio = float(center[1] / max(frame_h, 1))
        horizontal = "left" if x_ratio < 0.38 else "right" if x_ratio > 0.62 else "center"
        vertical = "upper" if y_ratio < 0.38 else "lower" if y_ratio > 0.62 else "middle"
        payload.append({
            "candidate_id": str(candidate.object_id),
            "surface_type": candidate.surface_type,
            "suitability_score": round(float(candidate.score) * 100, 1),
            "detection_confidence": round(float(candidate.confidence), 3),
            "area_ratio": round(float(candidate.area_ratio), 5),
            "frame_id": candidate.frame_id,
            "center_x_ratio": round(x_ratio, 3),
            "center_y_ratio": round(y_ratio, 3),
            "position_in_frame": f"{vertical}-{horizontal}",
            "screen_order_from_left": display_order.get(str(candidate.object_id)),
            "visual_description": "",
            "frame_context": "",
            "nearby_objects": [],
            "visible_color_ratios": {},
        })
    return payload


def _enrich_prompt_candidates(candidates: list, video_path: Path, agent2, agent2_result: dict,
                              frame_w: int, frame_h: int, agent1_data: Optional[dict] = None,
                              generate_captions: bool = True) -> list:
    """Add per-surface visual evidence so prompt grounding is not driven by Agent 3 score."""
    payload = _prompt_candidate_payload(candidates, frame_w, frame_h)
    by_id = {item["candidate_id"]: item for item in payload}
    descriptions = [d for d in (agent2_result or {}).get("frame_descriptions", []) if isinstance(d, dict)]
    detected = (agent1_data or {}).get("detected_surfaces", [])

    def _nearby_evidence(candidate):
        center = np.asarray(candidate.quad, dtype=np.float32).mean(axis=0)
        nearby = []
        for obj in detected:
            if not isinstance(obj, dict) or str(obj.get("object_id")) == str(candidate.object_id):
                continue
            trajectory = obj.get("trajectory") or []
            observation = min(
                (t for t in trajectory if isinstance(t, dict) and t.get("polygon")),
                key=lambda t: abs(int(t.get("frame_id", 0)) - int(candidate.frame_id)),
                default=None,
            )
            if observation is not None and abs(int(observation.get("frame_id", 0)) - int(candidate.frame_id)) <= 30:
                points = np.asarray(observation["polygon"], dtype=np.float32).reshape(-1, 2)
            else:
                points = np.asarray((obj.get("roi") or {}).get("polygon_points", []), dtype=np.float32).reshape(-1, 2)
            if len(points) < 3:
                continue
            other_center = points.mean(axis=0)
            dx, dy = float(other_center[0] - center[0]), float(other_center[1] - center[1])
            distance = float(np.hypot(dx / max(frame_w, 1), dy / max(frame_h, 1)))
            if distance > 0.28:
                continue
            relation = "left" if abs(dx) > abs(dy) and dx < 0 else "right" if abs(dx) > abs(dy) else "above" if dy < 0 else "below"
            label = str((obj.get("roi") or {}).get("surface_type", "object"))
            nearby.append((distance, f"{label} {relation}"))
        return [description for _, description in sorted(nearby)[:5]]

    for candidate in candidates:
        item = by_id.get(str(candidate.object_id))
        if item is not None:
            item["nearby_objects"] = _nearby_evidence(candidate)
    try:
        with FrameSource(video_path) as source:
            # Cap image-caption calls on CPU; include the best-scoring candidates as well as
            # every display so user-described contents and positions have visual evidence.
            display_ids = {str(c.object_id) for c in candidates
                           if str(c.surface_type).strip().lower() in {
                               "tv", "television", "monitor", "screen", "display", "laptop",
                               "tablet", "billboard", "signboard", "poster", "picture", "frame",
                           }}
            chosen = []
            visual_order = sorted(
                candidates,
                key=lambda c: (
                    float(np.asarray(c.quad, dtype=np.float32)[:, 1].mean()),
                    float(np.asarray(c.quad, dtype=np.float32)[:, 0].mean()),
                ),
            )
            for c in visual_order:
                if str(c.object_id) in display_ids or len(chosen) < 4:
                    chosen.append(c)
                if len(chosen) >= (4 if generate_captions else 8):
                    break
            for candidate_index, candidate in enumerate(chosen, start=1):
                item = by_id.get(str(candidate.object_id))
                if item is None:
                    continue
                if descriptions:
                    nearest = min(descriptions, key=lambda d: abs(int(d.get("frame_number", 0)) - candidate.frame_id))
                    item["frame_context"] = str(nearest.get("caption", ""))[:240]
                frame = source.read(candidate.frame_id, candidate.timestamp_sec)
                if frame is None:
                    continue
                quad = np.asarray(candidate.quad, dtype=np.float32).reshape(4, 2)
                out_w = out_h = 256
                dst = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
                matrix = cv2.getPerspectiveTransform(quad, dst)
                crop = cv2.warpPerspective(frame, matrix, (out_w, out_h))
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                color_masks = {
                    "red": (((hue <= 10) | (hue >= 170)) & (sat >= 70) & (val >= 45)),
                    "orange": ((hue >= 11) & (hue <= 24) & (sat >= 65) & (val >= 55)),
                    "yellow": ((hue >= 25) & (hue <= 35) & (sat >= 60) & (val >= 55)),
                    "green": ((hue >= 36) & (hue <= 88) & (sat >= 55) & (val >= 45)),
                    "blue": ((hue >= 89) & (hue <= 130) & (sat >= 55) & (val >= 40)),
                    "purple": ((hue >= 131) & (hue <= 165) & (sat >= 50) & (val >= 40)),
                    "white": ((sat <= 55) & (val >= 185)),
                    "black": (val <= 48),
                }
                item["visible_color_ratios"] = {
                    color: round(float(np.count_nonzero(mask)) / float(mask.size), 3)
                    for color, mask in color_masks.items()
                }
                if generate_captions and agent is not None and hasattr(agent, "scene_classifier"):
                    try:
                        print(f"[PROMPT] Captioning candidate {candidate.object_id} ({candidate_index}/{len(chosen)})...")
                        item["visual_description"] = agent.scene_classifier.generate_caption(
                            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        )[:240]
                        print(f"[PROMPT] Candidate {candidate.object_id} caption ready.")
                    except Exception:
                        pass
    except Exception:
        # Agent 2 still receives geometry, Agent 1 labels and full-frame captions.
        pass
    return payload


def _prompt_color(prompt: str) -> Optional[str]:
    text = prompt.lower()
    colors = {
        "red": ("red", "أحمر", "احمر", "حمراء", "حمرا"),
        "orange": ("orange", "برتقالي", "برتقانية", "برتقاني"),
        "yellow": ("yellow", "أصفر", "اصفر", "صفراء", "صفرا"),
        "green": ("green", "أخضر", "اخضر", "خضراء", "خضرا"),
        "blue": ("blue", "أزرق", "ازرق", "زرقاء", "زرقا"),
        "purple": ("purple", "violet", "بنفسجي", "موف"),
        "white": ("white", "أبيض", "ابيض", "بيضاء", "بيضا"),
        "black": ("black", "أسود", "اسود", "سوداء", "سودا"),
    }
    for color, words in colors.items():
        if any((word in text) if not word.isascii() else re.search(rf"\b{re.escape(word)}\b", text)
               for word in words):
            return color
    return None


def _prompt_requires_visual_caption(prompt: str) -> bool:
    """Only run costly crop captioning when the prompt describes screen contents/context."""
    tokens = re.findall(r"[a-z0-9]+|[\u0600-\u06ff]+", prompt.lower())
    neutral = {
        "please", "put", "place", "add", "insert", "show", "use", "apply", "render", "display",
        "ad", "ads", "advertisement", "advertisements", "product", "it", "this", "that", "the", "a", "an",
        "on", "onto", "in", "at", "to", "of", "and", "my", "for", "here", "there",
        "left", "right", "center", "middle", "upper", "lower", "top", "bottom", "first", "second", "third",
        "leftmost", "rightmost", "1st", "2nd", "3rd",
        "red", "orange", "yellow", "green", "blue", "purple", "violet", "white", "black",
        "is", "are", "please",
        "حط", "حطي", "ضع", "ضعي", "خلي", "خلّي", "حطوا", "اعرض", "عرض", "ضيف", "ضيفي",
        "الإعلان", "الاعلان", "اعلان", "إعلان", "على", "علي", "في", "فوق", "تحت", "اليمين", "يمين",
        "الشمال", "شمال", "اليسار", "يسار", "الوسط", "منتصف", "الأولى", "الاولى", "الأول", "الاول",
        "الثانية", "التانية", "الثاني", "التاني", "الثالثة", "التالتة", "الثالث", "التالت",
        "أحمر", "احمر", "حمراء", "حمرا", "برتقالي", "برتقانية", "برتقاني", "أصفر", "اصفر", "صفراء", "صفرا",
        "أخضر", "اخضر", "خضراء", "خضرا", "أزرق", "ازرق", "زرقاء", "زرقا", "بنفسجي", "موف", "أبيض", "ابيض",
        "بيضاء", "بيضا", "أسود", "اسود", "سوداء", "سودا",
    }
    neutral.update(word for synonyms in SURFACE_SYNONYMS.values() for phrase in synonyms for word in phrase.lower().split())
    return any(token not in neutral for token in tokens)


def _deterministic_prompt_match(prompt: str, candidates: list, payload: list, allow_color_only: bool = True):
    """Resolve strong color/position/type cues before asking the language model to rank semantics."""
    if not candidates:
        return None, None
    text = prompt.lower()
    by_id = {str(item["candidate_id"]): item for item in payload}
    display_types = {"tv", "television", "monitor", "screen", "display", "laptop", "tablet", "billboard", "signboard"}
    mentions_display = any(term in text for term in (
        "screen", "monitor", "display", "tv", "television", "billboard", "signboard",
        "advertising board", "outdoor sign", "digital signage",
        "شاشة", "شاشه", "تلفزيون", "تليفزيون", "مونيتور", "لوحة اعلانات", "لوحة إعلانات", "يافطة", "يفطة",
    ))
    pool = [c for c in candidates if not mentions_display or c.surface_type.strip().lower() in display_types]
    if not pool:
        pool = list(candidates)

    requested = AdPlacerAgent._requested_surface_types(prompt)
    type_match = not requested
    if requested:
        typed = []
        for candidate in pool:
            surface = candidate.surface_type.strip().lower()
            if any(
                surface == target
                or surface in AdPlacerAgent._requested_surface_types(target)
                or target in AdPlacerAgent._requested_surface_types(surface)
                or (target in {"tv", "television", "monitor", "screen", "display", "billboard"}
                    and surface in display_types)
                for target in requested
            ):
                typed.append(candidate)
        if typed:
            pool = typed
            type_match = True

    color = _prompt_color(prompt)
    color_match = color is None
    if color and type_match:
        ratios = [(float(by_id.get(str(c.object_id), {}).get("visible_color_ratios", {}).get(color, 0)), c)
                  for c in pool]
        best_ratio = max((ratio for ratio, _ in ratios), default=0.0)
        if best_ratio >= 0.12:
            pool = [c for ratio, c in ratios if ratio >= max(0.10, best_ratio - 0.06)]
            color_match = True

    ordered = sorted(pool, key=lambda c: float(np.asarray(c.quad, dtype=np.float32)[:, 0].mean()))
    horizontal = None
    if any(term in text for term in ("leftmost", "left-hand", "left side", "on the left", "left screen", "left monitor", "at the left", "الشمال", "اليسار", "شمال", "يسار")):
        horizontal = "left"
    elif any(term in text for term in ("rightmost", "right-hand", "right side", "on the right", "right screen", "right monitor", "at the right", "اليمين", "يمين")):
        horizontal = "right"
    elif any(term in text for term in ("center", "central", "middle screen", "middle monitor", "وسط الشاشة", "الوسط", "في النص", "منتصف")):
        horizontal = "center"
    vertical = None
    if any(term in text for term in ("topmost", "upper", "top screen", "above", "على فوق", "فوق", "الأعلى", "الاعلى")):
        vertical = "top"
    elif any(term in text for term in ("bottommost", "lower", "bottom screen", "below", "تحت", "الأسفل", "الاسفل")):
        vertical = "bottom"
    elif "middle" in text or "منتصف" in text:
        vertical = "center"
    if (horizontal or vertical) and type_match and color_match:
        points = {str(c.object_id): np.asarray(c.quad, dtype=np.float32).mean(axis=0) for c in ordered}
        xs = [float(p[0]) for p in points.values()]
        ys = [float(p[1]) for p in points.values()]
        target_x = (min(xs) if horizontal == "left" else max(xs) if horizontal == "right"
                    else 0.5 * (min(xs) + max(xs)) if horizontal == "center" else None)
        target_y = (min(ys) if vertical == "top" else max(ys) if vertical == "bottom"
                    else 0.5 * (min(ys) + max(ys)) if vertical == "center" else None)
        x_scale = max(max(xs) - min(xs), 1.0)
        y_scale = max(max(ys) - min(ys), 1.0)
        selected = min(ordered, key=lambda c: (
            (abs(float(points[str(c.object_id)][0]) - target_x) / x_scale if target_x is not None else 0.0)
            + (abs(float(points[str(c.object_id)][1]) - target_y) / y_scale if target_y is not None else 0.0)
        ))
        return selected, "explicit_position"

    ordinal = None
    for number, words in ((1, ("first", "1st", "الأولى", "الاولى", "الأول", "الاول")),
                          (2, ("second", "2nd", "الثانية", "التانية", "الثاني", "التاني")),
                          (3, ("third", "3rd", "الثالثة", "التالتة", "الثالث", "التالت"))):
        if any(word in text for word in words):
            ordinal = number
            break
    if ordinal is not None and ordered and type_match and color_match:
        index = min(ordinal - 1, len(ordered) - 1)
        return ordered[index], "explicit_ordinal"

    if allow_color_only and color and pool and type_match and color_match:
        return max(pool, key=lambda c: float(by_id.get(str(c.object_id), {}).get("visible_color_ratios", {}).get(color, 0))), "explicit_color"

    # Exact surface-name matches are deterministic, but semantic visual descriptions are left to Agent 2.
    if requested:
        if len(pool) == 1 and color_match:
            return pool[0], "explicit_surface_type"
    return None, None


def _resolve_prompt_candidate(prompt: str, candidates: list, video_path: Path, agent2,
                              agent2_result: dict, frame_w: int, frame_h: int,
                              agent1_data: Optional[dict] = None):
    """Use explicit visual cues, then Agent 2 semantic grounding, then best viable fit."""
    original_count = len(candidates)
    candidates = _deduplicate_prompt_screens(candidates, prompt)
    if original_count != len(candidates):
        print(f"[PROMPT] Collapsed overlapping detections: {original_count} -> {len(candidates)} unique screen(s).")
    payload = _prompt_candidate_payload(candidates, frame_w, frame_h)
    needs_visual_caption = _prompt_requires_visual_caption(prompt)
    selected, method = _deterministic_prompt_match(
        prompt, candidates, payload, allow_color_only=not needs_visual_caption
    )

    if selected is None and _prompt_color(prompt) and not needs_visual_caption:
        print("[PROMPT] Measuring candidate screen colors (caption model skipped)...")
        payload = _enrich_prompt_candidates(
            candidates, video_path, agent2, agent2_result, frame_w, frame_h, agent1_data,
            generate_captions=False,
        )
        selected, method = _deterministic_prompt_match(
            prompt, candidates, payload, allow_color_only=not needs_visual_caption
        )

    if selected is None and needs_visual_caption:
        print(f"[PROMPT] Prompt describes visual content; grounding across {len(candidates)} candidate(s)...")
        payload = _enrich_prompt_candidates(
            candidates, video_path, agent2, agent2_result, frame_w, frame_h, agent1_data,
            generate_captions=True,
        )
        selected, method = _deterministic_prompt_match(
            prompt, candidates, payload, allow_color_only=False
        )

    if selected is not None:
        interpretation = {
            "intent_clear": True,
            "confidence": 0.96,
            "matched_candidate_ids": [str(selected.object_id)],
            "target_description": f"the {selected.surface_type} selected by the prompt's {method.replace('_', ' ')} cue",
            "reason": "The target was matched from detected surface geometry and visual evidence before considering placement suitability.",
            "clarification_question": "",
            "selection_method": method,
        }
        return selected, interpretation, payload

    if not needs_visual_caption:
        selected = candidates[0]
        print(f"[PROMPT] No content/location detail to resolve; using Agent 3's top candidate {selected.object_id}.")
        interpretation = {
            "intent_clear": True,
            "confidence": 0.35,
            "matched_candidate_ids": [str(selected.object_id)],
            "target_description": f"the best detected {selected.surface_type} candidate",
            "reason": "The prompt named a surface but did not distinguish between matching candidates, so the best physically placeable surface was selected.",
            "clarification_question": "",
            "selection_method": "best_available_fallback",
        }
        return selected, interpretation, payload

    interpretation = None
    if agent2 is not None and hasattr(agent2, "interpret_placement_request"):
        try:
            interpretation = agent2.interpret_placement_request(
                prompt.strip(), agent2_result or {}, payload
            )
        except Exception as exc:
            interpretation = {
                "intent_clear": False,
                "confidence": 0.0,
                "matched_candidate_ids": [],
                "target_description": "",
                "reason": f"Semantic matching was unavailable: {exc}",
                "clarification_question": "",
            }
    if isinstance(interpretation, dict):
        valid = {str(c.object_id): c for c in candidates}
        for candidate_id in interpretation.get("matched_candidate_ids", []):
            selected = valid.get(str(candidate_id))
            if selected is not None:
                interpretation["intent_clear"] = True
                interpretation["selection_method"] = "agent2_semantic_match"
                return selected, interpretation, payload

    # A vague but usable prompt should still make progress. Agent 3's quality score
    # is only the fallback when no prompt cue can distinguish available candidates.
    selected = candidates[0]
    interpretation = {
        "intent_clear": True,
        "confidence": 0.35,
        "matched_candidate_ids": [str(selected.object_id)],
        "target_description": f"the best detected {selected.surface_type} candidate",
        "reason": "No candidate had a stronger match to the prompt, so the best physically placeable surface was selected.",
        "clarification_question": "",
        "selection_method": "best_available_fallback",
    }
    return selected, interpretation, payload


def _agent2_mentions_display(agent2_result: dict) -> bool:
    """Return true when Agent 2 saw a plausible planar display needing a detector retry."""
    parts = []
    for item in agent2_result.get("frame_descriptions", []):
        if isinstance(item, dict):
            parts.append(str(item.get("caption", "")))
    scene = agent2_result.get("scene_analysis", {})
    if isinstance(scene, dict):
        for value in scene.values():
            parts.extend(map(str, value if isinstance(value, list) else [value]))
    text = " ".join(parts).lower()
    return re.search(r"\b(tv|television|monitor|screen|display)\b", text) is not None


def _prompt_mentions_display(prompt: Optional[str]) -> bool:
    if not prompt:
        return False
    text = prompt.lower()
    return any(term in text for term in (
        "tv", "television", "monitor", "screen", "display", "billboard", "signboard", "hoarding",
        "advertising board", "outdoor sign", "digital signage",
        "شاشة", "شاشه", "تلفزيون", "تليفزيون", "مونيتور", "لوحة اعلانات", "لوحة إعلانات", "يافطة", "يفطة",
    ))


def _agent2_mentions_chroma_screen(agent2_result: dict) -> bool:
    parts = [str(item.get("caption", "")) for item in agent2_result.get("frame_descriptions", [])
             if isinstance(item, dict)]
    text = " ".join(parts).lower()
    return "green screen" in text or "chroma key" in text


def _append_tv_fallback(agent1_data: dict, fallback_result) -> int:
    """Append high-resolution TV detections with IDs that cannot collide with Agent 1 IDs."""
    surfaces = agent1_data.setdefault("detected_surfaces", [])
    ids = [int(item["object_id"]) for item in surfaces
           if isinstance(item, dict) and str(item.get("object_id", "")).isdigit()]
    next_id = max(ids, default=0) + 1000
    added = 0
    fallback_surfaces = (fallback_result.get("detected_surfaces", [])
                         if isinstance(fallback_result, dict)
                         else fallback_result.detected_surfaces)
    for surface in fallback_surfaces:
        item = surface if isinstance(surface, dict) else surface.model_dump()
        item["object_id"] = next_id
        next_id += 1
        surfaces.append(item)
        added += 1
    agent1_data["total_surfaces"] = len(surfaces)
    labels = [str(item.get("roi", {}).get("surface_type", "")) for item in surfaces]
    agent1_data["feedback_prompt"] = "Agent 1 detected: " + ", ".join(labels) if labels else "Agent 1 did not detect any objects."
    return added


def _detect_green_display(video_path: Path, sample_interval: int = 5) -> dict:
    """Detect a large chroma-green planar screen when the object detector misses the TV class."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"detected_surfaces": []}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_index = 0
    samples = []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % sample_interval == 0:
                h, w = frame.shape[:2]
                work_w = min(w, 1280)
                scale_x, scale_y = w / work_w, h / max(1, int(round(h * work_w / w)))
                work_frame = (cv2.resize(frame, (work_w, int(round(h * work_w / w))),
                                         interpolation=cv2.INTER_AREA)
                              if work_w < w else frame)
                hsv = cv2.cvtColor(work_frame, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, np.array([35, 70, 70]), np.array([90, 255, 255]))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                frame_area = float(work_frame.shape[0] * work_frame.shape[1])
                best = None
                for contour in contours:
                    area = float(cv2.contourArea(contour))
                    if area < 0.01 * frame_area:
                        continue
                    perimeter = cv2.arcLength(contour, True)
                    poly = cv2.approxPolyDP(contour, 0.02 * perimeter, True).reshape(-1, 2)
                    if len(poly) != 4 or not cv2.isContourConvex(poly.reshape(-1, 1, 2)):
                        continue
                    edges = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
                    surf_w = 0.5 * (edges[0] + edges[2])
                    surf_h = 0.5 * (edges[1] + edges[3])
                    aspect = max(surf_w, surf_h) / max(min(surf_w, surf_h), 1.0)
                    x, y, bw, bh = cv2.boundingRect(contour)
                    rectangularity = area / max(float(bw * bh), 1.0)
                    if not (1.15 <= aspect <= 2.8 and rectangularity >= 0.72):
                        continue
                    if best is None or area > best[0]:
                        best = (area, poly)
                if best is not None:
                    poly = best[1].astype(np.float32)
                    poly[:, 0] *= scale_x
                    poly[:, 1] *= scale_y
                    poly = np.rint(poly).astype(int)
                    contour_area = best[0]
                    confidence = float(min(0.96, 0.82 + 0.14 * min(contour_area / (0.08 * frame_area), 1.0)))
                    samples.append({
                        "frame_id": frame_index,
                        "timestamp_sec": frame_index / fps,
                        "confidence": confidence,
                        "polygon": poly.astype(int).tolist(),
                    })
            frame_index += 1
    finally:
        cap.release()

    if not samples:
        return {"detected_surfaces": []}
    best_sample = max(samples, key=lambda item: item["confidence"])
    surface = {
        "object_id": 0,
        "first_seen_frame": samples[0]["frame_id"],
        "first_seen_timestamp_sec": samples[0]["timestamp_sec"],
        "frame_id": best_sample["frame_id"],
        "timestamp_sec": best_sample["timestamp_sec"],
        "blur_score": 100.0,
        "roi": {
            "surface_type": "tv",
            "confidence": best_sample["confidence"],
            "polygon_points": best_sample["polygon"],
            "exact_active_area": True,
        },
        "trajectory": samples,
    }
    return {"detected_surfaces": [surface]}


def _has_agent1_display(agent1_data: dict) -> bool:
    display_names = {"tv", "television", "monitor", "screen", "display"}
    return any(
        str((surface.get("roi") or {}).get("surface_type", "")).strip().lower() in display_names
        for surface in agent1_data.get("detected_surfaces", [])
        if isinstance(surface, dict)
    )


def _has_ranked_display(candidates: list) -> bool:
    display_names = {"tv", "television", "monitor", "screen", "display", "laptop", "tablet", "billboard", "signboard"}
    return any(candidate.surface_type.strip().lower() in display_names for candidate in candidates)


def _run_display_fallback(agent1_data: dict, agent2_result: dict, video_path: Path) -> tuple[int, Optional[str]]:
    """Augment Agent 1 when Agent 2 sees a display that Agent 1 missed."""
    try:
        added = 0
        if _agent2_mentions_chroma_screen(agent2_result):
            added = _append_tv_fallback(agent1_data, _detect_green_display(video_path))
        if not added:
            tv_result = FrameSelectorAgent(
                detection_confidence=0.20,
                target_class_ids=[62],  # COCO class 62 is "tv" for yolov8n-seg.pt
                detection_interval=15,
                imgsz=768,
            ).process_video(str(video_path))
            added = _append_tv_fallback(agent1_data, tv_result)
        if added:
            return added, "Agent 1 missed the display at the default resolution; a targeted TV/chroma-screen fallback was used."
        return 0, "Agent 2 described a display, but neither targeted TV detection nor the chroma-screen fallback could locate its surface."
    except Exception as exc:
        return 0, f"Targeted display detection fallback failed: {exc}"


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "message": "VPP AI API is running!"
    }


# ============================================================
# PROCESS VIDEO
# ============================================================

@app.post(
    "/process",
    summary="Legacy full placement (Agent 3)",
    description="Runs Agent 1, Agent 2, and the full Agent 3 placement pipeline, including video tracking and rendering.",
)
async def process_video(
    video: UploadFile = File(...),
    advertisement: UploadFile = File(...),
    prompt: str = Form(...)
):

    # --------------------------------------------------------
    # 1. Create unique job ID
    # --------------------------------------------------------

    job_id = uuid.uuid4().hex[:8]

    # --------------------------------------------------------
    # 2. Save uploaded video
    # --------------------------------------------------------

    video_filename = f"{job_id}_{video.filename}"
    video_path = UPLOADS_DIR / video_filename

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    # --------------------------------------------------------
    # 3. Save uploaded advertisement
    # --------------------------------------------------------

    ad_filename = f"{job_id}_{advertisement.filename}"
    advertisement_path = UPLOADS_DIR / ad_filename

    with open(advertisement_path, "wb") as buffer:
        shutil.copyfileobj(advertisement.file, buffer)

    # --------------------------------------------------------
    # 4. Run Agent 1
    # --------------------------------------------------------

    agent1 = FrameSelectorAgent()

    agent1_result = agent1.process_video(
        str(video_path)
    )
    # --------------------------------------------------------
    # 5. Run Agent 2
    # --------------------------------------------------------

    global agent2_instance

    if agent2_instance is None:
        print("Initializing Agent 2 for the first time...")
        # Fewer sampled frames reduce CPU time and memory pressure on laptops.
        agent2_instance = ContextAnalyzerAgent(
            num_frames=8,
            aggregator_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        )

    agent2_result = agent2_instance.analyze_video(
        str(video_path)
)

    # Keep the legacy /process route in sync with /jobs/analyze: Agent 2 can identify a TV
    # that the default Agent 1 pass misses (especially a chroma-green display).
    agent1_data = agent1_result.model_dump()
    process_warnings = []
    if (_agent2_mentions_display(agent2_result) or _prompt_mentions_display(prompt)) and not _has_agent1_display(agent1_data):
        added, warning = _run_display_fallback(agent1_data, agent2_result, video_path)
        if added:
            print(f"Added {added} display candidate(s) using the targeted fallback.")
        if warning:
            process_warnings.append(warning)
     # --------------------------------------------------------
    # 6. Save Agent 1 and Agent 2 outputs
    # --------------------------------------------------------

    agent1_output_path = OUTPUTS_DIR / f"{job_id}_agent1.json"
    agent2_output_path = OUTPUTS_DIR / f"{job_id}_agent2.json"

    with open(agent1_output_path, "w", encoding="utf-8") as f:
        json.dump(
            agent1_data,
            f,
            indent=4,
            ensure_ascii=False
        )

    with open(agent2_output_path, "w", encoding="utf-8") as f:
        json.dump(
            agent2_result,
            f,
            indent=4,
            ensure_ascii=False
        )
    # --------------------------------------------------------
    # 7. Run Agent 3
    # --------------------------------------------------------

    agent3 = AdPlacerAgent()
    selected_surface_id = None
    prompt_interpretation = None
    if prompt and prompt.strip():
        print("[PROMPT] Resolving user prompt against detected surfaces...")
        with FrameSource(video_path) as source:
            prompt_candidates = agent3.rank_surfaces(
                agent1_data,
                agent3._scene_sections(agent2_result),
                source.width,
                source.height,
            )
            prompt_candidates = [
                candidate for candidate in prompt_candidates
                if candidate.surface_type.strip().lower() in PLACEMENT_SURFACE_TYPES
            ]
            if prompt_candidates:
                selected_candidate, prompt_interpretation, _ = _resolve_prompt_candidate(
                    prompt.strip(), prompt_candidates, video_path, agent2_instance,
                    agent2_result, source.width, source.height, agent1_data,
                )
                selected_surface_id = str(selected_candidate.object_id)
                print(f"[PROMPT] Selected candidate {selected_surface_id} using "
                      f"{prompt_interpretation.get('selection_method', 'prompt match')}.")

    print("Starting Agent 3 placement and video tracking...")
    result = agent3.run(
        ad_image_path=advertisement_path,
        video_path=video_path,
        render_video=True,
        user_prompt=None if selected_surface_id is not None else prompt,
        agent1_output_path=agent1_output_path,
        agent2_output_path=agent2_output_path,
        selected_surface_id=selected_surface_id,
    )

    # --------------------------------------------------------
    # 8. Check result
    # --------------------------------------------------------

    if not result.blending_status.success:

        return {
            "status": "failed",
            "job_id": job_id,
            "prompt": prompt,
            "prompt_interpretation": prompt_interpretation,
            "message": result.blending_status.message,
            "warnings": process_warnings,
            "result": result.model_dump()
        }

    # --------------------------------------------------------
    # 9. Copy output video to API outputs folder
    # --------------------------------------------------------

    output_video_url = None
    output_image_url = None

    if result.output_video_path:

        source_video = Path(result.output_video_path)

        if source_video.exists():

            final_video_name = f"{job_id}_result.mp4"
            final_video_path = OUTPUTS_DIR / final_video_name

            shutil.copy2(
                source_video,
                final_video_path
            )

            output_video_url = f"/outputs/{final_video_name}"

    # --------------------------------------------------------
    # 10. Copy output image to API outputs folder
    # --------------------------------------------------------

    if result.output_image_path:

        source_image = Path(result.output_image_path)

        if source_image.exists():

            final_image_name = f"{job_id}_result.jpg"
            final_image_path = OUTPUTS_DIR / final_image_name

            shutil.copy2(
                source_image,
                final_image_path
            )

            output_image_url = f"/outputs/{final_image_name}"

    # --------------------------------------------------------
    # 11. Return API response
    # --------------------------------------------------------

    return {
        "status": "completed",
        "job_id": job_id,
        "prompt": prompt,
        "prompt_interpretation": prompt_interpretation,
        "warnings": process_warnings,

        "output_video_url": output_video_url,
        "output_image_url": output_image_url,

        "result": result.model_dump()
    }


# ============================================================
# GET OUTPUT FILE
# ============================================================

@app.post(
    "/jobs/analyze",
    summary="Analyze and return recommendations (or run direct placement)",
    description=(
        "Recommendation mode returns Agent 3 single-frame previews only; it does not render a final video. "
        "After the user selects a surface, POST /jobs/{job_id}/place runs Agent 3's full tracking and video compositor. "
        "Direct mode with a clear prompt runs that same full Agent 3 pipeline within this request."
    ),
)
def analyze_job(
    video: UploadFile = File(...),
    advertisement: UploadFile = File(...),
    mode: Literal["direct", "recommendation"] = Form("recommendation"),
    prompt: Optional[str] = Form(None),
):
    """Analyze uploads; direct mode interprets its prompt and can place in this same request."""
    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    video_ext = Path(video.filename or "video.mp4").suffix or ".mp4"
    ad_ext = Path(advertisement.filename or "advertisement.png").suffix or ".png"
    video_path = job_dir / f"video{video_ext}"
    ad_path = job_dir / f"advertisement{ad_ext}"
    with video_path.open("wb") as target:
        shutil.copyfileobj(video.file, target)
    with ad_path.open("wb") as target:
        shutil.copyfileobj(advertisement.file, target)

    warnings = []
    try:
        agent1_result = FrameSelectorAgent().process_video(str(video_path))
        agent1_path = job_dir / "agent1.json"
        agent1_data = agent1_result.model_dump()
        agent1_path.write_text(
            json.dumps(agent1_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent 1 analysis failed: {exc}") from exc

    global agent2_instance
    try:
        if agent2_instance is None:
            print("Initializing lightweight Agent 2 for the first time...")
            agent2_instance = ContextAnalyzerAgent(
                num_frames=8,
                aggregator_model_name="Qwen/Qwen2.5-0.5B-Instruct",
            )
        agent2_result = agent2_instance.analyze_video(str(video_path))
    except Exception as exc:
        # Agent 1 candidates still have useful confidence/clarity scores. Let the
        # client proceed while making the missing scene context explicit.
        warnings.append(f"Scene analysis unavailable; recommendations use visual detection only: {exc}")
        agent2_result = {"frame_descriptions": [], "scene_analysis": {}}
    agent2_path = job_dir / "agent2.json"
    agent2_path.write_text(json.dumps(agent2_result, indent=2, ensure_ascii=False), encoding="utf-8")

    placer = AdPlacerAgent()
    scene_sections = placer._scene_sections(agent2_result)
    frame_w = frame_h = 0
    try:
        with FrameSource(video_path) as source:
            frame_w, frame_h = source.width, source.height
            candidates = placer.rank_surfaces(
                agent1_result.model_dump(), scene_sections, source.width, source.height
            )
        candidates = [
            candidate for candidate in candidates
            if candidate.surface_type.strip().lower() in PLACEMENT_SURFACE_TYPES
        ]
        # Do not let unrelated detections hide a missed screen from the targeted fallback.
        needs_display_fallback = (
            (_agent2_mentions_display(agent2_result) or _prompt_mentions_display(prompt))
            and not _has_ranked_display(candidates)
        )
        if not candidates or needs_display_fallback:
            added, fallback_warning = _run_display_fallback(agent1_data, agent2_result, video_path)
            if added:
                agent1_path.write_text(
                    json.dumps(agent1_data, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                candidates = placer.rank_surfaces(
                    agent1_data, scene_sections, source.width, source.height
                )
                candidates = [
                    candidate for candidate in candidates
                    if candidate.surface_type.strip().lower() in PLACEMENT_SURFACE_TYPES
                ]
            if fallback_warning:
                warnings.append(fallback_warning)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build placement recommendations: {exc}") from exc

    interpretation = None
    prompt_interpreter_warning = None
    if mode == "direct":
        if prompt and prompt.strip() and candidates:
            selected_candidate, interpretation, _ = _resolve_prompt_candidate(
                prompt.strip(), candidates, video_path, agent2_instance, agent2_result,
                frame_w, frame_h, agent1_data,
            )
            interpretation["matched_candidate_ids"] = [str(selected_candidate.object_id)]
        else:
            interpretation = {
                "intent_clear": False,
                "confidence": 0.0,
                "matched_candidate_ids": [],
                "target_description": "",
                "reason": "No clear placement target was provided." if not prompt else "No eligible surface was detected.",
                "clarification_question": "Name a surface such as a monitor, TV, poster, or billboard.",
            }

    # Prompt mode resolves a best candidate and runs directly; recommendation mode
    # always returns the ranked surface choices.
    needs_recommendations = mode == "recommendation" or not interpretation or not interpretation["intent_clear"]
    recommendations = []
    if needs_recommendations and candidates:
        try:
            recommendations = _make_recommendation_previews(
                job_id, video_path, ad_path, candidates, agent1_path, agent2_path
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not build placement recommendations: {exc}") from exc

    (job_dir / "job.json").write_text(json.dumps({
        "job_id": job_id,
        "video": video_path.name,
        "advertisement": ad_path.name,
        "status": "awaiting_placement",
        "warnings": warnings,
    }, indent=2), encoding="utf-8")
    (job_dir / "recommendations.json").write_text(
        json.dumps(recommendations, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if mode == "direct" and interpretation and interpretation["intent_clear"]:
        placement_response = place_job(
            job_id,
            PlacementRequest(
                mode="direct",
                selected_surface_id=interpretation["matched_candidate_ids"][0],
                prompt=prompt,
            ),
        )
        placement_response["prompt_interpretation"] = interpretation
        if interpretation.get("selection_method") == "best_available_fallback":
            placement_response["assistant_message"] = (
                f"I placed the ad on {interpretation['target_description']}. "
                "The requested detail did not match a detected surface, so I used the best available placement surface."
            )
        else:
            placement_response["assistant_message"] = (
                f"I matched your request and placed the ad on {interpretation['target_description'] or 'the selected surface'}."
            )
        return placement_response

    if mode == "direct":
        return {
            "job_id": job_id,
            "status": "needs_recommendation" if recommendations else "no_eligible_surfaces",
            "mode": "direct",
            "prompt": prompt,
            "requires_user_choice": bool(recommendations),
            "prompt_interpretation": interpretation,
            "assistant_message": (
                "I could not match your prompt to one clear available surface. Review these recommendations or make the prompt more specific."
                if recommendations else
                "No supported advertising surface was found in this video."
            ),
            "warnings": warnings + ([{"type": "prompt_interpreter_unavailable", "message": prompt_interpreter_warning}]
                                    if prompt_interpreter_warning else []),
            "recommendations": recommendations,
        }

    return {
        "job_id": job_id,
        "status": "awaiting_placement",
        "mode": "recommendation",
        "message": (
            "Analysis complete. Choose a recommendation or submit direct mode to place the ad."
            if recommendations else
            "Analysis complete, but no supported advertising surface was found. Try a video with a TV, monitor, laptop, poster, or billboard."
        ),
        "warnings": warnings,
        "recommendations": recommendations,
    }


@app.post(
    "/jobs/{job_id}/place",
    summary="Run full Agent 3 placement and video tracking",
    description=(
        "Runs AdPlacerAgent.run(render_video=True) with the selected surface, using Agent 3's surface initialization, "
        "planar tracking, temporal smoothing, edge refinement, per-frame compositing, and video rendering."
    ),
)
def place_job(job_id: str, request: PlacementRequest):
    """Render a direct placement or lock Agent 3 to a recommended surface."""
    job_dir = _job_dir(job_id)
    info_path = job_dir / "job.json"
    if not info_path.exists():
        raise HTTPException(status_code=404, detail="Job metadata not found.")
    job_info = json.loads(info_path.read_text(encoding="utf-8"))
    if request.mode == "recommendation" and request.selected_surface_id is None:
        raise HTTPException(status_code=422, detail="selected_surface_id is required in recommendation mode.")

    config = AdPlacerConfig(
        agent1_output_path=job_dir / "agent1.json",
        agent2_output_path=job_dir / "agent2.json",
        output_image_path=job_dir / "result.jpg",
        output_video_path=job_dir / "result.mp4",
    )
    placer = AdPlacerAgent(config)
    selected_surface_id = request.selected_surface_id
    prompt_interpretation = None
    if request.mode == "direct" and selected_surface_id is None and request.prompt and request.prompt.strip():
        agent1_data = json.loads(config.agent1_output_path.read_text(encoding="utf-8"))
        agent2_result = json.loads(config.agent2_output_path.read_text(encoding="utf-8")) if config.agent2_output_path.exists() else {}
        global agent2_instance
        if agent2_instance is None:
            try:
                agent2_instance = ContextAnalyzerAgent(
                    num_frames=8,
                    aggregator_model_name="Qwen/Qwen2.5-0.5B-Instruct",
                )
            except Exception:
                agent2_instance = None
        video_path = job_dir / job_info["video"]
        scene_sections = placer._scene_sections(agent2_result)
        with FrameSource(video_path) as source:
            candidates = placer.rank_surfaces(
                agent1_data, scene_sections, source.width, source.height
            )
            candidates = [c for c in candidates if c.surface_type.strip().lower() in PLACEMENT_SURFACE_TYPES]
            if candidates:
                selected, prompt_interpretation, _ = _resolve_prompt_candidate(
                    request.prompt.strip(), candidates, video_path, agent2_instance,
                    agent2_result, source.width, source.height, agent1_data,
                )
                selected_surface_id = str(selected.object_id)
    result = placer.run(
        ad_image_path=job_dir / job_info["advertisement"],
        video_path=job_dir / job_info["video"],
        render_video=True,
        user_prompt=None if selected_surface_id is not None else request.prompt,
        agent1_output_path=config.agent1_output_path,
        agent2_output_path=config.agent2_output_path,
        selected_surface_id=selected_surface_id,
    )
    if not result.blending_status.success:
        job_info["status"] = "placement_failed"
        info_path.write_text(json.dumps(job_info, indent=2), encoding="utf-8")
        raise HTTPException(status_code=422, detail={
            "status": "placement_failed",
            "job_id": job_id,
            "message": result.blending_status.message,
            "result": result.model_dump(),
        })

    job_info["status"] = "completed"
    job_info["selected_surface_id"] = result.selected_surface_id
    job_info["selected_frame_id"] = result.selected_frame_id
    info_path.write_text(json.dumps(job_info, indent=2), encoding="utf-8")

    placement_warnings = list(result.placement_metrics.get("anchor_warnings", []))
    video_info = result.placement_metrics.get("video", {})
    if video_info.get("error"):
        placement_warnings.append(f"Video render warning: {video_info['error']}")

    return {
        "status": "completed",
        "job_id": job_id,
        "mode": request.mode,
        "prompt": request.prompt,
        "prompt_interpretation": prompt_interpretation,
        "selected_surface_id": result.selected_surface_id,
        "selected_frame_id": result.selected_frame_id,
        "placement_score": result.placement_metrics.get("selection_score"),
        "score_breakdown": result.placement_metrics.get("score_breakdown", {}),
        "placement_warnings": placement_warnings,
        "output_image_url": f"/jobs/{job_id}/files/result.jpg",
        "output_video_url": f"/jobs/{job_id}/files/result.mp4" if result.output_video_path else None,
        "result": result.model_dump(),
    }


@app.get("/jobs/{job_id}/files/{filename}")
def get_job_file(job_id: str, filename: str):
    job_dir = _job_dir(job_id)
    safe_name = Path(filename).name
    file_path = job_dir / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Job file not found.")
    return FileResponse(path=file_path, filename=safe_name)


@app.get("/outputs/{filename}")
def get_output(filename: str):

    # Prevent path traversal
    safe_filename = Path(filename).name

    file_path = OUTPUTS_DIR / safe_filename

    if not file_path.exists():
        return {
            "status": "error",
            "message": "Output file not found."
        }

    return FileResponse(
        path=file_path,
        filename=safe_filename
    )
