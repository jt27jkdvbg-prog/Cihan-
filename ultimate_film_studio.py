
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cihan Ultimate Film Studio - pipeline guard and final quality gate.

This module validates the film project before rendering and verifies
the actual final MP4 after the existing Wan + audio stages.
It does not pretend to generate media or lip-sync that other modules
have not actually produced.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VERSION = "1.0.0"


class StudioError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[ULTIMATE-STUDIO] {message}", flush=True)


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise StudioError(f"Dosya bulunamadı: {path}")

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise StudioError(
            f"JSON okunamadı ({path}): {exc}"
        ) from exc


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def require_tool(name: str) -> str:
    resolved = shutil.which(name)

    if not resolved:
        raise StudioError(
            f"Gerekli sistem aracı bulunamadı: {name}. "
            "İş akışında FFmpeg kurulumu yapılmalı."
        )

    return resolved


def run_json_command(command: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )

    except subprocess.CalledProcessError as exc:
        detail = (
            exc.stderr or exc.stdout or str(exc)
        )[-4000:]

        raise StudioError(
            f"Komut başarısız: {' '.join(command)}\n{detail}"
        ) from exc

    except subprocess.TimeoutExpired as exc:
        raise StudioError(
            f"Komut zaman aşımına uğradı: {' '.join(command)}"
        ) from exc

    try:
        return json.loads(result.stdout)

    except json.JSONDecodeError as exc:
        raise StudioError(
            "ffprobe geçerli JSON döndürmedi."
        ) from exc


def normalize_project(project: Any) -> dict[str, Any]:
    if not isinstance(project, dict):
        raise StudioError(
            "Film projesinin ana yapısı JSON nesnesi olmalı."
        )

    candidate = dict(project)

    for key in ("project", "film_project", "output"):
        nested = candidate.get(key)

        if isinstance(nested, dict) and (
            "characters" in nested or "scenes" in nested
        ):
            merged = dict(candidate)
            merged.update(nested)
            candidate = merged
            break

    if (
        "characters" not in candidate
        or "scenes" not in candidate
    ):
        raise StudioError(
            "Projede characters ve scenes alanları bulunamadı. "
            "Beklenen proje şeması mevcut üreticiyle uyumlu değil."
        )

    characters = candidate["characters"]
    scenes = candidate["scenes"]

    if not isinstance(characters, list):
        raise StudioError("characters alanı liste olmalı.")

    if not isinstance(scenes, list):
        raise StudioError("scenes alanı liste olmalı.")

    if len(characters) < 2:
        raise StudioError(
            f"En az iki karakter gerekli; bulunan: {len(characters)}."
        )

    if len(scenes) < 1:
        raise StudioError("Film projesinde hiç sahne yok.")

    ids: set[str] = set()

    for index, character in enumerate(characters, 1):
        if not isinstance(character, dict):
            raise StudioError(
                f"Karakter {index} nesne değil."
            )

        name = str(
            character.get("name") or ""
        ).strip()

        cid = str(
            character.get("id") or ""
        ).strip()

        if not name:
            raise StudioError(
                f"Karakter {index} isimsiz."
            )

        if cid:
            if cid in ids:
                raise StudioError(
                    f"Tekrarlanan karakter ID: {cid}"
                )

            ids.add(cid)

    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise StudioError(
                f"Sahne {index} nesne değil."
            )

        scene_id = str(
            scene.get("scene_id")
            or scene.get("id")
            or ""
        ).strip()

        if not scene_id:
            raise StudioError(
                f"Sahne {index} için scene_id/id eksik."
            )

        visual = (
            scene.get("image_prompt")
            or scene.get("visual_prompt")
            or scene.get("visual")
        )

        motion = (
            scene.get("motion_prompt")
            or scene.get("motion")
            or scene.get("action")
        )

        if not str(visual or "").strip():
            raise StudioError(
                f"{scene_id}: görsel üretim açıklaması eksik."
            )

        if not str(motion or "").strip():
            raise StudioError(
                f"{scene_id}: hareket açıklaması eksik."
            )

        dialogue = (
            scene.get("dialogue_turns")
            or scene.get("dialogue")
            or []
        )

        narration = str(
            scene.get("narration") or ""
        ).strip()

        if not narration and not dialogue:
            raise StudioError(
                f"{scene_id}: anlatım veya diyalog bulunmuyor."
            )

    return candidate


def preflight(args: argparse.Namespace) -> int:
    project = normalize_project(
        read_json(Path(args.project))
    )

    film = (
        project.get("film")
        if isinstance(project.get("film"), dict)
        else {}
    )

    title = (
        project.get("title")
        or film.get("title")
        or project.get("name")
        or "Untitled"
    )

    log(f"Proje ön kontrolü başarılı: {title}")

    log(
        f"Karakter: {len(project['characters'])} | "
        f"Sahne: {len(project['scenes'])}"
    )

    return 0


def parse_rate(value: str | None) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None

    if "/" in value:
        left, right = value.split("/", 1)
        denominator = float(right)

        if denominator == 0:
            return None

        return float(left) / denominator

    return float(value)


def final_check(args: argparse.Namespace) -> int:
    video = Path(args.video)
    report_path = Path(args.report)

    subtitle = (
        Path(args.subtitles)
        if args.subtitles
        else None
    )

    checks: dict[str, Any] = {
        "version": VERSION,
        "checked_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "video": str(video),
        "status": "failed",
        "errors": [],
        "warnings": [],
        "media": {},
    }

    try:
        require_tool("ffprobe")
        require_tool("ffmpeg")

        if (
            not video.is_file()
            or video.stat().st_size < 1024
        ):
            raise StudioError(
                f"Final MP4 yok veya dosya boş/çok küçük: {video}"
            )

        probe = run_json_command([
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "format=duration,size:"
                "stream=index,codec_type,codec_name,"
                "width,height,avg_frame_rate,duration,"
                "sample_rate,channels"
            ),
            "-of",
            "json",
            str(video),
        ])

        streams = probe.get("streams") or []

        video_streams = [
            stream
            for stream in streams
            if stream.get("codec_type") == "video"
        ]

        audio_streams = [
            stream
            for stream in streams
            if stream.get("codec_type") == "audio"
        ]

        if not video_streams:
            raise StudioError(
                "Final MP4 içinde video akışı bulunamadı."
            )

        if not audio_streams:
            raise StudioError(
                "Final MP4 sessiz: içinde ses akışı yok. "
                "Üretim başarılı kabul edilmeyecek."
            )

        vs = video_streams[0]
        audio = audio_streams[0]

        fmt = probe.get("format") or {}

        duration = float(
            fmt.get("duration") or 0
        )

        if (
            not math.isfinite(duration)
            or duration <= 0
        ):
            raise StudioError(
                "Final MP4 süresi geçersiz."
            )

        width = int(vs.get("width") or 0)
        height = int(vs.get("height") or 0)

        if width < 640 or height < 360:
            raise StudioError(
                f"Video çözünürlüğü beklenenden düşük: "
                f"{width}x{height}"
            )

        fps = parse_rate(
            vs.get("avg_frame_rate")
        )

        if fps is None or fps < 12:
            raise StudioError(
                f"Video FPS değeri geçersiz/düşük: {fps}"
            )

        audio_duration = float(
            audio.get("duration") or duration
        )

        if abs(audio_duration - duration) > max(
            1.5,
            duration * 0.05
        ):
            checks["warnings"].append(
                "Ses ve görüntü süreleri arasında fark var: "
                f"video={duration:.2f}s, "
                f"audio={audio_duration:.2f}s"
            )

        volume = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-i",
                str(video),
                "-vn",
                "-af",
                "volumedetect",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )

        volume_text = (
            volume.stderr or ""
        ) + (
            volume.stdout or ""
        )

        mean_db = None

        for line in volume_text.splitlines():
            if "mean_volume:" in line:
                raw = (
                    line.split(
                        "mean_volume:", 1
                    )[1]
                    .strip()
                    .split()[0]
                )

                try:
                    mean_db = float(raw)

                except ValueError:
                    if raw == "-inf":
                        mean_db = float("-inf")

                break

        if mean_db is None:
            checks["warnings"].append(
                "Ses ortalama seviyesi ölçülemedi; "
                "ses akışı varlığı doğrulandı."
            )

        elif (
            not math.isfinite(mean_db)
            or mean_db <= -60
        ):
            raise StudioError(
                "Ses akışı var ancak pratikte sessiz görünüyor "
                f"(mean_volume={mean_db} dB)."
            )

        if subtitle:
            if (
                not subtitle.is_file()
                or subtitle.stat().st_size == 0
            ):
                raise StudioError(
                    "Altyazı dosyası bulunamadı veya boş: "
                    f"{subtitle}"
                )

            subtitle_text = subtitle.read_text(
                encoding="utf-8-sig"
            ).strip()

            if "-->" not in subtitle_text:
                raise StudioError(
                    "SRT altyazı zaman kodları geçersiz."
                )

            checks["media"]["subtitle"] = str(
                subtitle
            )

        checks["media"].update({
            "file_size_bytes": video.stat().st_size,
            "duration_seconds": round(duration, 3),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "video_codec": vs.get("codec_name"),
            "audio_codec": audio.get("codec_name"),
            "audio_channels": audio.get("channels"),
            "audio_sample_rate": audio.get("sample_rate"),
            "audio_mean_volume_db": (
                round(mean_db, 2)
                if (
                    mean_db is not None
                    and math.isfinite(mean_db)
                )
                else str(mean_db)
            ),
        })

        checks["status"] = "success"

        log(
            f"Final kontrolü başarılı: {duration:.1f}s, "
            f"{width}x{height}, {fps:.2f} FPS, "
            f"ses={audio.get('codec_name')}."
        )

        for warning in checks["warnings"]:
            log("UYARI: " + warning)

    except Exception as exc:
        checks["errors"].append(
            f"{type(exc).__name__}: {exc}"
        )

        log(
            "KALİTE KONTROLÜ BAŞARISIZ: "
            + str(exc)
        )

    write_json(report_path, checks)

    log(
        f"Kalite raporu: {report_path}"
    )

    if checks["status"] != "success":
        return 1

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cihan Film Studio - proje ön kontrolü "
            "ve final MP4 doğrulaması"
        )
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    p_pre = sub.add_parser(
        "preflight",
        help=(
            "Wan üretiminden önce film projesinin "
            "yapısını doğrula"
        )
    )

    p_pre.add_argument(
        "--project",
        required=True
    )

    p_final = sub.add_parser(
        "final-check",
        help=(
            "Final MP4 içinde gerçek video/ses "
            "ve altyazıyı doğrula"
        )
    )

    p_final.add_argument(
        "--video",
        required=True
    )

    p_final.add_argument(
        "--report",
        default="output/ultimate_quality_report.json"
    )

    p_final.add_argument(
        "--subtitles",
        default=""
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.command == "preflight":
        return preflight(args)

    if args.command == "final-check":
        return final_check(args)

    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except StudioError as exc:
        log(f"HATA: {exc}")
        raise SystemExit(1)

    except KeyboardInterrupt:
        log("İşlem kullanıcı tarafından durduruldu.")
        raise SystemExit(130)
