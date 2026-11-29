
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CIHAN ULTIMATE FILM STUDIO
Project preflight + final MP4 quality verification.

This module:
- Uses the repository's canonical film_project validator.
- Enforces character, scene and dialogue continuity rules.
- Checks audio and subtitle configuration.
- Checks the rendered MP4 for video, audio, duration and quality.
- Produces a machine-readable quality report.

It does not claim to generate missing media or perform lip-sync inference.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VERSION = "2.0.0"

MIN_CHARACTERS = 2
MAX_CHARACTERS = 8

MIN_SCENES = 8
MAX_SCENES = 15

MIN_WIDTH = 640
MIN_HEIGHT = 360
MIN_FPS = 12.0

MIN_AUDIO_DB = -60.0

SRT_TIME_PATTERN = re.compile(
    r"^\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+"
    r"\d{2}:\d{2}:\d{2},\d{3}$"
)


class StudioError(RuntimeError):
    """Raised when a production requirement is not satisfied."""


def log(message: str) -> None:
    print(
        f"[ULTIMATE-STUDIO] {message}",
        flush=True,
    )


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise StudioError(
            f"Dosya bulunamadı: {path}"
        )

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    except Exception as exc:
        raise StudioError(
            f"JSON okunamadı: {path}: {exc}"
        ) from exc


def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def require_tool(name: str) -> str:
    executable = shutil.which(name)

    if not executable:
        raise StudioError(
            f"Gerekli sistem aracı bulunamadı: {name}"
        )

    return executable


def run_command(
    command: list[str],
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )

    except subprocess.CalledProcessError as exc:
        detail = (
            exc.stderr
            or exc.stdout
            or str(exc)
        )[-5000:]

        raise StudioError(
            f"Komut başarısız: {' '.join(command)}\n"
            f"{detail}"
        ) from exc

    except subprocess.TimeoutExpired as exc:
        raise StudioError(
            f"Komut zaman aşımına uğradı: "
            f"{' '.join(command)}"
        ) from exc


def run_json_command(
    command: list[str],
) -> dict[str, Any]:
    result = run_command(
        command,
        timeout=120,
    )

    try:
        return json.loads(result.stdout)

    except json.JSONDecodeError as exc:
        raise StudioError(
            "ffprobe geçerli JSON döndürmedi."
        ) from exc


def text_value(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip()


def validate_dialogue(
    scene: dict[str, Any],
    scene_id: str,
    character_ids: set[str],
) -> int:
    turns = scene.get("dialogue_turns")

    if turns is None:
        turns = []

    if not isinstance(turns, list):
        raise StudioError(
            f"{scene_id}: dialogue_turns liste olmalı."
        )

    count = 0

    for index, turn in enumerate(turns, 1):
        if not isinstance(turn, dict):
            raise StudioError(
                f"{scene_id}: {index}. diyalog nesne değil."
            )

        speaker = text_value(
            turn.get("speaker")
        )

        dialogue_text = text_value(
            turn.get("text")
        )

        if not speaker:
            raise StudioError(
                f"{scene_id}: {index}. diyalogda konuşmacı eksik."
            )

        if speaker not in character_ids:
            raise StudioError(
                f"{scene_id}: bilinmeyen konuşmacı ID: {speaker}"
            )

        if not dialogue_text:
            raise StudioError(
                f"{scene_id}: boş diyalog metni."
            )

        listeners = turn.get("listener_ids") or []

        if not isinstance(listeners, list):
            raise StudioError(
                f"{scene_id}: listener_ids liste olmalı."
            )

        for listener in listeners:
            listener_id = text_value(listener)

            if listener_id not in character_ids:
                raise StudioError(
                    f"{scene_id}: bilinmeyen dinleyici ID: "
                    f"{listener_id}"
                )

        count += 1

    return count


def validate_project_structure(
    project: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(project, dict):
        raise StudioError(
            "Film projesi JSON nesnesi olmalı."
        )

    film = project.get("film")

    if not isinstance(film, dict):
        raise StudioError(
            "Canonical proje şemasında film nesnesi bulunamadı."
        )

    title = text_value(
        film.get("title")
    )

    if not title:
        raise StudioError(
            "Film başlığı boş."
        )

    characters = project.get("characters")
    scenes = project.get("scenes")

    if not isinstance(characters, list):
        raise StudioError(
            "characters alanı liste olmalı."
        )

    if not isinstance(scenes, list):
        raise StudioError(
            "scenes alanı liste olmalı."
        )

    if not MIN_CHARACTERS <= len(characters) <= MAX_CHARACTERS:
        raise StudioError(
            f"Karakter sayısı {MIN_CHARACTERS}-{MAX_CHARACTERS} "
            f"aralığında olmalı. Bulunan: {len(characters)}"
        )

    if not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        raise StudioError(
            f"Sahne sayısı {MIN_SCENES}-{MAX_SCENES} "
            f"aralığında olmalı. Bulunan: {len(scenes)}"
        )

    character_ids: set[str] = set()
    character_names: set[str] = set()

    for index, character in enumerate(characters, 1):
        if not isinstance(character, dict):
            raise StudioError(
                f"{index}. karakter nesne değil."
            )

        character_id = text_value(
            character.get("id")
        )

        name = text_value(
            character.get("name")
        )

        if not character_id or not name:
            raise StudioError(
                f"{index}. karakter için ID ve isim gerekli."
            )

        if character_id in character_ids:
            raise StudioError(
                f"Tekrarlanan karakter ID: {character_id}"
            )

        if name.casefold() in character_names:
            raise StudioError(
                f"Tekrarlanan karakter adı: {name}"
            )

        character_ids.add(character_id)
        character_names.add(name.casefold())

        description = (
            character.get("description")
            or character.get("visual_description")
            or character.get("appearance")
        )

        if not text_value(description):
            raise StudioError(
                f"{name}: karakter görünüm açıklaması eksik."
            )

    scene_ids: set[str] = set()
    dialogue_count = 0

    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise StudioError(
                f"{index}. sahne nesne değil."
            )

        scene_id = text_value(
            scene.get("scene_id")
        )

        if not scene_id:
            raise StudioError(
                f"{index}. sahnenin scene_id alanı eksik."
            )

        if scene_id in scene_ids:
            raise StudioError(
                f"Tekrarlanan sahne ID: {scene_id}"
            )

        scene_ids.add(scene_id)

        for field in (
            "image_prompt",
            "motion_prompt",
            "sound",
        ):
            if not text_value(scene.get(field)):
                raise StudioError(
                    f"{scene_id}: {field} alanı boş."
                )

        narration = text_value(
            scene.get("narration")
        )

        turns = scene.get("dialogue_turns") or []

        if not narration and not turns:
            raise StudioError(
                f"{scene_id}: anlatım veya diyalog gerekli."
            )

        dialogue_count += validate_dialogue(
            scene,
            scene_id,
            character_ids,
        )

    if dialogue_count < 1:
        raise StudioError(
            "Filmde hiç karakter diyaloğu bulunamadı."
        )

    audio = project.get("audio")

    if not isinstance(audio, dict):
        raise StudioError(
            "Audio ayarları bulunamadı."
        )

    if audio.get("enabled") is not True:
        raise StudioError(
            "Ses sistemi devre dışı."
        )

    if audio.get("narration_enabled") is not True:
        raise StudioError(
            "Anlatım sistemi devre dışı."
        )

    subtitles = audio.get("subtitles")

    if not isinstance(subtitles, dict):
        raise StudioError(
            "Altyazı ayarları bulunamadı."
        )

    if subtitles.get("enabled") is not True:
        raise StudioError(
            "Altyazı sistemi devre dışı."
        )

    duration = film.get(
        "target_duration_seconds"
    )

    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or duration < 15
        or duration > 180
    ):
        raise StudioError(
            "Hedef film süresi 15-180 saniye arasında "
            "geçerli bir tam sayı olmalı."
        )

    return {
        "title": title,
        "character_count": len(characters),
        "scene_count": len(scenes),
        "dialogue_turn_count": dialogue_count,
        "target_duration_seconds": duration,
        "audio_enabled": True,
        "subtitles_enabled": True,
    }


def validate_with_repository_schema(
    project: dict[str, Any],
) -> dict[str, Any]:
    try:
        from film_project import validate_film_project

    except ImportError as exc:
        raise StudioError(
            "film_project.py içindeki canonical doğrulayıcı "
            "yüklenemedi. Ön kontrol güvenli biçimde durduruldu."
        ) from exc

    report = validate_film_project(project)

    if not isinstance(report, dict):
        raise StudioError(
            "Canonical doğrulayıcı geçersiz sonuç döndürdü."
        )

    if report.get("valid") is not True:
        errors = report.get("errors") or []

        detail = "; ".join(
            str(item) for item in errors
        )

        raise StudioError(
            "Canonical proje doğrulaması başarısız: "
            + (detail or "Bilinmeyen şema hatası.")
        )

    return report


def preflight(args: argparse.Namespace) -> int:
    project = read_json(
        Path(args.project)
    )

    canonical_report = validate_with_repository_schema(
        project
    )

    structural_report = validate_project_structure(
        project
    )

    log(
        f"Proje: {structural_report['title']}"
    )

    log(
        f"Karakter: {structural_report['character_count']}"
    )

    log(
        f"Sahne: {structural_report['scene_count']}"
    )

    log(
        f"Diyalog: {structural_report['dialogue_turn_count']}"
    )

    log(
        f"Hedef süre: "
        f"{structural_report['target_duration_seconds']} saniye"
    )

    log(
        "Canonical film_project doğrulaması başarılı."
    )

    log(
        "Karakter, sahne, diyalog, ses ve altyazı kontrolleri başarılı."
    )

    if args.report:
        write_json(
            Path(args.report),
            {
                "version": VERSION,
                "status": "success",
                "checked_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "project": structural_report,
                "canonical_validation": canonical_report,
            },
        )

    return 0


def parse_rate(
    value: str | None,
) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None

    if "/" in value:
        left, right = value.split("/", 1)

        denominator = float(right)

        if denominator == 0:
            return None

        return float(left) / denominator

    return float(value)


def parse_srt(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise StudioError(
            f"Altyazı dosyası bulunamadı: {path}"
        )

    content = path.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not content:
        raise StudioError(
            "Altyazı dosyası boş."
        )

    blocks = re.split(
        r"\n\s*\n",
        content,
    )

    valid_cues = 0

    for block in blocks:
        lines = [
            line.strip()
            for line in block.splitlines()
            if line.strip()
        ]

        if len(lines) < 3:
            continue

        time_line = lines[1]

        if not SRT_TIME_PATTERN.match(time_line):
            continue

        start, end = time_line.split("-->")

        if srt_timestamp_ms(end.strip()) <= srt_timestamp_ms(
            start.strip()
        ):
            raise StudioError(
                "Altyazıda bitiş zamanı başlangıçtan önce."
            )

        valid_cues += 1

    if valid_cues == 0:
        raise StudioError(
            "Geçerli SRT altyazı zaman aralığı bulunamadı."
        )

    return {
        "cue_count": valid_cues,
        "file_size_bytes": path.stat().st_size,
    }


def srt_timestamp_ms(value: str) -> int:
    hours, minutes, remainder = value.split(":")

    seconds, milliseconds = remainder.split(",")

    return (
        int(hours) * 3600000
        + int(minutes) * 60000
        + int(seconds) * 1000
        + int(milliseconds)
    )


def inspect_audio_volume(
    video: Path,
) -> float | None:
    result = subprocess.run(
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
        timeout=180,
    )

    output = (
        result.stderr or ""
    ) + (
        result.stdout or ""
    )

    for line in output.splitlines():
        if "mean_volume:" not in line:
            continue

        raw = (
            line.split("mean_volume:", 1)[1]
            .strip()
            .split()[0]
        )

        try:
            return float(raw)

        except ValueError:
            if raw == "-inf":
                return float("-inf")

            return None

    return None


def final_check(
    args: argparse.Namespace,
) -> int:
    video = Path(args.video)

    report_path = Path(
        args.report
    )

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
                f"Final MP4 bulunamadı veya dosya çok küçük: {video}"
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
                "MP4 içinde video akışı bulunamadı."
            )

        if not audio_streams:
            raise StudioError(
                "Final MP4 sessiz: ses akışı bulunamadı."
            )

        video_stream = video_streams[0]
        audio_stream = audio_streams[0]

        fmt = probe.get("format") or {}

        duration = float(
            fmt.get("duration") or 0
        )

        if (
            not math.isfinite(duration)
            or duration <= 0
        ):
            raise StudioError(
                "Video süresi geçersiz."
            )

        width = int(
            video_stream.get("width") or 0
        )

        height = int(
            video_stream.get("height") or 0
        )

        if width < MIN_WIDTH or height < MIN_HEIGHT:
            raise StudioError(
                f"Çözünürlük yetersiz: {width}x{height}"
            )

        fps = parse_rate(
            video_stream.get("avg_frame_rate")
        )

        if fps is None or fps < MIN_FPS:
            raise StudioError(
                f"FPS değeri yetersiz veya geçersiz: {fps}"
            )

        audio_duration = float(
            audio_stream.get("duration") or duration
        )

        if abs(audio_duration - duration) > max(
            1.5,
            duration * 0.05,
        ):
            checks["warnings"].append(
                "Ses ve görüntü süreleri arasında fark var."
            )

        mean_db = inspect_audio_volume(
            video
        )

        if mean_db is None:
            raise StudioError(
                "Ses seviyesi ölçülemedi."
            )

        if (
            not math.isfinite(mean_db)
            or mean_db <= MIN_AUDIO_DB
        ):
            raise StudioError(
                "Ses akışı var ancak ses seviyesi sessiz "
                f"veya çok düşük: {mean_db} dB"
            )

        subtitle_report = None

        if subtitle:
            subtitle_report = parse_srt(
                subtitle
            )

            checks["media"]["subtitle"] = (
                str(subtitle)
            )

        if args.project:
            project = read_json(
                Path(args.project)
            )

            film = project.get("film") or {}

            target = film.get(
                "target_duration_seconds"
            )

            if isinstance(target, int) and target > 0:
                difference = abs(
                    duration - target
                )

                tolerance = max(
                    5.0,
                    target * 0.15,
                )

                if difference > tolerance:
                    checks["warnings"].append(
                        "Gerçek video süresi hedef süreden "
                        f"belirgin farklı: hedef={target}s, "
                        f"gerçek={duration:.2f}s"
                    )

        checks["media"].update({
            "file_size_bytes": video.stat().st_size,
            "duration_seconds": round(duration, 3),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "video_codec": video_stream.get("codec_name"),
            "audio_codec": audio_stream.get("codec_name"),
            "audio_channels": audio_stream.get("channels"),
            "audio_sample_rate": audio_stream.get("sample_rate"),
            "audio_mean_volume_db": round(mean_db, 2),
            "subtitle_report": subtitle_report,
        })

        checks["status"] = "success"

        log(
            f"Final MP4 doğrulandı: "
            f"{duration:.1f}s | "
            f"{width}x{height} | "
            f"{fps:.2f} FPS"
        )

        log(
            f"Ses seviyesi: {mean_db:.2f} dB"
        )

        if subtitle_report:
            log(
                "Altyazı zaman blokları: "
                f"{subtitle_report['cue_count']}"
            )

        for warning in checks["warnings"]:
            log(
                "UYARI: " + warning
            )

    except Exception as exc:
        checks["errors"].append(
            f"{type(exc).__name__}: {exc}"
        )

        log(
            "KALİTE KONTROLÜ BAŞARISIZ: "
            + str(exc)
        )

    write_json(
        report_path,
        checks,
    )

    log(
        f"Kalite raporu yazıldı: {report_path}"
    )

    return (
        0
        if checks["status"] == "success"
        else 1
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cihan Ultimate Film Studio "
            "project and MP4 quality controller"
        )
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    pre = sub.add_parser(
        "preflight",
        help="Film projesini üretim öncesinde doğrula.",
    )

    pre.add_argument(
        "--project",
        required=True,
    )

    pre.add_argument(
        "--report",
        default="output/ultimate_preflight_report.json",
    )

    final = sub.add_parser(
        "final-check",
        help="Final MP4, ses ve altyazıyı doğrula.",
    )

    final.add_argument(
        "--video",
        required=True,
    )

    final.add_argument(
        "--report",
        default="output/ultimate_quality_report.json",
    )

    final.add_argument(
        "--subtitles",
        default="",
    )

    final.add_argument(
        "--project",
        default="",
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
        raise SystemExit(
            main()
        )

    except StudioError as exc:
        log(
            f"HATA: {exc}"
        )

        raise SystemExit(1)

    except KeyboardInterrupt:
        log(
            "İşlem kullanıcı tarafından durduruldu."
        )

        raise SystemExit(130)
