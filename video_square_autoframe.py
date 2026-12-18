#!/usr/bin/env python3
"""
video_square_autoframe.py
-------------------------
Outil de recadrage automatique 1:1 (carré) optimisé pour les extraits de films
et vidéos paysage (W >= H), avec :
  - suppression automatique des bandes noires cinéma (cropdetect) ;
  - sélection interactive du répertoire (1, 2, ...), de [t1, t2] en minutes ou
    MM:SS, et de la piste audio (fr, en, ru, de...) ;
  - mode batch (enchaîner plusieurs extraits du même film) ;
  - détection de plans en 3 signaux (AdaptiveDetector + HSV rapide 320px + visages + fondus) ;
  - détection/suivi de visages (MediaPipe FaceLandmarker avec repli automatique
    OpenCV si MediaPipe est indisponible sur Python 3.13/3.14) ;
  - coupes virtuelles franches sur changement de locuteur distant + suivi fluide
    sur les déplacements, coordonnées paires yuv420p, cache de l'auto-test sendcmd.

Usage :
  python3 -u video_square_autoframe.py VIDEO [DOSSIER] [--t1 T1] [--t2 T2] [--audio-lang LANG] [--no-cropdetect] [--debug]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

# ==============================================================================
# BLOC CONFIG — Constantes globales de réglage (toutes modifiables ici)
# ==============================================================================
ANALYSIS_FPS = 12            # Fréquence d'échantillonnage (images/s) pour l'analyse des visages (rapide & fluide)
ANALYSIS_WIDTH = 1280        # Largeur maximale (px) pour la détection de visages
HIST_WIDTH = 320             # Largeur (px) pour le calcul rapide des histogrammes HSV (16x plus rapide)
MIN_SHOT_S = 0.5             # Durée minimale d'un plan (s) ; en dessous, fusion avec un voisin
HIST_BINS = (8, 8, 8)        # Nombre de classes (H, S, V) pour les histogrammes couleur 3D
HIST_WIN = 3                 # Taille de fenêtre (en images) de part et d'autre d'une coupure candidate
HIST_GAP = 2                 # Écart (en images) ignoré autour de la coupure pour filtrer flashs/glitchs
D_FAR_CUT = 0.30             # Seuil fort de distance de Bhattacharyya validant directement une coupure
D_FAR_WEAK = 0.15            # Seuil faible validant une coupure uniquement s'il y a changement de visages
DISSOLVE_WIN = 12            # Demi-fenêtre (en images) pour la détection des fondus enchaînés
DISSOLVE_D = 0.40            # Seuil de distance de Bhattacharyya pour valider un fondu enchaîné
QUALIFY_PRESENCE = 0.10      # Taux de présence minimal d'une piste visage dans le plan pour être retenue
QUALIFY_MIN_FACE_H = 0.035    # Hauteur médiane minimale du visage (fraction de H actif) pour être retenu
BOX_EXPAND_W = 1.8           # Facteur d'élargissement horizontal de la boîte visage -> boîte personne
FIT_RATIO = 0.85             # Ratio maximal de S occupé par l'union des personnes pour rester en mode fixe
SPEECH_WIN_S = 0.45          # Fenêtre glissante (s) pour le calcul de l'activité labiale (écart-type)
VAD_MARGIN_DB = 6            # Marge (dB) au-dessus du plancher de bruit (10e percentile) pour détecter la parole
DWELL_S = 0.40               # Durée minimale (s) de dominance d'un challenger (adaptée aux dialogues rapides)
SWITCH_RATIO = 1.40          # Ratio minimal d'activité labiale challenger / locuteur actif pour basculer
VIRTUAL_CUT_RATIO = 999.0     # Écart minimal (fraction de S) déclenchant une coupe virtuelle franche entre locuteurs
DEADZONE = 0.04              # Zone morte horizontale (fraction de S) évitant les micro-mouvements de caméra
SMOOTH_SIGMA_S = 0.18        # Écart-type (s) du lissage gaussien zéro-phase de la trajectoire
MAX_PAN = 3.5                # Vitesse maximale de panoramique horizontal (en multiples de S par seconde)
LOST_HOLD_S = 2.0            # Durée (s) de maintien de la dernière position si le locuteur est perdu
SNAP_MAX_TRIM_S = 1.5        # Coupe un début/fin de plan parasite s'il dure <= 1.5 s
SNAP_MAX_EXTEND_S = 4.0      # Prolonge jusqu'à 4.0 s max pour débuter/terminer proprement le plan en cours
CRF = 18                     # Facteur de qualité constante x264 (plus bas = meilleure qualité)
PRESET = "medium"            # Préréglage d'encodage x264 (compromis vitesse / compression)
AUDIO_BITRATE = "192k"       # Débit audio AAC de sortie

# ==============================================================================
# CONSTANTES INTERNES & CODES DE RETOUR
# ==============================================================================
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_FILENAME = "face_landmarker.task"
MODEL_MIN_BYTES = 1_000_000
SENDCMD_CACHE_FILE = ".autoframe_sendcmd_cache.json"

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_INVALID_DIR = 2
EXIT_MISSING_FFMPEG = 3
EXIT_PORTRAIT_VIDEO = 4
EXIT_VALIDATION_FAILED = 5

IGNORED_DIRS = {"__pycache__", "venv", ".venv", "env", ".env", "node_modules"}

LANG_ALIASES: dict[str, set[str]] = {
    "fr": {"fr", "fra", "fre", "french", "francais", "français"},
    "en": {"en", "eng", "english", "anglais"},
    "ru": {"ru", "rus", "russian", "russe"},
    "de": {"de", "deu", "ger", "german", "allemand"},
    "es": {"es", "spa", "spanish", "espagnol"},
    "it": {"it", "ita", "italian", "italien"},
}


# ==============================================================================
# STRUCTURES DE DONNÉES
# ==============================================================================
@dataclass
class AudioTrackInfo:
    audio_index: int
    stream_index: int
    language: str
    title: str
    codec: str
    channels: int
    is_default: bool


@dataclass
class ActiveCropBox:
    """Zone d'image utile après suppression éventuelle des bandes noires."""

    x: int
    y: int
    w: int
    h: int


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    square_size: int
    fps_str: str
    fps: float
    rotation: int
    source_duration: float
    total_frames: int
    audio_tracks: list[AudioTrackInfo]
    selected_audio: AudioTrackInfo | None = None
    t1: float = 0.0
    t2: float = 0.0
    active_box: ActiveCropBox | None = None

    @property
    def has_audio(self) -> bool:
        return self.selected_audio is not None

    @property
    def clip_duration(self) -> float:
        return max(0.0, self.t2 - self.t1)

    @property
    def crop_y(self) -> int:
        return self.active_box.y if self.active_box is not None else 0

    @property
    def crop_x_min(self) -> int:
        return self.active_box.x if self.active_box is not None else 0

    @property
    def crop_x_max(self) -> int:
        if self.active_box is not None:
            return max(self.active_box.x, self.active_box.x + self.active_box.w - self.square_size)
        return max(0, self.width - self.square_size)


@dataclass
class FaceObservation:
    sample_idx: int
    frame_idx: int
    time_s: float
    x1: float
    y1: float
    x2: float
    y2: float
    mouth_ratio: float
    frontality: float = 1.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class FaceTrack:
    track_id: int
    observations: list[FaceObservation] = field(default_factory=list)
    qualified: bool = False
    presence_ratio: float = 0.0
    median_height: float = 0.0
    median_area: float = 0.0
    median_cx: float = 0.0
    median_frontality: float = 1.0
    obs_by_sample: dict[int, FaceObservation] = field(default_factory=dict)

    def add(self, obs: FaceObservation) -> None:
        self.observations.append(obs)
        self.obs_by_sample[obs.sample_idx] = obs

    @property
    def last_time(self) -> float:
        return self.observations[-1].time_s

    @property
    def last_bbox(self) -> tuple[float, float, float, float]:
        return self.observations[-1].bbox()


@dataclass
class ShotDecision:
    shot_index: int
    frame_start: int
    frame_end: int
    duration_s: float
    mode: str
    fixed_x: int | None
    retained_tracks: int
    total_tracks: int
    union_left: float | None
    union_right: float | None
    initial_speaker_id: int | None
    speaker_timeline: list[dict[str, Any]]
    x_per_frame: np.ndarray


# ==============================================================================
# UTILITAIRES DE JOURNALISATION, TEMPS & INTERACTION
# ==============================================================================
def log_info(msg: str) -> None:
    print(f"[autoframe] {msg}", file=sys.stderr, flush=True)


class SingleProgressBar:
    """Barre de progression unique sur 1 ligne, bridée à ~3 Hz pour une consommation minimale."""

    def __init__(self, width: int = 28, min_interval: float = 0.35) -> None:
        self.width = width
        self.min_interval = min_interval
        self._last_draw = 0.0
        self._last_pct = -1
        self._active = False

    def update(self, ratio: float, stage: str = "", force: bool = False) -> None:
        r = max(0.0, min(1.0, float(ratio)))
        pct = int(round(r * 100.0))
        now = time.monotonic()
        if not force and (now - self._last_draw) < self.min_interval and pct < 100:
            return
        if not force and pct == self._last_pct:
            return
        self._last_draw = now
        self._last_pct = pct
        self._active = True
        filled = int(round(self.width * r))
        bar = "█" * filled + "░" * (self.width - filled)
        suffix = f" ({stage})" if stage else ""
        sys.stderr.write(f"\r[autoframe] [{bar}] {pct:3d}%{suffix:<22}")
        sys.stderr.flush()

    def finish(self, final_msg: str) -> None:
        if self._active:
            sys.stderr.write("\r" + " " * 76 + "\r")
        print(f"[autoframe] {final_msg}", file=sys.stderr, flush=True)
        self._active = False


def log_warn(msg: str) -> None:
    print(f"[autoframe][ATTENTION] {msg}", file=sys.stderr, flush=True)


def log_error(msg: str) -> None:
    print(f"[autoframe][ERREUR] {msg}", file=sys.stderr, flush=True)


def make_even(val: float, lo: int, hi: int) -> int:
    """Arrondit au nombre pair le plus proche dans [lo, hi] (alignement chroma yuv420p)."""
    clamped = int(round(max(float(lo), min(float(hi), val))))
    even_val = clamped - (clamped % 2)
    if even_val < lo:
        even_val = lo + (lo % 2)
    if even_val > hi:
        even_val = hi - (hi % 2)
    return max(0, even_val)


def format_mmss(seconds: float) -> str:
    s_tot = max(0, int(round(seconds)))
    h, rem = divmod(s_tot, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def prompt_select_output_folder() -> str:
    """Scanne les répertoires existants et propose une liste numérotée (1, 2, ...)."""
    base_dir = Path(__file__).resolve().parent
    subdirs = sorted(
        [
            p.name
            for p in base_dir.iterdir()
            if p.is_dir()
            and not p.name.startswith(".")
            and p.name not in IGNORED_DIRS
        ],
        key=str.lower,
    )

    print("\nRépertoires de sortie disponibles :", file=sys.stderr, flush=True)
    for idx, name in enumerate(subdirs, start=1):
        print(f"  [{idx}] {name}", file=sys.stderr, flush=True)
    print("  [0] Créer un nouveau répertoire", file=sys.stderr, flush=True)

    while True:
        try:
            choice = input(
                "Choisissez le numéro du répertoire (ou saisissez un nom) : "
            ).strip()
        except EOFError:
            return ""

        if not choice:
            continue
        if choice == "0":
            try:
                return input("Nom du nouveau répertoire de sortie : ").strip()
            except EOFError:
                return ""
        if choice.isdigit():
            num = int(choice)
            if 1 <= num <= len(subdirs):
                return subdirs[num - 1]
            print(
                f"Numéro invalide '{choice}'. Entrez un nombre entre 0 et {len(subdirs)}, ou un nom de dossier.",
                file=sys.stderr,
                flush=True,
            )
            continue
        return choice


def parse_minutes_or_clock(raw: str) -> float:
    """
    Convertit une saisie en minutes décimales ('1.5' -> 90s) ou horloge ('01:30' -> 90s).
    """
    text = raw.strip().replace(",", ".")
    if not text:
        raise ValueError("Horodatage vide.")
    if ":" not in text:
        minutes = float(text)
        if not math.isfinite(minutes) or minutes < 0.0:
            raise ValueError(f"Temps en minutes négatif ou invalide : '{raw}'")
        return minutes * 60.0

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Format d'horodatage invalide : '{raw}'")
    nums = [float(p) for p in parts]
    if any(n < 0.0 or not math.isfinite(n) for n in nums):
        raise ValueError(f"Composante temporelle négative dans : '{raw}'")
    if len(nums) == 2:
        return nums[0] * 60.0 + nums[1]
    return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]


def prompt_time_interval_minutes(
    t1_arg: str | None,
    t2_arg: str | None,
    source_duration: float,
) -> tuple[float, float]:
    total_min = source_duration / 60.0 if source_duration > 0 else 0.0
    if t1_arg is None:
        try:
            raw_t1 = input(
                "Début (en minutes ex: 1.5, ou MM:SS ex: 01:30 ; Entrée = 0) : "
            ).strip()
        except EOFError:
            raw_t1 = ""
    else:
        raw_t1 = t1_arg.strip()

    if t2_arg is None:
        end_hint = f"{format_mmss(source_duration)} / {total_min:.2f} min" if source_duration > 0 else "fin"
        try:
            raw_t2 = input(
                f"Fin (en minutes ou MM:SS ; Entrée = {end_hint}) : "
            ).strip()
        except EOFError:
            raw_t2 = ""
    else:
        raw_t2 = t2_arg.strip()

    try:
        t1 = parse_minutes_or_clock(raw_t1) if raw_t1 else 0.0
        t2 = parse_minutes_or_clock(raw_t2) if raw_t2 else source_duration
    except ValueError as exc:
        log_error(str(exc))
        sys.exit(EXIT_RUNTIME_ERROR)

    if source_duration > 0.0:
        if t1 >= source_duration:
            log_error(
                f"Début ({format_mmss(t1)}) dépasse la durée totale ({format_mmss(source_duration)})."
            )
            sys.exit(EXIT_RUNTIME_ERROR)
        if t2 > source_duration:
            log_warn(f"Fin ({format_mmss(t2)}) ramenée à la fin de la vidéo ({format_mmss(source_duration)}).")
            t2 = source_duration

    if t2 <= t1:
        log_error(f"Intervalle invalide : fin ({format_mmss(t2)}) <= début ({format_mmss(t1)}).")
        sys.exit(EXIT_RUNTIME_ERROR)

    log_info(f"Intervalle retenu : {format_mmss(t1)} -> {format_mmss(t2)} (durée {t2 - t1:.1f}s)")
    return t1, t2


def select_audio_track(
    audio_tracks: list[AudioTrackInfo],
    audio_lang_arg: str | None,
) -> AudioTrackInfo | None:
    if not audio_tracks:
        return None
    if len(audio_tracks) == 1:
        return audio_tracks[0]

    def match_query(query: str) -> AudioTrackInfo | None:
        q = query.strip().lower()
        if not q:
            return None
        if q.isdigit():
            idx = int(q)
            for tr in audio_tracks:
                if tr.audio_index == idx:
                    return tr
            return None
        accepted_codes = {q}
        for canonical, aliases in LANG_ALIASES.items():
            if q == canonical or q in aliases:
                accepted_codes |= aliases
                break
        for tr in audio_tracks:
            lang_low = tr.language.lower()
            title_low = tr.title.lower()
            if lang_low in accepted_codes or any(
                code in title_low for code in accepted_codes if len(code) >= 2
            ):
                return tr
        return None

    if audio_lang_arg is not None:
        chosen = match_query(audio_lang_arg)
        if chosen is None:
            avail = ", ".join(f"{t.audio_index}:{t.language}" for t in audio_tracks)
            log_error(f"Piste audio introuvable pour '{audio_lang_arg}'. Disponibles : {avail}")
            sys.exit(EXIT_RUNTIME_ERROR)
        return chosen

    default_track = next((t for t in audio_tracks if t.is_default), audio_tracks[0])
    print("\nPlusieurs pistes audio détectées :", file=sys.stderr, flush=True)
    for tr in audio_tracks:
        def_mark = " [défaut]" if tr.is_default else ""
        title_str = f" — « {tr.title} »" if tr.title else ""
        print(
            f"  [{tr.audio_index}] langue={tr.language} ({tr.codec}, {tr.channels} ch){title_str}{def_mark}",
            file=sys.stderr,
            flush=True,
        )

    while True:
        try:
            choice = input(
                f"Choisissez la piste audio (index ou fr/ru/en/de, Entrée = [{default_track.audio_index}] {default_track.language}) : "
            ).strip()
        except EOFError:
            choice = ""
        if not choice:
            return default_track
        chosen = match_query(choice)
        if chosen is not None:
            return chosen
        print(
            f"Choix invalide '{choice}'. Entrez un index (0..{len(audio_tracks) - 1}) ou un code langue.",
            file=sys.stderr,
            flush=True,
        )


def validate_output_folder(dossier: str) -> tuple[Path, str]:
    cleaned = dossier.strip()
    if not cleaned:
        log_error("Le nom du dossier de sortie ne peut pas être vide.")
        sys.exit(EXIT_INVALID_DIR)
    if (
        ".." in cleaned
        or os.path.isabs(cleaned)
        or Path(cleaned).is_absolute()
        or cleaned.startswith("~")
    ):
        log_error(f"Nom de dossier invalide ('{dossier}') : chemins absolus et '..' interdits.")
        sys.exit(EXIT_INVALID_DIR)

    base_dir = Path(__file__).resolve().parent
    out_dir = (base_dir / cleaned).resolve()
    try:
        out_dir.relative_to(base_dir)
    except ValueError:
        log_error(f"Nom de dossier invalide ('{dossier}') : doit rester dans {base_dir}.")
        sys.exit(EXIT_INVALID_DIR)
    if out_dir == base_dir:
        log_error("Le nom du dossier de sortie ne peut pas désigner le répertoire courant seul.")
        sys.exit(EXIT_INVALID_DIR)

    return out_dir, Path(cleaned).name


def compute_next_output_paths(out_dir: Path, prefix: str) -> tuple[int, Path, Path, Path]:
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.mp4$")
    used_indices: set[int] = set()
    if out_dir.exists():
        for entry in out_dir.iterdir():
            if entry.is_file():
                m = pattern.match(entry.name)
                if m:
                    used_indices.add(int(m.group(1)))
    n = 1
    while n in used_indices:
        n += 1
    return (
        n,
        out_dir / f"{prefix}_{n}.mp4",
        out_dir / f"{prefix}_{n}.mp4.part",
        out_dir / f"{prefix}_{n}_report.json",
    )


def atomic_finalize(temp_part: Path, final_mp4: Path) -> None:
    if final_mp4.exists():
        temp_part.unlink(missing_ok=True)
        raise FileExistsError(f"Le fichier cible existe déjà : {final_mp4}")
    try:
        os.link(temp_part, final_mp4)
        temp_part.unlink()
    except OSError as exc:
        if isinstance(exc, FileExistsError) or final_mp4.exists():
            temp_part.unlink(missing_ok=True)
            raise FileExistsError(f"Le fichier cible existe déjà : {final_mp4}") from exc
        os.replace(temp_part, final_mp4)


# ==============================================================================
# DÉPENDANCES EXTERNES, FFPROBE RAPIDE & CROPDETECT
# ==============================================================================
def check_ffmpeg_tools() -> tuple[str, str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        log_error("'ffmpeg' et 'ffprobe' doivent être installés et présents dans le PATH.")
        sys.exit(EXIT_MISSING_FFMPEG)
    return ffmpeg_bin, ffprobe_bin


def _parse_fps(avg_rate: str | None, r_rate: str | None) -> tuple[str, float]:
    for candidate in (avg_rate, r_rate):
        if candidate and candidate != "0/0":
            try:
                frac = Fraction(candidate)
                if frac > 0:
                    return candidate, float(frac)
            except (ValueError, ZeroDivisionError):
                continue
    return "25/1", 25.0


def probe_video(video_path: Path, ffprobe_bin: str) -> VideoInfo:
    """Lecture instantanée (< 0.2 s) de l'en-tête vidéo/audio sans scanner les paquets MKV."""
    if not video_path.is_file():
        log_error(f"Fichier vidéo introuvable : {video_path}")
        sys.exit(EXIT_RUNTIME_ERROR)

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-analyzeduration",
        "2000000",
        "-probesize",
        "2000000",
        "-show_entries",
        "stream=index,codec_type,codec_name,channels,width,height,avg_frame_rate,r_frame_rate,duration:stream_disposition=default:stream_tags=rotate,language,title",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    except subprocess.TimeoutExpired:
        log_error("ffprobe a dépassé le délai de 15 s sur ce fichier.")
        sys.exit(EXIT_RUNTIME_ERROR)

    if proc.returncode != 0:
        log_error(f"Échec ffprobe : {proc.stderr.strip()}")
        sys.exit(EXIT_RUNTIME_ERROR)

    meta = json.loads(proc.stdout)
    streams = meta.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        log_error(f"Aucun flux vidéo dans '{video_path}'.")
        sys.exit(EXIT_RUNTIME_ERROR)

    v_stream = video_streams[0]
    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        log_error(f"Dimensions vidéo invalides ({width}x{height}).")
        sys.exit(EXIT_RUNTIME_ERROR)

    rotation = 0
    raw_rot = (v_stream.get("tags") or {}).get("rotate")
    if raw_rot is not None:
        try:
            rotation = int(round(float(raw_rot))) % 360
        except (ValueError, TypeError):
            rotation = 0

    if rotation in (90, 270):
        width, height = height, width

    if width < height:
        log_error(f"Vidéo portrait détectée ({width}x{height}). Largeur W >= H requise (code 4).")
        sys.exit(EXIT_PORTRAIT_VIDEO)

    fps_str, fps = _parse_fps(v_stream.get("avg_frame_rate"), v_stream.get("r_frame_rate"))
    duration = 0.0
    for dur_raw in ((meta.get("format") or {}).get("duration"), v_stream.get("duration")):
        if dur_raw is not None:
            try:
                val = float(dur_raw)
                if val > 0:
                    duration = val
                    break
            except (ValueError, TypeError):
                continue

    total_frames = max(1, int(round(duration * fps))) if duration > 0 else 1
    square_size = height - (height % 2)

    parsed_audio: list[AudioTrackInfo] = []
    for a_idx, a_stream in enumerate(audio_streams):
        tags = a_stream.get("tags") or {}
        disp = a_stream.get("disposition") or {}
        parsed_audio.append(
            AudioTrackInfo(
                audio_index=a_idx,
                stream_index=int(a_stream.get("index") or a_idx),
                language=str(tags.get("language") or tags.get("LANGUAGE") or "und").strip(),
                title=str(tags.get("title") or tags.get("TITLE") or "").strip(),
                codec=str(a_stream.get("codec_name") or "unknown"),
                channels=int(a_stream.get("channels") or 0),
                is_default=bool(disp.get("default", 0)),
            )
        )

    return VideoInfo(
        path=video_path,
        width=width,
        height=height,
        square_size=square_size,
        fps_str=fps_str,
        fps=fps,
        rotation=rotation,
        source_duration=duration,
        total_frames=total_frames,
        audio_tracks=parsed_audio,
        t1=0.0,
        t2=duration,
        active_box=ActiveCropBox(0, 0, width, height),
    )


def detect_letterbox_crop(clip_info: VideoInfo, ffmpeg_bin: str) -> ActiveCropBox:
    """
    Sonde rapidement l'extrait avec `ffmpeg -vf cropdetect` pour détecter les bandes
    noires cinéma (letterbox/pillarbox) et retourner la vraie zone d'image active.
    """
    sample_dur = min(clip_info.clip_duration if clip_info.clip_duration > 0 else 4.0, 5.0)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(clip_info.path),
        "-t",
        f"{sample_dur:.2f}",
        "-vf",
        "fps=2,cropdetect=limit=24:round=2:reset=0",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", proc.stderr)
    if not matches:
        return ActiveCropBox(0, 0, clip_info.width, clip_info.height)

    ws = [int(m[0]) for m in matches]
    hs = [int(m[1]) for m in matches]
    xs = [int(m[2]) for m in matches]
    ys = [int(m[3]) for m in matches]

    w_det = int(np.median(ws))
    h_det = int(np.median(hs))
    x_det = int(np.median(xs))
    y_det = int(np.median(ys))

    if w_det < int(0.5 * clip_info.width) or h_det < int(0.45 * clip_info.height):
        return ActiveCropBox(0, 0, clip_info.width, clip_info.height)
    if w_det < h_det:
        return ActiveCropBox(0, 0, clip_info.width, clip_info.height)

    w_det -= w_det % 2
    h_det -= h_det % 2
    x_det -= x_det % 2
    y_det -= y_det % 2
    return ActiveCropBox(x_det, y_det, w_det, h_det)


def _detect_cuts_in_window(
    source_info: VideoInfo,
    win_start: float,
    win_end: float,
    ffmpeg_bin: str,
) -> list[float]:
    """Détecte rapidement les coupures de plans (en secondes absolues) dans une petite fenêtre [win_start, win_end]."""
    win_dur = win_end - win_start
    if win_dur <= 0.25:
        return []

    pipe_w = min(source_info.width, HIST_WIDTH)
    pipe_w -= pipe_w % 2
    pipe_h = max(2, int(round(source_info.height * (pipe_w / float(source_info.width)))))
    pipe_h -= pipe_h % 2
    frame_bytes = pipe_w * pipe_h * 3

    cmd = [
        ffmpeg_bin, "-hide_banner", "-v", "error",
        "-ss", f"{win_start:.6f}", "-i", str(source_info.path),
        "-t", f"{win_dur:.6f}",
        "-vf", f"fps={source_info.fps_str},scale={pipe_w}:{pipe_h}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    hists_list: list[np.ndarray] = []
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frm = np.frombuffer(raw, dtype=np.uint8).reshape((pipe_h, pipe_w, 3))
            hists_list.append(compute_frame_hsv_hist(frm))
    finally:
        proc.stdout.close()
        proc.wait()

    n = len(hists_list)
    margin = HIST_GAP + HIST_WIN
    if n <= 2 * margin + 1:
        return []

    hists = np.stack(hists_list, axis=0)
    d_adj = np.array([0.0] + [bhattacharyya_distance(hists[i - 1], hists[i]) for i in range(1, n)], dtype=np.float32)

    cuts_s: list[float] = []
    for c in range(margin, n - margin):
        if d_adj[c] >= 0.22 and d_adj[c] >= d_adj[c - 1] and d_adj[c] > d_adj[c + 1]:
            hb = window_mean_hist(hists, c - HIST_GAP - HIST_WIN, c - HIST_GAP - 1)
            ha = window_mean_hist(hists, c + HIST_GAP, c + HIST_GAP + HIST_WIN - 1)
            if hb is not None and ha is not None and bhattacharyya_distance(hb, ha) >= 0.25:
                cuts_s.append(win_start + (c / source_info.fps))
    return cuts_s


def snap_interval_to_shots(source_info: VideoInfo, ffmpeg_bin: str) -> None:
    """
    Ajuste automatiquement [t1, t2] sur les frontières de plans réelles :
      - Début (t1) : si la fin du plan précédent dure <= SNAP_MAX_TRIM_S, la coupe ;
        sinon recule jusqu'au début du plan en cours (<= SNAP_MAX_EXTEND_S).
      - Fin (t2) : si le dernier plan dure <= SNAP_MAX_TRIM_S, le coupe ;
        sinon prolonge jusqu'à la fin du plan en cours (<= SNAP_MAX_EXTEND_S).
    """
    t1, t2 = source_info.t1, source_info.t2
    dur = source_info.source_duration
    is_full = t1 <= 1e-4 and (dur <= 0.0 or abs(t2 - dur) <= 1e-3)
    if is_full:
        return

    new_t1, new_t2 = t1, t2
    msg_start, msg_end = "inchangé", "inchangée"

    if t1 > 0.05:
        w1_lo = max(0.0, t1 - SNAP_MAX_EXTEND_S - 0.5)
        w1_hi = min(t2, t1 + SNAP_MAX_TRIM_S + 0.5)
        cuts_start = _detect_cuts_in_window(source_info, w1_lo, w1_hi, ffmpeg_bin)
        after_t1 = [c for c in cuts_start if (t1 + 0.04) < c <= (t1 + SNAP_MAX_TRIM_S)]
        before_t1 = [c for c in cuts_start if max(0.0, t1 - SNAP_MAX_EXTEND_S) <= c <= (t1 + 0.04)]
        if after_t1:
            new_t1 = after_t1[0]
            msg_start = f"{format_mmss(t1)} -> {format_mmss(new_t1)} (fin de plan précédent coupée)"
        elif before_t1:
            new_t1 = before_t1[-1]
            msg_start = f"{format_mmss(t1)} -> {format_mmss(new_t1)} (recalé au début du plan)"

    if dur <= 0.0 or t2 < dur - 0.05:
        w2_lo = max(new_t1, t2 - SNAP_MAX_TRIM_S - 0.5)
        w2_hi = min(dur if dur > 0.0 else (t2 + SNAP_MAX_EXTEND_S + 0.5), t2 + SNAP_MAX_EXTEND_S + 0.5)
        cuts_end = _detect_cuts_in_window(source_info, w2_lo, w2_hi, ffmpeg_bin)
        before_t2 = [c for c in cuts_end if (t2 - SNAP_MAX_TRIM_S) <= c < (t2 - 0.04)]
        after_t2 = [c for c in cuts_end if (t2 - 0.04) <= c <= (t2 + SNAP_MAX_EXTEND_S)]
        if before_t2:
            new_t2 = before_t2[-1]
            msg_end = f"{format_mmss(t2)} -> {format_mmss(new_t2)} (dernier plan très court coupé)"
        elif after_t2:
            new_t2 = after_t2[0]
            msg_end = f"{format_mmss(t2)} -> {format_mmss(new_t2)} (plan en cours terminé)"

    if (new_t2 - new_t1) >= MIN_SHOT_S and (abs(new_t1 - t1) > 0.04 or abs(new_t2 - t2) > 0.04):
        source_info.t1 = new_t1
        source_info.t2 = new_t2


def extract_clip_segment(
    source_info: VideoInfo,
    tmp_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
) -> VideoInfo:
    """Extrait [t1, t2] à fps constant avec uniquement la piste audio sélectionnée."""
    is_full = source_info.t1 <= 1e-4 and (
        source_info.source_duration <= 0.0
        or abs(source_info.t2 - source_info.source_duration) <= 1e-3
    )
    if is_full:
        return source_info

    clip_path = tmp_dir / "source_clip.mkv"
    clip_dur = source_info.clip_duration

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-v",
        "error",
        "-ss",
        f"{source_info.t1:.6f}",
        "-i",
        str(source_info.path),
        "-t",
        f"{clip_dur:.6f}",
        "-map",
        "0:v:0",
    ]
    if source_info.selected_audio is not None:
        cmd.extend(["-map", f"0:a:{source_info.selected_audio.audio_index}"])

    cmd.extend(["-vf", f"fps={source_info.fps_str}", "-c:v", "libx264", "-crf", "14", "-preset", "ultrafast", "-pix_fmt", "yuv420p"])
    if source_info.selected_audio is not None:
        cmd.extend(["-c:a", "pcm_s16le"])
    cmd.extend(["-y", str(clip_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not clip_path.is_file():
        log_error(f"Échec extraction [t1, t2] : {proc.stderr.strip()}")
        sys.exit(EXIT_RUNTIME_ERROR)

    clip_info = probe_video(clip_path, ffprobe_bin)
    if clip_info.audio_tracks:
        clip_info.selected_audio = clip_info.audio_tracks[0]
    clip_info.t1 = 0.0
    clip_info.t2 = clip_info.source_duration
    return clip_info


# ==============================================================================
# UTILITAIRES GÉOMÉTRIQUES & HISTOGRAMMES
# ==============================================================================
def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def compute_frame_hsv_hist(frame_bgr: np.ndarray) -> np.ndarray:
    """Histogramme HSV 3D calculé sur miniature 320 px (très rapide)."""
    h, w = frame_bgr.shape[:2]
    if w > HIST_WIDTH:
        scale = HIST_WIDTH / float(w)
        small = cv2.resize(frame_bgr, (HIST_WIDTH, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).astype(np.float32).ravel()
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def bhattacharyya_distance(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(np.maximum(0.0, hist_a) * np.maximum(0.0, hist_b))))
    return math.sqrt(max(0.0, 1.0 - min(1.0, max(0.0, bc))))


def window_mean_hist(hists: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray | None:
    lo = max(0, start_idx)
    hi = min(len(hists) - 1, end_idx)
    if lo > hi:
        return None
    mean_h = np.mean(hists[lo : hi + 1], axis=0)
    s = float(mean_h.sum())
    return (mean_h / s) if s > 0.0 else mean_h


# ==============================================================================
# DÉTECTEUR DE VISAGES (MEDIAPIPE + REPLI AUTOMATIQUE OPENCV POUR PYTHON 3.13/3.14)
# ==============================================================================
def ensure_face_landmarker_model() -> Path:
    model_path = Path(__file__).resolve().parent / MODEL_FILENAME
    if model_path.is_file() and model_path.stat().st_size >= MODEL_MIN_BYTES:
        return model_path

    log_info(f"Téléchargement du modèle MediaPipe ({MODEL_FILENAME})...")
    part_path = model_path.with_suffix(".task.part")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "video_square_autoframe/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        with open(part_path, "wb") as f_out:
            shutil.copyfileobj(resp, f_out)
    if part_path.stat().st_size < MODEL_MIN_BYTES:
        part_path.unlink(missing_ok=True)
        raise RuntimeError("Téléchargement du modèle MediaPipe incomplet.")
    os.replace(part_path, model_path)
    return model_path


class FaceDetectorWrapper:
    """
    Utilise MediaPipe FaceLandmarker en priorité. Si MediaPipe est indisponible
    (ex: Python 3.14), bascule automatiquement sur OpenCV Haar (face + profil)
    avec estimation d'activité labiale par variance de la zone bouche.
    """

    def __init__(self) -> None:
        self.backend = "opencv"
        self._mp = None
        self._landmarker = None
        self._haar_front = None
        self._haar_profile = None

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = ensure_face_landmarker_model()
            base_options = mp_python.BaseOptions(
                model_asset_path=str(model_path),
                delegate=mp_python.BaseOptions.Delegate.CPU,
            )
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=6,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._mp = mp
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self.backend = "mediapipe"
            log_info("Détecteur de visages actif : MediaPipe FaceLandmarker (CPU).")
        except Exception as exc:
            self._haar_front, self._haar_profile = self._load_opencv_haar()
            self.backend = "opencv"

    @staticmethod
    def _load_opencv_haar() -> tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
        front_name = "haarcascade_frontalface_default.xml"
        prof_name = "haarcascade_profileface.xml"
        candidates = [
            Path("/usr/share/opencv4/haarcascades"),
            Path("/usr/share/opencv/haarcascades"),
            Path("/usr/local/share/opencv4/haarcascades"),
            Path(__file__).resolve().parent / ".haarcascades",
        ]
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            candidates.insert(0, Path(cv2.data.haarcascades))

        haar_dir = next((d for d in candidates if (d / front_name).is_file()), None)
        if haar_dir is None:
            haar_dir = Path(__file__).resolve().parent / ".haarcascades"
            haar_dir.mkdir(parents=True, exist_ok=True)
            base_url = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
            for fname in (front_name, prof_name):
                dst = haar_dir / fname
                if not dst.is_file():
                    log_info(f"Téléchargement de {fname}...")
                    urllib.request.urlretrieve(base_url + fname, dst)

        return (
            cv2.CascadeClassifier(str(haar_dir / front_name)),
            cv2.CascadeClassifier(str(haar_dir / prof_name)),
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
        sample_idx: int = 0,
        frame_idx: int = 0,
        time_s: float = 0.0,
    ) -> list[FaceObservation]:
        h, w = frame_bgr.shape[:2]
        if w > ANALYSIS_WIDTH:
            scale = ANALYSIS_WIDTH / float(w)
            resized = cv2.resize(frame_bgr, (ANALYSIS_WIDTH, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr

        if self.backend == "mediapipe" and self._landmarker is not None and self._mp is not None:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            observations: list[FaceObservation] = []
            if not result.face_landmarks:
                return observations
            for face_lms in result.face_landmarks:
                xs = [lm.x * orig_w for lm in face_lms]
                ys = [lm.y * orig_h for lm in face_lms]
                x1, y1 = max(0.0, min(xs)), max(0.0, min(ys))
                x2, y2 = min(float(orig_w), max(xs)), min(float(orig_h), max(ys))
                frontality = 1.0
                if len(face_lms) > 454:
                    left_x = face_lms[234].x * orig_w
                    right_x = face_lms[454].x * orig_w
                    nose_x = face_lms[1].x * orig_w
                    cheek_span = abs(right_x - left_x)
                    if cheek_span > 1e-3:
                        d_left = abs(nose_x - left_x)
                        d_right = abs(right_x - nose_x)
                        frontality = min(d_left, d_right) / max(d_left, d_right, 1e-6)
                if len(face_lms) > 152:
                    lip = math.hypot((face_lms[13].x - face_lms[14].x) * orig_w, (face_lms[13].y - face_lms[14].y) * orig_h)
                    face = math.hypot((face_lms[10].x - face_lms[152].x) * orig_w, (face_lms[10].y - face_lms[152].y) * orig_h)
                    mouth_ratio = lip / max(face, 1e-6)
                else:
                    mouth_ratio = 0.0
                observations.append(FaceObservation(sample_idx, frame_idx, time_s, x1, y1, x2, y2, mouth_ratio, frontality))
            return observations

        # Repli OpenCV (compromis vitesse/précision à 960px, sans equalizeHist ni flip)
        haar_w = 960
        if w > haar_w:
            small_cv = cv2.resize(frame_bgr, (haar_w, max(2, int(round(h * (haar_w / float(w)))))), interpolation=cv2.INTER_AREA)
        else:
            small_cv = frame_bgr
        gray = cv2.cvtColor(small_cv, cv2.COLOR_BGR2GRAY)
        rh, rw = gray.shape[:2]
        sx, sy = orig_w / float(rw), orig_h / float(rh)
        raw_boxes_f: list[tuple[int, int, int, int, float]] = []
        if self._haar_front is not None:
            for (x, y, bw, bh) in self._haar_front.detectMultiScale(gray, 1.12, 5, minSize=(28, 28)):
                raw_boxes_f.append((int(x), int(y), int(bw), int(bh), 1.0))
        if self._haar_profile is not None:
            for (x, y, bw, bh) in self._haar_profile.detectMultiScale(gray, 1.12, 5, minSize=(28, 28)):
                raw_boxes_f.append((int(x), int(y), int(bw), int(bh), 0.35))

        kept: list[tuple[float, float, float, float, float, float]] = []
        for (x, y, bw, bh, front) in sorted(raw_boxes_f, key=lambda b: (b[4], b[2] * b[3]), reverse=True):
            box_orig = (x * sx, y * sy, (x + bw) * sx, (y + bh) * sy)
            if any(compute_iou(box_orig, k[:4]) >= 0.35 for k in kept):
                continue
            mouth_roi = gray[y + int(0.62 * bh) : y + int(0.92 * bh), x + int(0.22 * bw) : x + int(0.78 * bw)]
            mouth_proxy = float(np.std(mouth_roi)) / 255.0 if mouth_roi.size > 0 else 0.0
            kept.append((*box_orig, mouth_proxy, front))
            if len(kept) >= 6:
                break

        return [
            FaceObservation(sample_idx, frame_idx, time_s, k[0], k[1], k[2], k[3], k[4], k[5])
            for k in kept
        ]

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()


# ==============================================================================
# ÉTAPE 1 — DÉTECTION DES PLANS
# ==============================================================================
def _detect_adaptive_candidates(video_path: Path, fps: float) -> list[int]:
    try:
        from scenedetect import SceneManager, open_video
        from scenedetect.detectors import AdaptiveDetector

        video_stream = open_video(str(video_path))
        scene_manager = SceneManager()
        scene_manager.add_detector(
            AdaptiveDetector(adaptive_threshold=2.0, min_scene_len=max(1, int(round(0.3 * fps))))
        )
        scene_manager.detect_scenes(video_stream, show_progress=False)
        scene_list = scene_manager.get_scene_list(start_in_scene=True)
        return sorted({getattr(s, "frame_num", s.get_frames()) for s, _ in scene_list[1:] if getattr(s, "frame_num", s.get_frames()) > 0})
    except Exception as exc:
        return []


def _check_layout_change(faces_prev: list[FaceObservation], faces_curr: list[FaceObservation]) -> bool:
    if len(faces_prev) != len(faces_curr):
        return True
    if len(faces_prev) == 0:
        return False
    return not any(compute_iou(fa.bbox(), fb.bbox()) >= 0.2 for fa in faces_prev for fb in faces_curr)


def detect_shots_from_frames_and_candidates(
    hists: np.ndarray,
    candidates: list[int],
    fps: float,
    layout_change_fn,
) -> list[tuple[int, int]]:
    num_frames = len(hists)
    if num_frames <= 0:
        return [(0, 0)]

    if not candidates and num_frames > 4:
        adj = [bhattacharyya_distance(hists[i - 1], hists[i]) for i in range(1, num_frames)]
        candidates = [i + 1 for i in range(1, len(adj) - 1) if adj[i] >= D_FAR_WEAK and adj[i] >= adj[i - 1] and adj[i] > adj[i + 1]]

    confirmed_cuts: set[int] = set()
    for c in candidates:
        if c <= 0 or c >= num_frames:
            continue
        hist_before = window_mean_hist(hists, c - HIST_GAP - HIST_WIN, c - HIST_GAP - 1)
        hist_after = window_mean_hist(hists, c + HIST_GAP, c + HIST_GAP + HIST_WIN - 1)
        if hist_before is None or hist_after is None:
            continue
        d_far = bhattacharyya_distance(hist_before, hist_after)
        if d_far >= D_FAR_CUT or (d_far >= D_FAR_WEAK and layout_change_fn(c)):
            confirmed_cuts.add(c)

    d_wide = np.zeros(num_frames, dtype=np.float32)
    for t in range(DISSOLVE_WIN + 4, num_frames - DISSOLVE_WIN - 4):
        h_left = window_mean_hist(hists, t - DISSOLVE_WIN - 4, t - DISSOLVE_WIN)
        h_right = window_mean_hist(hists, t + DISSOLVE_WIN, t + DISSOLVE_WIN + 4)
        if h_left is not None and h_right is not None:
            d_wide[t] = bhattacharyya_distance(h_left, h_right)

    dissolve_peaks = [
        (float(d_wide[t]), t)
        for t in range(1, num_frames - 1)
        if d_wide[t] >= DISSOLVE_D and d_wide[t] >= d_wide[t - 1] and d_wide[t] > d_wide[t + 1]
    ]
    dissolve_peaks.sort(key=lambda item: (-item[0], item[1]))
    for _, t in dissolve_peaks:
        if not any(abs(t - existing) <= DISSOLVE_WIN for existing in confirmed_cuts):
            confirmed_cuts.add(t)

    boundaries = sorted(c for c in confirmed_cuts if 0 < c < num_frames)
    shots: list[tuple[int, int]] = []
    start = 0
    for b in boundaries:
        shots.append((start, b - 1))
        start = b
    shots.append((start, num_frames - 1))

    min_frames = max(1, int(round(MIN_SHOT_S * fps)))
    merged = True
    while merged and len(shots) > 1:
        merged = False
        for idx, (s_start, s_end) in enumerate(shots):
            if (s_end - s_start + 1) < min_frames:
                if idx == 0:
                    shots[1] = (s_start, shots[1][1])
                    shots.pop(0)
                else:
                    shots[idx - 1] = (shots[idx - 1][0], s_end)
                    shots.pop(idx)
                merged = True
                break
    return shots


def detect_shots(
    video_info: VideoInfo,
    detector: FaceDetectorWrapper,
    progress_cb=None,
) -> list[tuple[int, int]]:
    candidates = _detect_adaptive_candidates(video_info.path, video_info.fps)
    needed_frames = {f for c in candidates if c > 0 for f in (c - 1, c)}

    cap = cv2.VideoCapture(str(video_info.path))
    if not cap.isOpened():
        log_error(f"Impossible d'ouvrir la vidéo avec OpenCV : {video_info.path}")
        sys.exit(EXIT_RUNTIME_ERROR)

    est_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or video_info.total_frames)
    sample_step = max(1, int(round(video_info.fps / ANALYSIS_FPS)))
    hist_list: list[np.ndarray] = []
    cached_frames: dict[int, np.ndarray] = {}
    pre_dets: dict[int, list[FaceObservation]] = {}
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        hist_list.append(compute_frame_hsv_hist(frame))
        if frame_idx in needed_frames:
            cached_frames[frame_idx] = frame.copy()
        if frame_idx % sample_step == 0:
            pre_dets[frame_idx] = detector.detect(frame, video_info.width, video_info.height, frame_idx=frame_idx, time_s=frame_idx / video_info.fps)
        frame_idx += 1
        if progress_cb is not None and (frame_idx % 6 == 0):
            progress_cb(min(1.0, frame_idx / float(est_total)))
    cap.release()
    video_info._pre_dets = pre_dets

    if not hist_list:
        return [(0, max(0, video_info.total_frames - 1))]

    hists = np.stack(hist_list, axis=0)
    face_cache: dict[int, list[FaceObservation]] = {}

    def get_faces_at(f_idx: int) -> list[FaceObservation]:
        if f_idx not in face_cache:
            img = cached_frames.get(f_idx)
            face_cache[f_idx] = (
                []
                if img is None
                else detector.detect(img, video_info.width, video_info.height, frame_idx=f_idx, time_s=f_idx / video_info.fps)
            )
        return face_cache[f_idx]

    shots = detect_shots_from_frames_and_candidates(
        hists=hists,
        candidates=candidates,
        fps=video_info.fps,
        layout_change_fn=lambda c: _check_layout_change(get_faces_at(c - 1), get_faces_at(c)),
    )
    return shots


# ==============================================================================
# ÉTAPE 2 — VAD, SUIVI DES VISAGES & LOCUTEUR ACTIF
# ==============================================================================
def extract_audio_vad(video_info: VideoInfo, ffmpeg_bin: str) -> tuple[np.ndarray, float]:
    if not video_info.has_audio or video_info.selected_audio is None:
        return np.zeros(1, dtype=bool), -120.0
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(video_info.path),
        "-vn",
        "-map",
        f"0:a:{video_info.selected_audio.audio_index}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(1, dtype=bool), -120.0

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    num_windows = len(samples) // 320
    if num_windows <= 0:
        return np.zeros(1, dtype=bool), -120.0
    trimmed = samples[: num_windows * 320].reshape(num_windows, 320)
    db_vals = 20.0 * np.log10(np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12))
    noise_floor_db = float(np.percentile(db_vals, 10))
    return db_vals > (noise_floor_db + VAD_MARGIN_DB), noise_floor_db


def is_speech_at(speech_flags: np.ndarray, time_s: float) -> bool:
    if len(speech_flags) == 0:
        return False
    idx = max(0, min(len(speech_flags) - 1, int(time_s / 0.020)))
    return bool(speech_flags[idx])


def track_faces_in_shot(
    detections_per_sample: list[list[FaceObservation]],
    sample_times: list[float],
    active_h: int,
    orig_w: int,
) -> list[FaceTrack]:
    """
    Suivi robuste aux déplacements rapides et passages de profil :
      - tolérance d'absence étendue à 1.0 s ;
      - appariement combiné par IoU >= 0.15 OU proximité des centres (< 1.25x largeur visage) ;
      - qualification adaptative : présence >= QUALIFY_PRESENCE OU durée >= 0.5 s
        (capture les entrées tardives dans un long plan) avec hauteur >= QUALIFY_MIN_FACE_H.
    """
    tracks: list[FaceTrack] = []
    next_id = 1
    for s_idx, dets in enumerate(detections_per_sample):
        if not dets:
            continue
        t_curr = sample_times[s_idx]
        active = [tr for tr in tracks if (t_curr - tr.last_time) <= 1.0 + 1e-6]

        pairs: list[tuple[float, int, int]] = []
        for tr_i, tr in enumerate(active):
            last_obs = tr.observations[-1]
            ref_w = max(last_obs.width, 1.0)
            for det_i, det in enumerate(dets):
                iou = compute_iou(tr.last_bbox, det.bbox())
                dist_norm = math.hypot(last_obs.cx - det.cx, 0.5 * ((last_obs.y1 + last_obs.y2) - (det.y1 + det.y2))) / ref_w
                size_ratio = max(last_obs.height, det.height) / max(min(last_obs.height, det.height), 1.0)
                if iou >= 0.15:
                    pairs.append((1.0 + iou, tr_i, det_i))
                elif dist_norm <= 1.25 and size_ratio <= 1.8:
                    pairs.append((1.0 - (dist_norm / 1.25), tr_i, det_i))

        pairs.sort(key=lambda x: x[0], reverse=True)
        used_tr, used_det = set(), set()
        for _, tr_i, det_i in pairs:
            if tr_i not in used_tr and det_i not in used_det:
                used_tr.add(tr_i)
                used_det.add(det_i)
                active[tr_i].add(dets[det_i])
        for det_i, det in enumerate(dets):
            if det_i not in used_det:
                tr = FaceTrack(track_id=next_id)
                next_id += 1
                tr.add(det)
                tracks.append(tr)

    n_samples = max(1, len(detections_per_sample))
    dt_est = (sample_times[1] - sample_times[0]) if len(sample_times) > 1 else (1.0 / ANALYSIS_FPS)
    min_abs_samples = max(2, int(round(0.5 / max(dt_est, 1e-4))))

    for tr in tracks:
        tr.presence_ratio = len(tr.observations) / float(n_samples)
        tr.median_height = float(np.median([o.height for o in tr.observations])) if tr.observations else 0.0
        tr.median_area = float(np.median([o.area for o in tr.observations])) if tr.observations else 0.0
        tr.median_cx = float(np.median([o.cx for o in tr.observations])) if tr.observations else orig_w / 2.0
        tr.median_frontality = float(np.median([o.frontality for o in tr.observations])) if tr.observations else 1.0
        size_ok = tr.median_height >= (QUALIFY_MIN_FACE_H * active_h)
        tr.qualified = size_ok and (
            tr.presence_ratio >= QUALIFY_PRESENCE or len(tr.observations) >= min_abs_samples
        )

    if not any(tr.qualified for tr in tracks):
        valid_size = [tr for tr in tracks if tr.median_height >= (QUALIFY_MIN_FACE_H * active_h)]
        if valid_size:
            best_fallback = max(valid_size, key=lambda t: (len(t.observations), t.median_area))
            best_fallback.qualified = True

    return tracks


def select_active_speakers(
    retained_tracks: list[FaceTrack],
    sample_times: list[float],
    speech_flags: np.ndarray,
    orig_w: int,
) -> tuple[int | None, list[int | None]]:
    n_samples = len(sample_times)
    if not retained_tracks or n_samples == 0:
        return None, [None] * n_samples

    frontal_tracks = [t for t in retained_tracks if t.median_frontality >= 0.45]
    pool_default = frontal_tracks if frontal_tracks else retained_tracks
    default_tr = max(
        pool_default,
        key=lambda t: (t.median_area * max(0.25, t.median_frontality), -abs(t.median_cx - orig_w / 2.0)),
    )

    dt_sample = (sample_times[1] - sample_times[0]) if n_samples > 1 else (1.0 / ANALYSIS_FPS)
    half_win = max(1, int(round(0.5 * SPEECH_WIN_S / max(dt_sample, 1e-4))))
    min_lip_activity = 0.008

    activity: dict[int, np.ndarray] = {}
    max_global = 0.0
    for tr in retained_tracks:
        m_series = np.full(n_samples, np.nan, dtype=np.float64)
        f_series = np.zeros(n_samples, dtype=np.float64)
        for s_idx, obs in tr.obs_by_sample.items():
            if obs.frontality >= 0.35:
                m_series[s_idx] = obs.mouth_ratio
                f_series[s_idx] = obs.frontality
        act = np.zeros(n_samples, dtype=np.float64)
        for k in range(n_samples):
            lo, hi = max(0, k - half_win), min(n_samples, k + half_win + 1)
            win = m_series[lo:hi]
            valid = win[~np.isnan(win)]
            if len(valid) >= 2:
                f_local = float(np.max(f_series[lo:hi]))
                act[k] = float(np.std(valid)) * min(1.0, f_local / 0.65)
        activity[tr.track_id] = act
        if len(act) > 0:
            max_global = max(max_global, float(np.max(act)))

    if max_global < min_lip_activity:
        return default_tr.track_id, [default_tr.track_id] * n_samples

    t0 = sample_times[0]
    first_sec = [k for k, t in enumerate(sample_times) if (t - t0) <= 1.0 + 1e-6]
    best_init = default_tr.track_id
    best_score = min_lip_activity * max(1, len(first_sec) // 3)
    for tr in retained_tracks:
        sc = float(np.sum(activity[tr.track_id][first_sec]))
        if sc > best_score:
            best_score = sc
            best_init = tr.track_id

    curr = best_init
    challenger: int | None = None
    challenger_start_k = 0
    dwell = 0.0
    strong_lip_thresh = max(0.018, 0.45 * max_global)
    timeline: list[int | None] = [None] * n_samples

    for k in range(n_samples):
        t_k = sample_times[k]
        dt_k = (sample_times[k] - sample_times[k - 1]) if k > 0 else dt_sample
        speech_on = is_speech_at(speech_flags, t_k)

        visible_frontal = [
            tr for tr in retained_tracks
            if k in tr.obs_by_sample and tr.obs_by_sample[k].frontality >= 0.35
        ]
        if not visible_frontal:
            challenger, dwell = None, 0.0
            timeline[k] = curr
            continue

        best_tr = max(visible_frontal, key=lambda tr: activity[tr.track_id][k])
        best_id = best_tr.track_id
        best_act = activity[best_id][k]
        curr_act = activity[curr][k]

        can_switch = speech_on or (best_act >= strong_lip_thresh)

        if (
            can_switch
            and best_id != curr
            and best_act >= min_lip_activity
            and best_act >= SWITCH_RATIO * max(curr_act, min_lip_activity * 0.5)
        ):
            if challenger == best_id:
                dwell += dt_k
            else:
                challenger = best_id
                challenger_start_k = k
                dwell = dt_k

            if dwell >= DWELL_S:
                for back_k in range(challenger_start_k, k + 1):
                    timeline[back_k] = best_id
                curr = best_id
                challenger, dwell = None, 0.0
                continue
        else:
            challenger, dwell = None, 0.0

        timeline[k] = curr

    return best_init, timeline


def compute_shot_framing(
    shot_index: int,
    frame_start: int,
    frame_end: int,
    video_info: VideoInfo,
    tracks: list[FaceTrack],
    sample_indices: list[int],
    sample_times: list[float],
    initial_speaker_id: int | None,
    speaker_timeline: list[int | None],
) -> ShotDecision:
    S = video_info.square_size
    x_min = video_info.crop_x_min
    x_max = video_info.crop_x_max
    active_cx = x_min + (video_info.active_box.w if video_info.active_box else video_info.width) / 2.0
    fps = video_info.fps
    num_shot_frames = frame_end - frame_start + 1
    duration_s = num_shot_frames / fps

    retained = [tr for tr in tracks if tr.qualified]
    spk_debug = [
        {"sample_idx": k, "frame": sample_indices[k], "time_s": round(sample_times[k], 4), "speaker_track_id": speaker_timeline[k]}
        for k in range(len(sample_times))
    ]

    if not retained:
        fixed_x = make_even(active_cx - S / 2.0, x_min, x_max)
        return ShotDecision(
            shot_index, frame_start, frame_end, duration_s, "fixe_centre", fixed_x,
            0, len(tracks), None, None, None, spk_debug, np.full(num_shot_frames, fixed_x, dtype=np.int32)
        )

    max_face_h = max(tr.median_height for tr in retained)
    foreground_ids = {
        tr.track_id for tr in retained
        if tr.median_height >= 0.45 * max_face_h and tr.median_frontality >= 0.40
    }
    if not foreground_ids:
        foreground_ids = {tr.track_id for tr in retained if tr.median_height >= 0.45 * max_face_h}

    person_lefts = [max(float(x_min), obs.cx - 0.5 * BOX_EXPAND_W * obs.width) for tr in retained if tr.track_id in foreground_ids for obs in tr.observations]
    person_rights = [min(float(x_max + S), obs.cx + 0.5 * BOX_EXPAND_W * obs.width) for tr in retained if tr.track_id in foreground_ids for obs in tr.observations]
    union_left = float(np.percentile(person_lefts, 5)) if person_lefts else float(x_min)
    union_right = float(np.percentile(person_rights, 95)) if person_rights else float(x_max + S)
    union_center = 0.5 * (union_left + union_right)

    n_samples = len(sample_times)
    track_by_id = {tr.track_id: tr for tr in retained}
    raw_target = np.zeros(n_samples, dtype=np.float64)

    last_valid_pos: float | None = None
    lost_elapsed = 0.0

    for k in range(n_samples):
        dt_k = (sample_times[k] - sample_times[k - 1]) if k > 0 else (1.0 / ANALYSIS_FPS)
        spk_id = speaker_timeline[k]
        spk_tr = track_by_id.get(spk_id) if spk_id is not None else None
        spk_visible = (spk_tr is not None and k in spk_tr.obs_by_sample)

        vis_fg = [
            tr.obs_by_sample[k]
            for tr in retained
            if k in tr.obs_by_sample and (tr.track_id in foreground_ids or tr.track_id == spk_id)
        ]

        if spk_visible:
            spk_obs = spk_tr.obs_by_sample[k]
            loc_left = min(max(float(x_min), o.cx - 0.5 * BOX_EXPAND_W * o.width) for o in vis_fg)
            loc_right = max(min(float(x_max + S), o.cx + 0.5 * BOX_EXPAND_W * o.width) for o in vis_fg)
            loc_span = loc_right - loc_left
            loc_center = 0.5 * (loc_left + loc_right)

            if len(vis_fg) >= 1 and loc_span <= FIT_RATIO * S:
                raw_target[k] = loc_center
                last_valid_pos = loc_center
            else:
                raw_target[k] = spk_obs.cx
                last_valid_pos = spk_obs.cx
            lost_elapsed = 0.0
        else:
            lost_elapsed += dt_k
            if lost_elapsed <= LOST_HOLD_S and last_valid_pos is not None:
                raw_target[k] = last_valid_pos
            elif vis_fg:
                ref_x = last_valid_pos if last_valid_pos is not None else union_center
                frontal_vis = [o for o in vis_fg if o.frontality >= 0.40] or vis_fg
                closest = min((o.cx for o in frontal_vis), key=lambda cx: abs(cx - ref_x))
                raw_target[k] = closest
                last_valid_pos = closest
            else:
                raw_target[k] = last_valid_pos if last_valid_pos is not None else union_center

    dz_thresh = DEADZONE * S
    dz_target = np.empty(n_samples, dtype=np.float64)
    dz_target[0] = raw_target[0]
    for k in range(1, n_samples):
        dz_target[k] = raw_target[k] if abs(raw_target[k] - dz_target[k - 1]) > dz_thresh else dz_target[k - 1]

    # Limite de vitesse avant le lissage gaussien zéro-phase (même trajectoire, sans cassure d'accélération)
    limited = np.empty(n_samples, dtype=np.float64)
    limited[0] = dz_target[0]
    for k in range(1, n_samples):
        dt_k = max(1e-6, sample_times[k] - sample_times[k - 1])
        limited[k] = limited[k - 1] + np.clip(dz_target[k] - limited[k - 1], -MAX_PAN * S * dt_k, MAX_PAN * S * dt_k)

    if n_samples > 1:
        dt_seg = max(1e-4, (sample_times[-1] - sample_times[0]) / (n_samples - 1))
        smoothed = gaussian_filter1d(limited, sigma=SMOOTH_SIGMA_S / dt_seg, mode="nearest")
    else:
        smoothed = limited.copy()

    if float(np.max(smoothed) - np.min(smoothed)) <= 0.06 * S:
        fixed_x = make_even(float(np.median(smoothed)) - S / 2.0, x_min, x_max)
        return ShotDecision(
            shot_index, frame_start, frame_end, duration_s, "fixe_ensemble", fixed_x,
            len(retained), len(tracks), round(union_left, 2), round(union_right, 2),
            initial_speaker_id, spk_debug, np.full(num_shot_frames, fixed_x, dtype=np.int32)
        )

    f_grid = np.arange(frame_start, frame_end + 1, dtype=np.float64) / fps
    interp_xs = np.interp(f_grid, np.asarray(sample_times, dtype=np.float64), smoothed - S / 2.0) if n_samples > 1 else np.full(num_shot_frames, smoothed[0] - S / 2.0)
    x_per_frame = np.asarray([make_even(float(xv), x_min, x_max) for xv in interp_xs], dtype=np.int32)

    return ShotDecision(
        shot_index, frame_start, frame_end, duration_s, "suivi_adaptatif", None,
        len(retained), len(tracks), round(union_left, 2), round(union_right, 2),
        initial_speaker_id, spk_debug, x_per_frame
    )


def analyze_all_shots(
    video_info: VideoInfo,
    shots: list[tuple[int, int]],
    detector: FaceDetectorWrapper,
    speech_flags: np.ndarray,
    progress_cb=None,
) -> list[ShotDecision]:
    sample_step = max(1, int(round(video_info.fps / ANALYSIS_FPS)))
    shot_samples: list[list[int]] = []
    needed: set[int] = set()
    for f_start, f_end in shots:
        first_aligned = f_start + ((sample_step - (f_start % sample_step)) % sample_step)
        s_frames = list(range(first_aligned, f_end + 1, sample_step))
        if not s_frames:
            s_frames = [f_start]
        elif s_frames[0] > f_start:
            s_frames = [f_start] + s_frames
        shot_samples.append(s_frames)
        needed.update(s_frames)

    raw_dets: dict[int, list[FaceObservation]] = getattr(video_info, "_pre_dets", {})
    missing = needed - set(raw_dets.keys())
    if missing:
        cap = cv2.VideoCapture(str(video_info.path))
        f_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if f_idx in missing:
                raw_dets[f_idx] = detector.detect(frame, video_info.width, video_info.height, frame_idx=f_idx, time_s=f_idx / video_info.fps)
            f_idx += 1
        cap.release()

    active_h = video_info.active_box.h if video_info.active_box else video_info.height
    decisions: list[ShotDecision] = []
    n_shots = max(1, len(shots))
    for shot_idx, ((f_start, f_end), s_frames) in enumerate(zip(shots, shot_samples)):
        sample_times = [f / video_info.fps for f in s_frames]
        dets_per_sample = [
            [
                FaceObservation(s_pos, o.frame_idx, o.time_s, o.x1, o.y1, o.x2, o.y2, o.mouth_ratio, o.frontality)
                for o in raw_dets.get(f_num, [])
            ]
            for s_pos, f_num in enumerate(s_frames)
        ]
        tracks = track_faces_in_shot(dets_per_sample, sample_times, active_h, video_info.width)
        retained = [tr for tr in tracks if tr.qualified]
        init_spk, spk_timeline = select_active_speakers(retained, sample_times, speech_flags, video_info.width)
        dec = compute_shot_framing(shot_idx, f_start, f_end, video_info, tracks, s_frames, sample_times, init_spk, spk_timeline)
        decisions.append(dec)
        if progress_cb is not None:
            progress_cb((shot_idx + 1) / float(n_shots))
    return decisions


# ==============================================================================
# ÉTAPE 4 — AUTO-TEST SENDCMD (AVEC CACHE), RENDU & VALIDATION
# ==============================================================================
def _escape_ffmpeg_filter_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:")


def self_test_sendcmd(ffmpeg_bin: str) -> bool:
    """Auto-test sendcmd mis en cache selon la version de ffmpeg."""
    cache_path = Path(__file__).resolve().parent / SENDCMD_CACHE_FILE
    ver_proc = subprocess.run([ffmpeg_bin, "-version"], capture_output=True, text=True, check=False)
    ver_line = ver_proc.stdout.splitlines()[0].strip() if ver_proc.stdout else "unknown"

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("ffmpeg_version") == ver_line and isinstance(cached.get("sendcmd_ok"), bool):
                return cached["sendcmd_ok"]
        except Exception:
            pass

    ok = False
    with tempfile.TemporaryDirectory(prefix="autoframe_selftest_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cmd_file = tmp_path / "cmd.txt"
        out_mp4 = tmp_path / "test_sendcmd.mp4"
        cmd_file.write_text("0.000000 crop x 0;\n1.500000 crop x 160;\n", encoding="utf-8")
        fc = f"[0:v]fps=10,sendcmd=f={_escape_ffmpeg_filter_path(cmd_file)},crop=w=360:h=360:x=0:y=0[v]"
        proc = subprocess.run(
            [
                ffmpeg_bin, "-hide_banner", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=s=640x360:r=10:d=3", "-filter_complex", fc,
                "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(out_mp4),
            ],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0 and out_mp4.is_file():
            cap = cv2.VideoCapture(str(out_mp4))
            frames = []
            while True:
                ret, frm = cap.read()
                if not ret:
                    break
                frames.append(frm)
            cap.release()
            if len(frames) >= 25 and frames[5].shape == (360, 360, 3):
                ok = float(np.mean(np.abs(frames[5].astype(np.float32) - frames[25].astype(np.float32)))) > 1.0

    try:
        cache_path.write_text(json.dumps({"ffmpeg_version": ver_line, "sendcmd_ok": ok}), encoding="utf-8")
    except OSError:
        pass
    return ok


def build_sendcmd_lines(decisions: list[ShotDecision], fps: float) -> list[str]:
    lines: list[str] = []
    last_x: int | None = None
    for dec in decisions:
        if dec.fixed_x is not None:
            t_cmd = max(0.0, (dec.frame_start - 0.25) / fps)
            lines.append(f"{t_cmd:.6f} crop x {dec.fixed_x};")
            last_x = dec.fixed_x
        else:
            for offset, x_val in enumerate(dec.x_per_frame):
                x_int = int(x_val)
                if offset == 0 or x_int != last_x:
                    t_cmd = max(0.0, (dec.frame_start + offset - 0.25) / fps)
                    lines.append(f"{t_cmd:.6f} crop x {x_int};")
                    last_x = x_int
    return lines or ["0.000000 crop x 0;"]


def render_single_pass_sendcmd(
    video_info: VideoInfo,
    decisions: list[ShotDecision],
    temp_part: Path,
    ffmpeg_bin: str,
    progress_cb=None,
) -> None:
    S = video_info.square_size
    y0 = video_info.crop_y
    lines = build_sendcmd_lines(decisions, video_info.fps)
    total_us = max(1.0, video_info.clip_duration * 1_000_000.0)

    with tempfile.TemporaryDirectory(prefix="autoframe_cmd_") as tmp_dir:
        cmd_txt = Path(tmp_dir) / "cmd.txt"
        cmd_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        fc = (
            f"[0:v]fps={video_info.fps_str},"
            f"sendcmd=f={_escape_ffmpeg_filter_path(cmd_txt)},"
            f"crop=w={S}:h={S}:x={video_info.crop_x_min}:y={y0}[v]"
        )
        cmd = [
            ffmpeg_bin, "-hide_banner", "-v", "error", "-nostats", "-progress", "pipe:1",
            "-i", str(video_info.path),
            "-filter_complex", fc, "-map", "[v]",
        ]
        if video_info.selected_audio is not None:
            cmd.extend(["-map", f"0:a:{video_info.selected_audio.audio_index}"])
        cmd.extend([
            "-c:v", "libx264", "-crf", str(CRF), "-preset", PRESET, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-movflags", "+faststart", "-f", "mp4", "-y", str(temp_part),
        ])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            if progress_cb is not None and line.startswith("out_time_us="):
                raw_us = line.split("=", 1)[1].strip()
                if raw_us.isdigit():
                    progress_cb(min(1.0, int(raw_us) / total_us))
        stderr_out = proc.stderr.read() if proc.stderr is not None else ""
        rc = proc.wait()
        if rc != 0:
            temp_part.unlink(missing_ok=True)
            raise RuntimeError(f"Échec du rendu ffmpeg sendcmd : {stderr_out.strip()}")


def render_fallback_rawvideo(
    video_info: VideoInfo,
    x_timeline: np.ndarray,
    temp_part: Path,
    ffmpeg_bin: str,
) -> None:
    W, H, S, y0 = video_info.width, video_info.height, video_info.square_size, video_info.crop_y
    frame_bytes = W * H * 3

    dec_proc = subprocess.Popen(
        [
            ffmpeg_bin, "-hide_banner", "-v", "error", "-i", str(video_info.path),
            "-vf", f"fps={video_info.fps_str}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    enc_cmd = [
        ffmpeg_bin, "-hide_banner", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{S}x{S}", "-r", video_info.fps_str, "-i", "pipe:0", "-i", str(video_info.path),
        "-map", "0:v",
    ]
    if video_info.selected_audio is not None:
        enc_cmd.extend(["-map", f"1:a:{video_info.selected_audio.audio_index}"])
    enc_cmd.extend([
        "-c:v", "libx264", "-crf", str(CRF), "-preset", PRESET, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-movflags", "+faststart", "-f", "mp4", "-y", str(temp_part),
    ])
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    assert dec_proc.stdout is not None and enc_proc.stdin is not None
    idx, last_idx = 0, max(0, len(x_timeline) - 1)
    try:
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((H, W, 3))
            x = make_even(int(x_timeline[min(idx, last_idx)]), video_info.crop_x_min, video_info.crop_x_max)
            enc_proc.stdin.write(np.ascontiguousarray(frame[y0 : y0 + S, x : x + S]).tobytes())
            idx += 1
    finally:
        enc_proc.stdin.close()
        dec_proc.stdout.close()

    dec_rc, enc_rc = dec_proc.wait(), enc_proc.wait()
    if dec_rc != 0 or enc_rc != 0:
        temp_part.unlink(missing_ok=True)
        raise RuntimeError(f"Échec rendu rawvideo (dec={dec_rc}, enc={enc_rc}).")


def validate_output_video(output_path: Path, clip_info: VideoInfo, ffprobe_bin: str) -> dict[str, Any]:
    S = clip_info.square_size
    proc = subprocess.run(
        [
            ffprobe_bin, "-v", "error",
            "-show_entries", "stream=codec_type,width,height,duration,start_time",
            "-show_entries", "format=duration", "-of", "json", str(output_path),
        ],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        output_path.unlink(missing_ok=True)
        log_error(f"Validation ffprobe impossible : {proc.stderr.strip()}")
        sys.exit(EXIT_VALIDATION_FAILED)

    meta = json.loads(proc.stdout)
    streams = meta.get("streams") or []
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams:
        output_path.unlink(missing_ok=True)
        log_error("Validation échouée : aucun flux vidéo en sortie.")
        sys.exit(EXIT_VALIDATION_FAILED)

    out_w, out_h = int(v_streams[0].get("width") or 0), int(v_streams[0].get("height") or 0)
    if out_w != S or out_h != S:
        output_path.unlink(missing_ok=True)
        log_error(f"Validation échouée : {out_w}x{out_h} != {S}x{S}.")
        sys.exit(EXIT_VALIDATION_FAILED)

    out_dur = float((meta.get("format") or {}).get("duration") or v_streams[0].get("duration") or 0.0)
    tolerance_s = max(1.0 / clip_info.fps, 0.08) + 1e-3
    if clip_info.clip_duration > 0 and abs(out_dur - clip_info.clip_duration) > tolerance_s:
        output_path.unlink(missing_ok=True)
        log_error(f"Validation échouée : durée {out_dur:.3f}s vs attendu {clip_info.clip_duration:.3f}s.")
        sys.exit(EXIT_VALIDATION_FAILED)

    out_has_audio = len(a_streams) > 0
    if clip_info.has_audio and not out_has_audio:
        output_path.unlink(missing_ok=True)
        log_error("Validation échouée : piste audio absente en sortie.")
        sys.exit(EXIT_VALIDATION_FAILED)

    v_start = float(v_streams[0].get("start_time") or 0.0)
    a_start = float(a_streams[0].get("start_time") or 0.0) if a_streams else None
    av_offset_ms = round((a_start - v_start) * 1000.0, 2) if a_start is not None else None
    return {
        "width": out_w,
        "height": out_h,
        "duration_s": round(out_dur, 6),
        "dur_delta_ms": round((out_dur - clip_info.clip_duration) * 1000.0, 2),
        "has_audio": out_has_audio,
        "v_start_s": round(v_start, 4),
        "a_start_s": round(a_start, 4) if a_start is not None else None,
        "av_offset_ms": av_offset_ms,
    }


# ==============================================================================
# POINT D'ENTRÉE PRINCIPAL (AVEC MODE BATCH)
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video_square_autoframe.py",
        description="Recadrage automatique 1:1 d'extraits de films/vidéos paysage avec suppression des bandes noires.",
    )
    parser.add_argument("video", help="Chemin de la vidéo source.")
    parser.add_argument("dossier", nargs="?", default=None, help="Nom du dossier de sortie.")
    parser.add_argument("--t1", default=None, help="Début en minutes (ex: 1.5) ou MM:SS (ex: 01:30).")
    parser.add_argument("--t2", default=None, help="Fin en minutes ou MM:SS.")
    parser.add_argument("--audio-lang", default=None, help="Langue ou index de piste audio (fr, en, ru, de, 0, 1...).")
    parser.add_argument("--no-cropdetect", action="store_true", help="Désactive la suppression automatique des bandes noires.")
    parser.add_argument("--no-snap", action="store_true", help="Désactive le recalage automatique de t1/t2 sur les coupes de plans.")
    parser.add_argument("--debug", action="store_true", help="Écrit un rapport JSON détaillé.")
    return parser


def process_one_extract(
    source_info: VideoInfo,
    out_dir: Path,
    prefix: str,
    sendcmd_ok: bool,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    no_cropdetect: bool,
    no_snap: bool,
    debug: bool,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_idx, final_mp4, temp_part, report_json = compute_next_output_paths(out_dir, prefix)
    temp_part.unlink(missing_ok=True)

    pbar = SingleProgressBar()
    pbar.update(0.01, "préparation", force=True)

    with tempfile.TemporaryDirectory(prefix="autoframe_work_") as work_tmp:
        if not no_snap:
            snap_interval_to_shots(source_info, ffmpeg_bin)
        pbar.update(0.04, "extraction")

        clip_info = extract_clip_segment(source_info, Path(work_tmp), ffmpeg_bin, ffprobe_bin)
        pbar.update(0.08, "analyse")

        if not no_cropdetect:
            box = detect_letterbox_crop(clip_info, ffmpeg_bin)
            clip_info.active_box = box
            clip_info.square_size = box.h - (box.h % 2)

        if clip_info.active_box and clip_info.active_box.w == clip_info.square_size:
            decisions = [
                ShotDecision(
                    0, 0, max(0, clip_info.total_frames - 1), clip_info.clip_duration,
                    "copie_carree_identique", clip_info.crop_x_min, 0, 0, None, None, None, [],
                    np.full(max(1, clip_info.total_frames), clip_info.crop_x_min, dtype=np.int32),
                )
            ]
        else:
            detector = FaceDetectorWrapper()
            try:
                shots = detect_shots(
                    clip_info,
                    detector,
                    progress_cb=lambda r: pbar.update(0.08 + 0.58 * r, "détection"),
                )
                pbar.update(0.67, "cadrage")
                speech_flags, _ = extract_audio_vad(clip_info, ffmpeg_bin)
                decisions = analyze_all_shots(
                    clip_info,
                    shots,
                    detector,
                    speech_flags,
                    progress_cb=lambda r: pbar.update(0.68 + 0.07 * r, "cadrage"),
                )
            finally:
                detector.close()

        x_timeline = np.concatenate([d.x_per_frame for d in decisions]) if decisions else np.zeros(1, dtype=np.int32)

        pbar.update(0.75, "encodage", force=True)
        try:
            if sendcmd_ok:
                render_single_pass_sendcmd(
                    clip_info,
                    decisions,
                    temp_part,
                    ffmpeg_bin,
                    progress_cb=lambda r: pbar.update(0.75 + 0.24 * r, "encodage"),
                )
            else:
                render_fallback_rawvideo(clip_info, x_timeline, temp_part, ffmpeg_bin)
        except Exception as exc:
            temp_part.unlink(missing_ok=True)
            sys.stderr.write("\n")
            log_error(str(exc))
            return EXIT_RUNTIME_ERROR

        pbar.update(0.99, "finalisation", force=True)
        validation_summary = validate_output_video(temp_part, clip_info, ffprobe_bin)

    try:
        atomic_finalize(temp_part, final_mp4)
    except FileExistsError as exc:
        sys.stderr.write("\n")
        log_error(str(exc))
        return EXIT_RUNTIME_ERROR

    if debug:
        report_data = {
            "source": {
                "path": str(source_info.path),
                "extract_t1_s": source_info.t1,
                "extract_t2_s": source_info.t2,
                "active_box": vars(clip_info.active_box) if clip_info.active_box else None,
                "square_size": clip_info.square_size,
            },
            "output": {"path": str(final_mp4), "index": n_idx, "validation": validation_summary},
            "shots": [
                {
                    "shot_index": d.shot_index,
                    "frame_start": d.frame_start,
                    "frame_end": d.frame_end,
                    "mode": d.mode,
                    "fixed_x": d.fixed_x,
                    "retained_tracks": d.retained_tracks,
                }
                for d in decisions
            ],
        }
        report_json.write_text(json.dumps(report_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pbar.update(1.0, "terminé", force=True)
    pbar.finish(f"Terminé avec succès : {final_mp4}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    ffmpeg_bin, ffprobe_bin = check_ffmpeg_tools()
    video_path = Path(args.video)
    source_info = probe_video(video_path, ffprobe_bin)

    dossier = args.dossier if args.dossier is not None else prompt_select_output_folder()
    out_dir, prefix = validate_output_folder(dossier)

    source_info.selected_audio = select_audio_track(source_info.audio_tracks, args.audio_lang)
    sendcmd_ok = self_test_sendcmd(ffmpeg_bin)
    if not sendcmd_ok:
        log_warn("sendcmd indisponible : mode de repli rawvideo activé.")

    t1_arg, t2_arg = args.t1, args.t2
    interactive_batch = (t1_arg is None and t2_arg is None)

    while True:
        t1, t2 = prompt_time_interval_minutes(t1_arg, t2_arg, source_info.source_duration)
        source_info.t1, source_info.t2 = t1, t2

        rc = process_one_extract(
            source_info=source_info,
            out_dir=out_dir,
            prefix=prefix,
            sendcmd_ok=sendcmd_ok,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            no_cropdetect=args.no_cropdetect,
            no_snap=args.no_snap,
            debug=args.debug,
        )
        if rc != EXIT_OK or not interactive_batch:
            return rc

        try:
            again = input("\nExtraire un autre passage de ce même film ? [o/N] : ").strip().lower()
        except EOFError:
            again = ""
        if again not in ("o", "oui", "y", "yes"):
            return EXIT_OK
        t1_arg, t2_arg = None, None


if __name__ == "__main__":
    sys.exit(main())
