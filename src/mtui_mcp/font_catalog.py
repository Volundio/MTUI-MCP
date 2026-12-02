"""Font catalog & CJK glyph-coverage validator for manga-translator-ui."""

from __future__ import annotations

import logging
import os
import sys
import threading
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

from fontTools.ttLib import TTCollection, TTFont

from .config import get_runtime_settings

logger = logging.getLogger("mtui_mcp.fonts")
logging.getLogger("fontTools").setLevel(logging.ERROR)

FONT_EXTENSIONS = (".ttf", ".otf", ".ttc", ".otc")
_FONT_LOOKUP_LOCK = threading.RLock()


def strip_qt_foundry_brackets(family: str) -> str:
    """Match manga_translator.rendering.text_render._fonts.strip_qt_foundry_brackets."""
    return (family or "").replace("[", "").replace("]", "").strip()


@dataclass(frozen=True)
class FontEntry:
    """Metadata for an available font family."""

    qt_family: str
    display_name: str
    style: str
    selector: str
    file_path: str
    source: str  # "project" | "system"
    supports_cjk: bool


def _system_font_dirs() -> list[Path]:
    dirs: list[Path] = []
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        dirs.append(Path(windir) / "Fonts")
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
    elif sys.platform == "darwin":
        dirs.extend([Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library" / "Fonts"])
    else:
        dirs.extend(
            [
                Path("/usr/share/fonts"),
                Path("/usr/local/share/fonts"),
                Path.home() / ".local" / "share" / "fonts",
                Path.home() / ".fonts",
            ]
        )
    return [d for d in dirs if d.is_dir()]


_WHITESPACE_CPS = frozenset(
    {
        0x0020,
        0x00A0,
        0x2000,
        0x2001,
        0x2002,
        0x2003,
        0x2004,
        0x2005,
        0x2006,
        0x2007,
        0x2008,
        0x2009,
        0x200A,
        0x200B,
        0x3000,
        0xFEFF,
    }
)


@dataclass(frozen=True)
class _FontFaceNameInfo:
    """Lightweight `name`-table-only metadata for fast cold-start font matching."""

    face_index: int
    qt_family: str
    display_name: str
    style: str
    selector: str
    file_path: str
    source: str
    exact_names: frozenset[str]
    stem_norm: str


def _extract_face_name_info(tt: TTFont, file_path: Path, source: str, face_index: int = 0) -> _FontFaceNameInfo:
    name_table = tt.get("name")
    en_family = ""
    zh_family = ""
    style_name = "Regular"
    exact_names: set[str] = set()

    if name_table is not None:
        for rec in name_table.names:
            if rec.nameID not in (1, 2, 16, 17):
                continue
            try:
                val = rec.toUnicode().strip()
            except Exception:
                continue
            if not val:
                continue
            is_cjk_lang = rec.langID in (0x0804, 0x0404, 0x0C04, 0x0411, 0x0412)
            if rec.nameID in (16, 1):
                exact_names.add(val.casefold())
                stripped_val = strip_qt_foundry_brackets(val)
                if stripped_val:
                    exact_names.add(stripped_val.casefold())
                if is_cjk_lang and not zh_family:
                    zh_family = val
                elif rec.langID == 0x0409 and (rec.nameID == 16 or not en_family):
                    en_family = val
                elif not en_family:
                    en_family = val
            elif rec.nameID in (17, 2) and rec.langID == 0x0409:
                style_name = val

    raw_primary = en_family or zh_family or file_path.stem
    qt_family = strip_qt_foundry_brackets(raw_primary)
    display_name = zh_family or raw_primary
    if zh_family and en_family and zh_family != en_family:
        display_name = f"{zh_family} ({en_family})"

    selector = qt_family
    if style_name and style_name.lower() not in ("regular", "normal", "book", "roman"):
        selector = f"{qt_family}::{style_name}"

    if qt_family:
        exact_names.add(qt_family.casefold())
    if display_name:
        exact_names.add(display_name.casefold())

    return _FontFaceNameInfo(
        face_index=face_index,
        qt_family=qt_family,
        display_name=display_name,
        style=style_name,
        selector=selector,
        file_path=str(file_path),
        source=source,
        exact_names=frozenset(exact_names),
        stem_norm=file_path.stem.casefold(),
    )


def _extract_faces_from_ttfont(tt: TTFont, file_path: Path, source: str, face_index: int = 0) -> tuple[list[FontEntry], set[int]]:
    codepoints: set[int] = set()
    try:
        cmap = tt.getBestCmap()
        if cmap:
            q_gids = {cmap.get(0x003F), cmap.get(0xFF1F), ".notdef"}
            q_gids.discard(None)
            has_glyf = ("loca" in tt) and ("glyf" in tt)
            locs = tt["loca"].locations if has_glyf else None
            glyf_tbl = tt["glyf"] if has_glyf else None
            gname_to_id = {g: i for i, g in enumerate(tt.getGlyphOrder())} if has_glyf else {}

            for cp, gname in cmap.items():
                if cp in _WHITESPACE_CPS:
                    codepoints.add(cp)
                    continue
                if not gname or gname == ".notdef":
                    continue
                if cp not in (0x003F, 0xFF1F) and gname in q_gids:
                    continue
                if locs is not None:
                    gid_idx = gname_to_id.get(gname)
                    if gid_idx is not None and (gid_idx + 1) < len(locs):
                        byte_len = int(locs[gid_idx + 1]) - int(locs[gid_idx])
                        # TrueType empty glyph slots (e.g. `文鼎古印体.ttf` `﹁﹂︻︼︵︶︴`, `SoukouMincho` `—·‼⁉`) have 0 bytes / 0 contours
                        if byte_len <= 0:
                            continue
                        if byte_len <= 12 and glyf_tbl is not None:
                            g_obj = glyf_tbl[gname]
                            if g_obj.numberOfContours == 0 and not g_obj.isComposite():
                                continue
                codepoints.add(cp)
    except Exception:
        pass

    supports_cjk = any(0x4E00 <= cp <= 0x9FFF for cp in (0x7684, 0x4E00, 0x662F, 0x6211, 0x4F60) if cp in codepoints)
    if not supports_cjk and codepoints:
        # Fallback check for Japanese/Traditional CJK range
        supports_cjk = any(cp in codepoints for cp in (0x3042, 0x6F22, 0x8A9E, 0x6771))

    name_info = _extract_face_name_info(tt, file_path, source, face_index=face_index)
    entry = FontEntry(
        qt_family=name_info.qt_family,
        display_name=name_info.display_name,
        style=name_info.style,
        selector=name_info.selector,
        file_path=name_info.file_path,
        source=source,
        supports_cjk=supports_cjk,
    )
    return [entry], codepoints


@lru_cache(maxsize=2048)
def _inspect_font_names(file_path_str: str, mtime_ns: int, source: str) -> tuple[_FontFaceNameInfo, ...]:
    _ = mtime_ns
    fp = Path(file_path_str)
    infos: list[_FontFaceNameInfo] = []
    try:
        if fp.suffix.lower() in (".ttc", ".otc"):
            ttc = TTCollection(fp, lazy=True)
            try:
                for idx, font in enumerate(ttc.fonts[:8]):
                    infos.append(_extract_face_name_info(font, fp, source, face_index=idx))
            finally:
                ttc.close()
        else:
            tt = TTFont(fp, lazy=True)
            try:
                infos.append(_extract_face_name_info(tt, fp, source, face_index=0))
            finally:
                tt.close()
    except Exception as exc:
        logger.debug("Skipping unreadable font name table %s: %s", fp, exc)
    return tuple(infos)


@lru_cache(maxsize=2048)
def _inspect_font_faces(
    file_path_str: str,
    mtime_ns: int,
    source: str,
) -> tuple[tuple[FontEntry, frozenset[int]], ...]:
    _ = mtime_ns
    fp = Path(file_path_str)
    faces: list[tuple[FontEntry, frozenset[int]]] = []
    try:
        if fp.suffix.lower() in (".ttc", ".otc"):
            ttc = TTCollection(fp, lazy=True)
            try:
                for idx, font in enumerate(ttc.fonts[:8]):
                    sub_entries, cps = _extract_faces_from_ttfont(font, fp, source, face_index=idx)
                    fcps = frozenset(cps)
                    for e in sub_entries:
                        faces.append((e, fcps))
            finally:
                ttc.close()
        else:
            tt = TTFont(fp, lazy=True)
            try:
                sub_entries, cps = _extract_faces_from_ttfont(tt, fp, source, face_index=0)
                fcps = frozenset(cps)
                for e in sub_entries:
                    faces.append((e, fcps))
            finally:
                tt.close()
    except Exception as exc:
        logger.debug("Skipping unreadable font %s: %s", fp, exc)
    return tuple(faces)


@lru_cache(maxsize=2048)
def _inspect_font_file(file_path_str: str, mtime_ns: int, source: str) -> tuple[tuple[FontEntry, ...], frozenset[int]]:
    faces = _inspect_font_faces(file_path_str, mtime_ns, source)
    if not faces:
        return (), frozenset()
    entries = tuple(e for e, _ in faces)
    all_cps: set[int] = set()
    for _, fcps in faces:
        all_cps.update(fcps)
    return entries, frozenset(all_cps)


def list_available_fonts(
    *,
    include_system: bool = False,
    cjk_only: bool = False,
    query: str = "",
    limit: int = 100,
) -> list[dict[str, Any]]:
    """List fonts in `MTUI_ROOT/fonts/` and optionally system fonts."""
    settings = get_runtime_settings()
    results: list[FontEntry] = []

    if settings.fonts_dir is not None and settings.fonts_dir.is_dir():
        for root, _, files in os.walk(settings.fonts_dir):
            for fname in sorted(files):
                if not fname.lower().endswith(FONT_EXTENSIONS):
                    continue
                fpath = Path(root) / fname
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                entries, _ = _inspect_font_file(str(fpath), st.st_mtime_ns, "project")
                results.extend(entries)

    if include_system:
        for sys_dir in _system_font_dirs():
            try:
                dir_entries = sorted(sys_dir.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for fpath in dir_entries:
                if not fpath.is_file() or not fpath.name.lower().endswith(FONT_EXTENSIONS):
                    continue
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                entries, _ = _inspect_font_file(str(fpath), st.st_mtime_ns, "system")
                results.extend(entries)

    q_norm = unicodedata.normalize("NFKC", query or "").casefold().strip()
    dedup: dict[str, FontEntry] = {}
    for item in results:
        if cjk_only and not item.supports_cjk:
            continue
        if q_norm:
            haystack = unicodedata.normalize(
                "NFKC", f"{item.qt_family} {item.display_name} {Path(item.file_path).name}"
            ).casefold()
            if q_norm not in haystack:
                continue
        key = item.selector.casefold()
        # Project fonts take priority over system fonts
        if key not in dedup or (dedup[key].source != "project" and item.source == "project"):
            dedup[key] = item

    sorted_items = sorted(
        dedup.values(),
        key=lambda e: (0 if e.source == "project" else 1, e.display_name.casefold()),
    )[: max(1, limit)]

    return [
        {
            "font_family": e.qt_family,
            "selector": e.selector,
            "display_name": e.display_name,
            "style": e.style,
            "source": e.source,
            "supports_cjk": e.supports_cjk,
            "file_name": Path(e.file_path).name,
        }
        for e in sorted_items
    ]


@lru_cache(maxsize=512)
def _find_font_codepoints(fonts_dir_str: str, fonts_dir_mtime_ns: int, target_norm: str) -> Optional[frozenset[int]]:
    _ = fonts_dir_mtime_ns
    if not target_norm:
        return None

    with _FONT_LOOKUP_LOCK:
        search_dirs: list[tuple[Path, str]] = []
        if fonts_dir_str:
            fdir = Path(fonts_dir_str)
            if fdir.is_dir():
                search_dirs.append((fdir, "project"))
        for sdir in _system_font_dirs():
            search_dirs.append((sdir, "system"))

        scanned_files: list[tuple[str, int, str, str, tuple[_FontFaceNameInfo, ...]]] = []
        matched_target: Optional[tuple[str, int, str, int]] = None

        # Pass 1a: Exact `qt_family` / `nameID(1, 16)` / `display_name` match (`project` -> `system`)
        for base_dir, src_kind in search_dirs:
            try:
                candidates = list(base_dir.rglob("*")) if src_kind == "project" else list(base_dir.iterdir())
            except OSError:
                continue
            for fp in candidates:
                if not fp.is_file() or not fp.name.lower().endswith(FONT_EXTENSIONS):
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                fp_str = str(fp)
                face_infos = _inspect_font_names(fp_str, st.st_mtime_ns, src_kind)
                scanned_files.append((fp_str, st.st_mtime_ns, src_kind, fp.stem.casefold(), face_infos))
                for fi in face_infos:
                    if target_norm in fi.exact_names:
                        matched_target = (fp_str, st.st_mtime_ns, src_kind, fi.face_index)
                        break
                if matched_target is not None:
                    break
            if matched_target is not None:
                break

        # Pass 1b: Exact `fp.stem` match (`project` -> `system`) over already-scanned name tables
        if matched_target is None:
            for fp_str, mtime_ns, src_kind, stem_norm, face_infos in scanned_files:
                if stem_norm == target_norm and face_infos:
                    matched_target = (fp_str, mtime_ns, src_kind, 0)
                    break

        # Pass 2: Guarded prefix/substring fallback (`len >= 5`, preserving e.g. `HuiwenMincho-Plus` -> `HuiwenMincho-Plus-v2.1`)
        if matched_target is None and len(target_norm) >= 5:
            for fp_str, mtime_ns, src_kind, _stem_norm, face_infos in scanned_files:
                for fi in face_infos:
                    if fi.qt_family.casefold().startswith(target_norm) or target_norm in fi.display_name.casefold():
                        matched_target = (fp_str, mtime_ns, src_kind, fi.face_index)
                        break
                if matched_target is not None:
                    break

        if matched_target is None:
            return None

        m_fp_str, m_mtime_ns, m_src_kind, m_face_idx = matched_target
        _inspect_font_file(m_fp_str, m_mtime_ns, m_src_kind)
        faces = _inspect_font_faces(m_fp_str, m_mtime_ns, m_src_kind)
        if 0 <= m_face_idx < len(faces):
            return faces[m_face_idx][1]
        return faces[0][1] if faces else None


def clear_font_catalog_cache() -> None:
    """Clear in-memory font file and font-family glyph lookup caches."""
    with _FONT_LOOKUP_LOCK:
        _inspect_font_names.cache_clear()
        _inspect_font_faces.cache_clear()
        _inspect_font_file.cache_clear()
        _find_font_codepoints.cache_clear()


def check_missing_glyphs(font_family_or_selector: str, texts: str | Iterable[str]) -> list[str]:
    """Return sorted unique printable characters in ``texts`` missing from the target font's cmap."""
    if not font_family_or_selector:
        return []
    family_only = font_family_or_selector.split("::")[0].strip()
    target_norm = strip_qt_foundry_brackets(family_only).casefold()
    if not target_norm:
        return []

    settings = get_runtime_settings()
    fdir = settings.fonts_dir
    fdir_str = ""
    fdir_mtime_ns = 0
    if fdir is not None and fdir.is_dir():
        try:
            fdir_str = str(fdir)
            fdir_mtime_ns = fdir.stat().st_mtime_ns
        except OSError:
            fdir_str = ""
            fdir_mtime_ns = 0

    with _FONT_LOOKUP_LOCK:
        matched_cps = _find_font_codepoints(fdir_str, fdir_mtime_ns, target_norm)
    if matched_cps is None:
        return []

    combined = texts if isinstance(texts, str) else "".join(texts)
    missing: set[str] = set()
    for ch in combined:
        if ch in ("\n", "\r", "\t", " ", "\u3000"):
            continue
        if unicodedata.category(ch).startswith("C"):
            continue
        if ord(ch) not in matched_cps:
            missing.add(ch)
    return sorted(missing)


def check_region_missing_glyphs(region: dict, default_font_family: str = "") -> list[str]:
    """Check missing glyphs in `region`, honoring per-inline `style.fontFamily` overrides in `translation_rich`."""
    base_ff = str(region.get("font_family") or default_font_family).strip()
    rich = region.get("translation_rich")
    if isinstance(rich, dict) and isinstance(rich.get("blocks"), list):
        missing: set[str] = set()

        def _walk_inlines(nodes: list) -> None:
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                ntype = node.get("type")
                if ntype == "text":
                    txt = str(node.get("text") or "")
                    st = node.get("style") if isinstance(node.get("style"), dict) else {}
                    run_ff = str(st.get("fontFamily") or base_ff).strip()
                    if run_ff and txt:
                        missing.update(check_missing_glyphs(run_ff, txt))
                elif ntype == "tcy":
                    _walk_inlines(node.get("content") or [])
                elif ntype == "ruby":
                    _walk_inlines(node.get("base") or [])
                    _walk_inlines(node.get("text") or [])

        for blk in rich.get("blocks") or []:
            if isinstance(blk, dict):
                _walk_inlines(blk.get("inlines") or [])
        return sorted(missing)

    from .richtext_builder import visible_text_of_region

    vis = visible_text_of_region(region)
    return check_missing_glyphs(base_ff, vis) if (base_ff and vis) else []
