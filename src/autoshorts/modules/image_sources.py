"""Provenance-resolved web image sources.

Every candidate a provider returns carries its use-rights evidence (license +
attribution when the provider exposes it) and contextual-fit evidence (which
distinctive subject token matched). Candidates whose provenance or fit cannot
be established are rejected by the provider itself - no manual curation
downstream.

Providers, in the order configured by IMAGE_PROVIDERS:
- ``commons``: Wikimedia Commons API. License is verified against an
  allowlist of reusable licenses; attribution is collected. Candidates
  without an allowlisted license are rejected.
- ``ddg``: DuckDuckGo image search (no license metadata exists there).
  Stock-agency domains (which serve watermarked previews) are blocked, and
  the result title must prove contextual fit against the query (a
  short-subject re-query is judged against that short query, see
  ``short_subject_query``).
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests

from .logging_system import log

# Stock agencies serve watermarked previews; a watermark is proof the license
# was NOT resolved, so these hosts are never acceptable sources.
WATERMARKED_AGENCY_DOMAINS: set[str] = {
    "alamy",
    "gettyimages",
    "getty",
    "shutterstock",
    "dreamstime",
    "istockphoto",
    "istock",
    "123rf",
    "depositphotos",
    "vectorstock",
    "agefotostock",
    "stock.adobe",
    "adobe.stock",
    "canstockphoto",
    "pinterest",
    "ftcdn",  # Adobe Stock's CDN (as1.ftcdn.net etc.)
}

# Reusable licenses accepted from Commons (normalized, see _normalize_license).
_ALLOWED_LICENSES = {
    "cc0",
    "public domain",
    "cc by 1.0",
    "cc by 2.0",
    "cc by 2.5",
    "cc by 3.0",
    "cc by 4.0",
    "cc by-sa 1.0",
    "cc by-sa 2.0",
    "cc by-sa 2.5",
    "cc by-sa 3.0",
    "cc by-sa 4.0",
}

_FIT_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "para",
    "com",
    "uma",
    "um",
    "das",
    "dos",
    "que",
    "por",
    "nos",
    "nas",
    "sobre",
    "contra",
    "entre",
    "apos",
    "até",
    "mais",
    "menos",
    "novo",
    "nova",
}

_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9]+")

_COMMONS_API = "https://commons.wikimedia.org/w/api.php"


@dataclass
class SourceCandidate:
    url: str
    provider: str
    fit_evidence: str
    license: str | None = None
    attribution: str | None = None
    title: str = ""
    extra: dict = field(default_factory=dict)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _normalize_license(raw: str) -> str:
    text = _TAG_RE.sub(" ", html.unescape(raw or "")).strip()
    text = re.sub(r"\s+", " ", text)
    # Commons variants: "CC BY-SA 4.0", "Cc-by-sa-4.0", "CC0", "Public domain"
    text = text.replace("Attribution", "CC BY").replace("ShareAlike", "SA")
    text = re.sub(r"[-_]", " ", text.casefold())
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\bcc\b", "cc", text)
    text = re.sub(r"\bby sa\b", "by-sa", text)
    text = re.sub(r"(\d) (\d)", r"\1.\2", text)  # "4 0" -> "4.0"
    return text.strip()


def _license_url(license_name: str) -> str:
    """Canonical license text URL for a normalized allowed license name."""
    m = re.fullmatch(r"cc (by|by-sa) (\d\.\d)", license_name)
    if m:
        return f"https://creativecommons.org/licenses/{m.group(1)}/{m.group(2)}/"
    if license_name == "cc0":
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    return ""


def distinctive_tokens(text: str) -> set[str]:
    """Long, content-bearing tokens - the ones that prove contextual fit."""
    return {
        tok
        for tok in _WORD_RE.findall(_normalize(text))
        if len(tok) >= 4 and tok not in _FIT_STOPWORDS
    }


# Words marking data graphics, not photos: a standings table or infographic
# can share every query token yet contradict the subject (wrong season,
# wrong entity) - fail closed on them from every provider.
_DATA_GRAPHIC_WORDS = {
    "tabela",
    "classificacao",
    "standings",
    "infographic",
    "infografico",
    "chart",
    "diagram",
    "bracket",
    "mapa",
    "map",
    "table",
    "tabelas",
    "points",
    "pontos",
    "ranking",
    "scoreboard",
    "statistics",
    "stats",
    "season",
    "temporada",
    "logo",
    "crest",
    "escudo",
}


_GENERIC_QUERY_WORDS = {
    "photo",
    "image",
    "picture",
    "pic",
    "new",
    "old",
    "official",
    "best",
    "top",
    "home",
}
_NUM_RE = re.compile(r"\d+")

# Style/framing words name how a photo looks, not what it shows, so they must
# never become the retry's subject tokens. Excluded ONLY inside
# short_subject_query (retry-local); fit_evidence and strict-mode behavior are
# untouched.
_AESTHETIC_QUERY_WORDS = {
    "wide",
    "shot",
    "cinematic",
    "dramatic",
    "aerial",
    "view",
    "ultra",
    "4k",
    "photography",
    "style",
    "night",
    "close",
    "closeup",
}


def _entity_tokens(text: str) -> set[str]:
    """Every content token incl. short words and numbers (42, 2012, car)."""
    return {
        tok
        for tok in _WORD_RE.findall(_normalize(text))
        if tok not in _FIT_STOPWORDS
        and tok not in _GENERIC_QUERY_WORDS
        and (len(tok) >= 3 or tok.isdigit())
    }


_ANY_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def short_subject_query(query: str, max_tokens: int = 3) -> str:
    """First distinctive subject tokens of a prompt, in prompt order.

    A long scene prompt ("Flamengo vs Grêmio Maracanã 2026 Brasileirão 34ª
    rodada") is never a real photo's title, so the searcher may re-query DDG
    with just the tokens that identify the subject ("Flamengo Grêmio
    Maracanã"). The same distinctive-token/generic-word rules as fit_evidence
    decide what is subject-bearing, plus aesthetic style words ("wide shot",
    "cinematic"), which describe the look, not the subject. Fit evidence for
    such a retry is then evaluated against this short query, so relevance is
    proven against the subject itself - never waived."""
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _ANY_WORD_RE.finditer(query or ""):
        original = match.group(0)
        tok = _normalize(original)
        if (
            len(tok) >= 4
            and tok not in _FIT_STOPWORDS
            and tok not in _GENERIC_QUERY_WORDS
            and tok not in _AESTHETIC_QUERY_WORDS
            and tok not in seen
        ):
            seen.add(tok)
            tokens.append(original)
            if len(tokens) >= max_tokens:
                break
    return " ".join(tokens)


_PAIR_SEPARATORS = {"vs", "versus", "x", "contra", "×"}
_PAIR_IGNORE_WORDS = {
    "estadio",
    "maracana",
    "arena",
    "parque",
    "stadium",
    "nubank",
    "brasileirao",
    "campeonato",
    "copa",
    "liga",
    "rodada",
    "temporada",
    "final",
    "decisao",
    "classificacao",
    "tabela",
    "grupo",
}
_PAIR_SEPARATOR_RE = re.compile(r"[^\W_]+|×", re.UNICODE)


def _eligible_pair_words(text: str) -> list[str]:
    """Eligible lexical words on one side of a pair, ignoring venues, style,
    league and other non-subject words. Heuristic only: it counts every
    eligible lexical word regardless of capitalization (not universal team
    recognition), so lowercase subjects are recovered and multiple eligible
    words make the side ambiguous. Used to find the single subject and to
    detect ambiguity."""
    result: list[str] = []
    seen: set[str] = set()
    for match in _ANY_WORD_RE.finditer(text or ""):
        original = match.group(0)
        tok = _normalize(original)
        if (
            len(tok) < 4
            or not tok.isalpha()
            or tok in _FIT_STOPWORDS
            or tok in _GENERIC_QUERY_WORDS
            or tok in _AESTHETIC_QUERY_WORDS
            or tok in _PAIR_IGNORE_WORDS
            or not original
        ):
            continue
        if tok in seen:
            continue
        seen.add(tok)
        result.append(original)
    return result


def _pair_side_subject(text: str) -> str | None:
    """The single eligible subject word on one side of an explicit pair."""
    subjects = _eligible_pair_words(text)
    if len(subjects) != 1:
        return None
    return subjects[0]


def _is_ambiguous_pair(query: str) -> bool:
    seps = [
        m
        for m in _PAIR_SEPARATOR_RE.finditer(query or "")
        if _normalize(m.group(0)) in _PAIR_SEPARATORS
    ]
    if len(seps) != 1:
        return len(seps) > 1
    left_text = (query or "")[: seps[0].start()]
    right_text = (query or "")[seps[0].end() :]
    left_subjects = _eligible_pair_words(left_text)
    right_subjects = _eligible_pair_words(right_text)
    return len(left_subjects) >= 2 or len(right_subjects) >= 2


def explicit_pair_subject(query: str) -> tuple[str, str] | None:
    """Team-like subject token on each side of an explicit pair.

    The subject detection is the conservative eligible-word heuristic in
    ``_eligible_pair_words`` (not universal team recognition), so unknown/short
    subjects are not recovered. Returns None for prompts without exactly one
    unambiguous pair."""
    if _is_ambiguous_pair(query):
        return None
    seps = [
        m
        for m in _PAIR_SEPARATOR_RE.finditer(query or "")
        if _normalize(m.group(0)) in _PAIR_SEPARATORS
    ]
    if len(seps) != 1:
        return None
    match = seps[0]
    left = _pair_side_subject((query or "")[: match.start()])
    right = _pair_side_subject((query or "")[match.end() :])
    if left and right and _normalize(left) != _normalize(right):
        return left, right
    return None


def retry_subject_query(query: str, max_tokens: int = 3) -> str:
    """Retry query that keeps both sides of an explicit pair.

    First-N truncation otherwise drops the opponent when the separator is
    not among the earliest tokens ("Flamengo Maracanã celebration vs Grêmio"
    would retry as "Flamengo Maracanã celebration" and admit a photo of a
    different opponent). When a pair is present, keep the left entity plus
    the best existing contextual token and the opponent; a pair that cannot fit
    in max_tokens fails closed. Subject detection is the conservative
    eligible-word heuristic (not universal team recognition). If an explicit
    separator is present but the pair cannot be resolved (unknown/short/
    ambiguous subjects), fail closed with an empty retry query rather
    than falling back to the unpaired short query."""
    short = short_subject_query(query, max_tokens)
    seps = [
        m
        for m in _PAIR_SEPARATOR_RE.finditer(query or "")
        if _normalize(m.group(0)) in _PAIR_SEPARATORS
    ]
    has_explicit_separator = bool(seps)
    if _is_ambiguous_pair(query):
        return ""
    pair = explicit_pair_subject(query)
    if pair is None:
        # Any explicit separator makes this a (possibly unresolved) pair
        # prompt: fail closed instead of falling back to the unpaired short
        # query, which would silently drop the opponent.
        if has_explicit_separator:
            return ""
        # No-separator (descriptive) prompt: the retry's short query must
        # still carry every eligible subject word of the full prompt. A
        # short query that drops an eligible subject (e.g. an opponent) would
        # admit a photo of the wrong entity, so fail closed instead.
        eligible = _eligible_pair_words(query)
        short_tokens = {_normalize(tok) for tok in short.split()}
        if any(_normalize(word) not in short_tokens for word in eligible):
            return ""
        return short
    left, right = pair
    needed = {_normalize(left), _normalize(right)}
    if len(needed) > max_tokens:
        return ""
    tokens = short.split()
    present = {_normalize(tok) for tok in tokens}
    if needed <= present:
        return short
    left_original = next(
        (tok for tok in tokens if _normalize(tok) == _normalize(left)), left
    )
    context = [
        tok
        for tok in tokens
        if _normalize(tok) not in needed and tok and tok[:1].isupper()
    ]
    result = [left_original, *context[: max_tokens - len(needed)]]
    result.append(right)
    return " ".join(result[:max_tokens])


_MONTH_WORDS = frozenset(
    """janeiro fevereiro marco abril maio junho julho agosto setembro outubro
    novembro dezembro january february march april may june july august
    september october november december enero febrero mayo junio julio
    septiembre octubre noviembre diciembre""".split()
)


_SCORE_RE = re.compile(r"^\d{1,2}\s*[-x\u00d7:]\s*\d{1,2}$", re.IGNORECASE)
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}(?:[/-](?:19|20)?\d{2})?$")
_DATE_CONNECTORS = frozenset({"de", "of"})
_ORDINAL_RE = re.compile(r"^\d+(?:[\u00aa\u00ba\u00b0]|st|nd|rd|th)$", re.IGNORECASE)


def entity_web_query(query: str) -> str:
    """Entity-only form of a generated web query: no scores, dates or years.

    The generated scene query ("Flamengo Palmeiras 1-1 21 novembro 2026")
    asks for a photo whose title repeats the score and date, which real photo
    titles almost never do, so every candidate is wiped and a run with the AI
    fallback off aborts. Only date-like tokens are dropped: scores ("1-1",
    "3x0"), years and seasons ("2026", "2025/26"), ordinals ("34a"), month
    words and the day number right before or after a month. Other digit
    tokens are names and stay ("Schalke 04", "Mainz 05", "Formula 1"). The number gates are NOT
    relaxed: a query without those numbers still rejects any candidate title
    that states a year, score or edition (fit_evidence and
    has_contradictory_number). Returns the original query when nothing would
    be left."""
    words = (query or "").split()
    norm = [_normalize(w.strip(".,;:()")) for w in words]
    is_month = [n in _MONTH_WORDS for n in norm]
    drop = [False] * len(words)
    for i, word in enumerate(words):
        bare = word.strip(".,;:()")
        if is_month[i] or _SCORE_RE.match(bare) or _ORDINAL_RE.match(bare):
            drop[i] = True
        elif _YEAR_RE.match(bare):
            drop[i] = True
        elif bare.isdigit() and len(bare) <= 2:
            near_month = (
                (i > 0 and is_month[i - 1])
                or (i + 1 < len(words) and is_month[i + 1])
                # "21 de novembro", "novembro de 21"
                or (
                    i + 2 < len(words)
                    and norm[i + 1] in _DATE_CONNECTORS
                    and is_month[i + 2]
                )
                or (i > 1 and norm[i - 1] in _DATE_CONNECTORS and is_month[i - 2])
            )
            if near_month or (i > 0 and norm[i - 1] in {"dia", "day"}):
                drop[i] = True
            # Portuguese score "1 a 1"
            if (
                i + 2 < len(words)
                and norm[i + 1] == "a"
                and words[i + 2].strip(".,;:()").isdigit()
                and len(words[i + 2].strip(".,;:()")) <= 2
            ):
                drop[i] = drop[i + 1] = drop[i + 2] = True
    # Drop the connector left dangling next to a dropped date part.
    for i in range(len(words)):
        if norm[i] in _DATE_CONNECTORS and (
            (i > 0 and drop[i - 1]) or (i + 1 < len(words) and drop[i + 1])
        ):
            drop[i] = True
    kept = [w for w, d in zip(words, drop, strict=True) if not d]
    result = " ".join(kept).strip()
    return result or (query or "")


def context_query_from_subject(subject: str | None, max_names: int = 2) -> str:
    """Name-only context query from the video subject: the leading capitalized
    words with dates and scores removed ("Flamengo campeao brasileiro 2026"
    gives "Flamengo"). Empty when the subject names nothing."""
    names = [
        word.strip(".,;:()")
        for word in entity_web_query(subject or "").split()
        if word[:1].isupper() and not any(ch.isdigit() for ch in word)
    ]
    return " ".join(names[:max_names])


def has_contradictory_number(full_query: str, title: str) -> bool:
    """True when the title states a number the full prompt does not contain.

    The same rule shape as fit_evidence's number-contradiction check, but
    keyed on the FULL original query: the short-subject retry query carries
    no numbers, so a retried title's wrong year, score or edition would
    otherwise pass unnoticed. Applied unconditionally (even a numberless
    prompt pins the scene - any dated title contradicts it); titles with no
    numbers never contradict, since a generic team/venue illustration is
    permitted."""
    query_numbers = set(_NUM_RE.findall(_normalize(full_query)))
    title_numbers = set(_NUM_RE.findall(_normalize(title)))
    return bool(title_numbers - query_numbers)


def fit_evidence(query: str, title: str, context: str = "") -> str | None:
    """Proof of contextual fit, or None when the candidate is ambiguous.

    The candidate must cover EVERY distinctive token of the query (long,
    content-bearing words) and EVERY query number (short scores included): two
    shared words never admit a different subject (Jaguar car vs jaguar eel).
    Generic/filler query words (photo, official, home) are not required. Any
    number in the candidate that the query does not contain is a contradictory
    attribute (season, rank, score) and rejects it. A one-token query needs the
    token in the TITLE. URL text is never evidence. Text alone cannot prove
    what the pixels show; the searcher still keeps unverified images behind the
    rights/verification gate.
    """
    title_and_context = f"{title} {context}"
    if distinctive_tokens(title_and_context) & _DATA_GRAPHIC_WORDS:
        return None
    query_tokens = distinctive_tokens(query) - _GENERIC_QUERY_WORDS
    query_tokens |= {tok for tok in _entity_tokens(query) if tok.isdigit()}
    if not query_tokens:
        return None
    query_numbers = set(_NUM_RE.findall(_normalize(query)))
    candidate_numbers = set(_NUM_RE.findall(_normalize(title_and_context)))
    candidate_tokens = _entity_tokens(title_and_context) | candidate_numbers
    if not query_tokens <= candidate_tokens:
        return None
    if not query_numbers <= candidate_numbers:
        return None
    if query_numbers and candidate_numbers - query_numbers:
        return None
    if len(query_tokens) == 1:
        token = next(iter(query_tokens))
        if token not in _entity_tokens(title):
            return None
    return ",".join(sorted(query_tokens))


_NAMED_COMPETITIONS = {
    "brasileirao": re.compile(r"\b(?:brasileirao|campeonato brasileiro)\b"),
    "copa-do-brasil": re.compile(r"\b(?:copa do brasil|copa rei)\b"),
    "club-world-cup": re.compile(r"\b(?:mundial de clubes|club world cup)\b"),
}


def _named_competitions(text: str) -> set[str]:
    normalized = _normalize(text)
    return {
        name
        for name, pattern in _NAMED_COMPETITIONS.items()
        if pattern.search(normalized)
    }


def context_asset_rejection(
    scene: str, subject: str, title: str, url: str
) -> str | None:
    """Exclude video thumbnails and positive competition conflicts in this tier."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return "invalid candidate URL"
    if host in {"i.ytimg.com", "img.youtube.com"} and parts.path.startswith(
        ("/vi/", "/vi_webp/")
    ):
        return "video thumbnail is not an editorial photo"
    expected = _named_competitions(scene) or _named_competitions(subject)
    stated = _named_competitions(title)
    if len(expected) == 1 and stated and expected.isdisjoint(stated):
        return "candidate title names a different competition"
    return None


def is_agency_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").casefold()
    return any(agency in host for agency in WATERMARKED_AGENCY_DOMAINS)


def search_commons(
    query: str, *, limit: int = 5, min_width: int = 720, min_height: int = 720
) -> list[SourceCandidate]:
    """License-verified candidates from Wikimedia Commons."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": "6",
        "gsrlimit": str(limit * 2),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    }
    try:
        resp = requests.get(
            _COMMONS_API,
            params=params,
            timeout=20,
            headers={"User-Agent": "autoshorts/1.0 (license-verified image search)"},
        )
        data = resp.json()
    except Exception as e:
        log(f"Commons search failed: {e}", "WARNING")
        return []
    candidates: list[SourceCandidate] = []
    for page in (data.get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("url") or ""
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        if (info.get("width") or 0) < min_width or (
            info.get("height") or 0
        ) < min_height:
            continue
        meta = info.get("extmetadata") or {}
        license_raw = (meta.get("LicenseShortName") or {}).get("value") or ""
        license_name = _normalize_license(license_raw)
        if license_name not in _ALLOWED_LICENSES:
            continue
        title = page.get("title") or ""
        description = _TAG_RE.sub(
            " ", html.unescape((meta.get("ImageDescription") or {}).get("value") or "")
        )
        categories = _TAG_RE.sub(
            " ", html.unescape((meta.get("Categories") or {}).get("value") or "")
        )
        evidence = fit_evidence(query, title, f"{description} {categories}")
        if evidence is None:
            continue
        # A title alone is cheap to stuff with keywords. Positive subject
        # evidence needs a SECOND, independent metadata field (the uploader's
        # description/categories) that also covers the whole query.
        if fit_evidence(query, "", f"{description} {categories}") is None:
            continue
        artist = _TAG_RE.sub(
            " ", html.unescape((meta.get("Artist") or {}).get("value") or "")
        ).strip()
        attribution = f"{artist}, {license_raw}" if artist else license_raw
        license_url = (meta.get("LicenseUrl") or {}).get("value") or _license_url(
            license_name
        )
        candidates.append(
            SourceCandidate(
                url=url,
                provider="commons",
                license=license_raw,
                attribution=attribution,
                fit_evidence=evidence,
                title=title,
                extra={
                    "source_page": info.get("descriptionurl") or "",
                    "creator": artist,
                    "license_url": license_url,
                },
            )
        )
        if len(candidates) >= limit:
            break
    log(f"Commons '{query[:50]}': {len(candidates)} license-verified candidates")
    return candidates


def filter_ddg_results(query: str, results: list[dict]) -> list[SourceCandidate]:
    """DDG results with agency domains and ambiguous fit removed."""
    candidates: list[SourceCandidate] = []
    for result in results:
        url = result.get("image") or ""
        page = result.get("url") or result.get("source") or ""
        title = result.get("title") or ""
        if not url:
            continue
        if is_agency_host(url) or is_agency_host(page):
            continue
        # Fit from the title only: URL/path tokens are not evidence (a page
        # about the query can host a completely unrelated image).
        evidence = fit_evidence(query, title)
        if evidence is None:
            continue
        candidates.append(
            SourceCandidate(
                url=url,
                provider="ddg",
                license=None,  # DDG exposes no license metadata
                attribution=None,
                fit_evidence=evidence,
                title=title,
            )
        )
    return candidates
