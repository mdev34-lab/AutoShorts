import json
import re
import time
from typing import Any

import requests  # type: ignore[import-untyped]

from .config import (
    API_KEY,
    API_TEXT_MAX_ATTEMPTS,
    API_TEXT_MAX_TOKENS,
    API_TIMEOUT_TEXT,
    API_TIMEOUT_TEXT_TOTAL,
    API_URL,
    MODEL_TEXT,
    SCRIPT_REQUIRE_GROUNDED,
)
from .logging_system import log
from .utils import strip_markdown
from .web_search import WebSearcher

FALLBACK_PARAGRAPHS: list[str] = []


# Recognize the observed malformed verb, not arbitrary written languages.
_NARRATION_CORRUPTION = re.compile(
    r"(?:\u4fdd\u8bc1(?:\s*[,;]\s*|\s+)\u4fdd\u8bc1(?:\s*[,;]\s*|\s+)\u4fdd\u8bc1"
    r"|\u4fdd\u8bc1(?:iko|iu)\b)",
    re.IGNORECASE,
)


def strip_observed_narration_corruption(text: str) -> str:
    """Remove only the known malformed sequence from legacy captions."""
    return _NARRATION_CORRUPTION.sub(" ", text)


def has_observed_narration_corruption(paragraphs: list[str]) -> bool:
    return any(
        _NARRATION_CORRUPTION.search(p) for p in paragraphs if isinstance(p, str)
    )


class TotalDeadlineExceeded(requests.RequestException):
    """Total wall-clock deadline for one API call was exceeded mid-response."""


def _post_with_deadline(
    url: str,
    *,
    headers: dict,
    payload: dict,
    connect_timeout: float = 10,
    read_timeout: float,
    total_deadline: float,
    absolute_deadline: float | None = None,
) -> bytes:
    """POST and read the full body, aborting once ``total_deadline`` seconds pass.

    requests' ``timeout`` only bounds connecting and the gap *between* bytes,
    so a response that keeps trickling one byte at a time can run forever
    without ever timing out (observed 2026-11-17: a render slept 59 minutes on
    recv and produced zero artifacts). urllib3's ``read(n)`` blocks until n
    bytes arrive or the stream ends, so the body is consumed one byte at a
    time and the wall-clock deadline is checked between socket reads; the
    worst-case overshoot is one ``read_timeout``. (Closing the response from
    another thread does not reliably interrupt a blocked recv on Linux.)
    """
    budget = total_deadline
    if absolute_deadline is not None:
        # Cap connect and header waits too, so the whole attempt (not just
        # the streamed phase) stays inside the caller's overall deadline.
        budget = min(total_deadline, absolute_deadline - time.monotonic())
    budget = max(budget, 0.001)
    response: requests.Response | None = None
    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=(min(connect_timeout, budget), min(read_timeout, budget)),
            stream=True,
        )
        response.raise_for_status()
        deadline = time.monotonic() + total_deadline
        if absolute_deadline is not None:
            # Cap the streamed phase at the caller's overall deadline so
            # retries stay bounded end to end, not just per attempt.
            deadline = min(deadline, absolute_deadline)
        chunks: list[bytes] = []
        for chunk in response.iter_content(chunk_size=1):
            chunks.append(chunk)
            if time.monotonic() > deadline:
                raise TotalDeadlineExceeded(
                    f"total deadline of {total_deadline}s exceeded "
                    f"(read timeout {read_timeout}s is only inter-byte)"
                )
        return b"".join(chunks)
    finally:
        if response is not None:
            response.close()


def _retry_after_present(error: requests.HTTPError) -> bool:
    """True when the provider attached an explicit Retry-After throttle signal."""
    headers = getattr(error.response, "headers", None) or {}
    return bool(headers.get("Retry-After"))


def _explicit_stop_reason(body: bytes) -> str | None:
    """Detect explicit provider stop signals carried on HTTP 200 bodies.

    Gateways in front of OpenAI-compatible endpoints can answer challenges
    and hard refusals with a 200 HTML page or a JSON error object; both must
    stop the call instead of being retried as transient parse failures. Only
    the error type/code is reported, never the provider's message text.
    """
    stripped = body.lstrip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        if stripped[:1] == b"<":
            return "HTML challenge/error page instead of JSON"
        return None
    if isinstance(data, dict) and "choices" not in data and "error" in data:
        error = data.get("error")
        kind = "unknown"
        if isinstance(error, dict):
            kind = str(error.get("type") or error.get("code") or "unknown")
        return f"provider error response (type={kind})"
    return None


class ScriptGenerator:
    """Unified script generation using Pollinations API.

    When web_search is enabled, uses a two-step approach:
      Step 1 — generate verification search queries + title (draft is a byproduct)
      Step 2 — search the web, then generate the final script grounded in results
    """

    def __init__(self, web_search: bool = True, custom_instructions: str | None = None):
        self.api_url = API_URL
        self.api_key = API_KEY
        self.model = MODEL_TEXT
        self.web_search = web_search
        self.custom_instructions = custom_instructions
        self.searcher = WebSearcher() if web_search else None
        self.generated_title: str | None = None
        # Provenance of the most recent script (issue #36): True when it came
        # from the path that supplied web search context; False for an
        # ungrounded fallback draft (or web search was disabled); None when
        # no script has been produced yet or every path failed.
        self.last_script_grounded: bool | None = None

    def _tone_instructions(self) -> str:
        base = (
            "TONE: Curiosity-driven, narrative, engaging. "
            "Write like a storyteller uncovering a fascinating truth \u2014 "
            "never like Wikipedia or a corporate press release.\n"
            "FIRST SENTENCE: Drop the viewer right into the action \u2014 "
            "the goal, the controversy, the fact itself. "
            "NO: 'Prepare-se', 'Voc\u00ea sabia', rhetorical questions. "
            "Never waste the first 2 seconds on setup.\n"
            "STRUCTURE: Hook (the fact itself) \u2192 Context \u2192 Revelation \u2192 Strong conclusion\n"
            "FORBIDDEN: Legal names (Ltda, S.A.), addresses, city/state abbreviations. "
            "NO corporate language.\n"
            "FORBIDDEN: Hyperboles, exaggerated claims, 'designed by a god', "
            "'you won't believe', 'shocking truth' \u2014 these sound fake.\n"
            "PACING: Vary sentence length. One idea per sentence, one beat per "
            "paragraph \u2014 never open two paragraphs the same way.\n"
            "SPOKEN LANGUAGE: Write for the ear, not the page \u2014 short, direct "
            "sentences a person would actually say out loud. Prefer concrete "
            "names and numbers over generic qualifiers ('significativo', "
            "'impressionante', 'not\u00e1vel' alone say nothing).\n"
            "NEVER sound like a news reader: no bureaucratic openers "
            "('Recent developments', 'has drawn attention', 'is a topic that'), "
            "no meta-commentary about the video itself.\n"
        )
        if self.custom_instructions:
            base += f"\nADDITIONAL USER INSTRUCTIONS: {self.custom_instructions}\n"
        return base

    def _reset_script_provenance(self) -> None:
        self.generated_title = None
        self.last_script_grounded = None

    @staticmethod
    def _refuse_ungrounded() -> bool:
        if SCRIPT_REQUIRE_GROUNDED:
            log(
                "Script refused: no web-grounded narration available "
                "(SCRIPT_REQUIRE_GROUNDED=1)",
                "ERROR",
            )
            return True
        return False

    def _mark_ungrounded(self) -> None:
        self.last_script_grounded = False
        log(
            "Script provenance: not web-grounded; do not present as verified", "WARNING"
        )

    # ── Public API ──────────────────────────────────────────────────────

    def generate_script(self, subject: str) -> list:
        """Generate script from subject. Searches web first, then generates grounded script."""
        self._reset_script_provenance()
        log("Generating script...")

        tone_block = self._tone_instructions()

        if not self.web_search or not self.searcher or not subject:
            if self._refuse_ungrounded():
                return []
            script = self._make_text_api_call(
                tone_block + _SYSTEM_PROMPT_SINGLE,
                _user_prompt_single(subject, ""),
            )
            self.generated_title = self._generate_title_from_script(script, subject)
            if script:
                self._mark_ungrounded()
            return script

        # Step 1: generate independent search queries (NOT from draft — avoids circular hallucination)
        log("Step 1: generating independent search queries...")
        queries = self._generate_search_queries(subject)

        # Step 2: search the web with neutral queries
        results = self.searcher.search_with_queries(queries)

        # Step 3: generate script grounded in search results
        if results:
            context = self.searcher.format_context(results[:15])
            log("Step 2: generating script with search context...")
            script = self._make_text_api_call(
                tone_block + _SYSTEM_PROMPT_SINGLE,
                _user_prompt_single(subject, context),
            )
            cleaned = self._validate_paragraphs(script)
            script = self._ensure_paragraph_count(cleaned, 5)
            if script:
                log("Script generated with web sources", "SUCCESS")
                # Step 4: post-generation fact verification
                script = self._verify_factual_claims(script, subject)
                if script:
                    self.generated_title = self._generate_title_from_script(
                        script, subject
                    )
                    log("Script verified", "SUCCESS")
                    self.last_script_grounded = True
                    return script
                log("Script discarded: fact verification failed closed", "ERROR")

            # Try to repair instead of full regeneration
            repair = self._repair_paragraphs(cleaned, subject, 5)
            if repair and len(repair) >= 3:
                log("Script repaired after validation", "SUCCESS")
                script = self._verify_factual_claims(repair, subject)
                if script:
                    self.generated_title = self._generate_title_from_script(
                        script, subject
                    )
                    log("Script verified", "SUCCESS")
                    self.last_script_grounded = True
                    return script
                log("Repair discarded: fact verification failed closed", "ERROR")

            log("Script generation with context failed or produced filler", "WARNING")
        else:
            log("No search results for grounding", "WARNING")

        # Fallback: generate draft for title + fallback content
        if self._refuse_ungrounded():
            return []
        log("Generating draft as fallback...", "WARNING")
        draft_data = self._generate_draft(subject, num_paragraphs=5)
        self.generated_title = draft_data.get("title") or None
        draft = draft_data.get("draft") or []
        draft = self._validate_paragraphs(draft)
        draft = self._ensure_paragraph_count(draft, 5)
        if draft:
            self._mark_ungrounded()
            return draft

        log("All script generation paths failed", "ERROR")
        return []

    def generate_script_from_metadata(self, meta_title: str, description: str) -> list:
        """Generate script from YouTube video title and description."""
        self._reset_script_provenance()
        if self._refuse_ungrounded():
            return []
        log("Generating script from video metadata...")
        desc = description[:1000] if description else ""
        combined_content = f"Title: {meta_title}\n\nDescription: {desc}"
        tone_block = self._tone_instructions()
        script = self._make_text_api_call(
            tone_block + _SYSTEM_PROMPT_METADATA,
            _user_prompt_metadata(combined_content),
        )
        self.generated_title = self._generate_title_from_script(script, meta_title)
        if script:
            self._mark_ungrounded()
        return script

    def generate_script_with_prompts(self, subject: str) -> tuple:
        """Generate script paragraphs. Searches web first, then generates grounded script."""
        self._reset_script_provenance()
        log(f"Generating script paragraphs for: {subject}...")

        if not self.web_search or not self.searcher or not subject:
            if self._refuse_ungrounded():
                return [], []
            paragraphs, prompts = self._generate_script_with_prompts_single(subject)
            self.generated_title = self._generate_title_from_script(paragraphs, subject)
            if paragraphs:
                self._mark_ungrounded()
            return paragraphs, prompts

        # Step 1: generate independent search queries (NOT from draft)
        log("Step 1: generating independent search queries...")
        queries = self._generate_search_queries(subject)

        # Step 2: search the web with neutral queries
        results = self.searcher.search_with_queries(queries)

        # Step 3: generate script grounded in search results
        if results:
            context = self.searcher.format_context(results[:15])
            log("Step 2: generating script with search context...")
            paragraphs = self._generate_script_with_context(subject, context)
            if paragraphs:
                cleaned = self._validate_paragraphs(paragraphs)
                paragraphs = self._ensure_paragraph_count(cleaned, 7)
                if paragraphs:
                    log("Script generated with web sources", "SUCCESS")
                    paragraphs = self._verify_factual_claims(paragraphs, subject)
                    if paragraphs:
                        self.generated_title = self._generate_title_from_script(
                            paragraphs, subject
                        )
                        log("Script verified", "SUCCESS")
                        self.last_script_grounded = True
                        return paragraphs, []
                    log("Script discarded: fact verification failed closed", "ERROR")

                # Try to repair instead of full regeneration
                repair = self._repair_paragraphs(cleaned, subject, 7)
                if repair and len(repair) >= 3:
                    log("Script repaired after validation", "SUCCESS")
                    paragraphs = self._verify_factual_claims(repair, subject)
                    if paragraphs:
                        self.generated_title = self._generate_title_from_script(
                            paragraphs, subject
                        )
                        self.last_script_grounded = True
                        return paragraphs, []
                    log("Repair discarded: fact verification failed closed", "ERROR")

            log("Script generation with context failed or produced filler", "WARNING")
        else:
            log("No search results for grounding", "WARNING")

        # Fallback to draft
        if self._refuse_ungrounded():
            return [], []
        log("Generating draft as fallback...", "WARNING")
        draft_data = self._generate_draft(subject, num_paragraphs=7)
        self.generated_title = draft_data.get("title") or None
        draft = draft_data.get("draft") or []
        draft = self._validate_paragraphs(draft)
        draft = self._ensure_paragraph_count(draft, 7)
        if draft:
            self._mark_ungrounded()
            return draft, []

        log("All script generation paths failed", "ERROR")
        return [], []

    def generate_image_prompts_from_script(
        self, paragraphs: list, num_images: int
    ) -> list[dict]:
        """Generate paired image prompts (web query + AI prompt) based on script.

        Returns list of dicts: [{"web_query": "...", "ai_prompt": "..."}, ...]
        """
        log(f"Generating {num_images} paired image prompts based on script...")
        script_text = " ".join(paragraphs)
        system_prompt = f"""
        Output ONLY a JSON object with one key:
        'images': Array of {num_images} objects, each with:
          - 'web_query': short (3-8 word) search query for finding REAL photos on the web.
            CRITICAL: Include context qualifiers like league/country, team name, event name.
            Do NOT put scores, dates, months or years in 'web_query': photo titles almost
            never repeat them, so the search finds nothing. Use only names (teams, players,
            stadiums, trophies).
            NEVER use a generic descriptor alone (e.g. "jogador comemorando") without the team/league context.
            Example: "Corinthians Neo Quimica Arena torcida" instead of "stadium crowd".
            Use concrete nouns and the specific subject from the story.
            NO descriptive adjectives, NO filler words.
          - 'ai_prompt': detailed English prompt for an AI image generator.
            Cinematic, dramatic lighting, ultra detailed, 4k photography style.
            Describe a specific scene matching the story.
        """
        user_prompt = f"Create {num_images} image pairs (web query + AI prompt) for this story: {script_text}"
        data = self._make_json_api_call(system_prompt, user_prompt)
        return data.get("images", [])

    # ── Two-pass helpers ─────────────────────────────────────────────────

    def _generate_draft(self, subject: str, num_paragraphs: int = 5) -> dict:
        """Pass 1: generate draft script + verification queries + title."""
        tone_block = self._tone_instructions()
        system_prompt = (
            f"You are a YouTube Shorts scriptwriter. Output ONLY valid JSON with these exact keys:\n"
            f'1. "draft": Array of {num_paragraphs} strings (PT-BR), each 1-2 short sentences '
            f'\u2014 a first-draft script about "{subject}".\n'
            f"   {tone_block}"
            f"   - Every paragraph MUST contain a verifiable fact \u2014 no generalities, no filler.\n"
            f"   - CRITICAL: Do the math yourself. If you mention a date range, calculate the years correctly.\n"
            f"   - End with a strong conclusion, NOT 'fica uma li\u00e7\u00e3o' or similar generic phrases.\n"
            f'2. "queries": Array of 7-9 Portuguese web search queries to VERIFY '
            f"the factual claims in your draft.\n"
            f"   - At least 3 queries must be BROADER independent searches about the subject "
            f"(e.g. 'Botafogo principais rivais' instead of 'hist\u00f3ria do cl\u00e1ssico X').\n"
            f"   - Each specific query should target one or more claims from the draft.\n"
            f"   - Be specific: include names, dates, unique terms.\n"
            f"   - Cover all major factual claims (dates, names, places, statistics, origins).\n"
            f'3. "title": string, max 60 chars (PT-BR) \u2014 catchy YouTube Shorts title about {subject}.'
        )
        user_prompt = (
            f"Write a first-draft script about {subject} in {num_paragraphs} paragraphs "
            f"(PT-BR), generate 4-6 Portuguese search queries to verify its facts, "
            f"and suggest a catchy title."
        )
        try:
            data = self._make_json_api_call(system_prompt, user_prompt)
            if "draft" not in data:
                log("Draft response missing 'draft' key", "ERROR")
                return {"draft": [], "queries": [subject], "title": ""}
            num_q = len(data.get("queries") or [])
            log(
                f"Draft generated: {len(data['draft'])} paragraphs, {num_q} queries",
                "INFO",
            )
            return data
        except Exception as e:
            log(f"Draft generation failed: {e}", "ERROR")
            return {"draft": [], "queries": [subject], "title": ""}

    # ── Independent query generation (breaks circular hallucination) ─────

    def _generate_search_queries(self, subject: str) -> list[str]:
        """Generate neutral, independent search queries — NOT derived from draft content."""
        system_prompt = (
            "You are a research assistant. Output ONLY valid JSON with one key:\n"
            "'queries': Array of 6-8 specific web search queries in Portuguese.\n"
            "Your goal: find ACCURATE factual data about a topic.\n"
            "Each query must target a different angle: origins, dates, key events, statistics, people.\n"
            "Be specific: include names, years, locations.\n"
            "These queries will be used to fact-check, so prioritize queries that return concrete data.\n"
            "NEVER include the topic name alone as a query \u2014 always add qualifiers like year, event, or location."
        )
        user_prompt = f"Generate search queries to find accurate factual information about: {subject}"
        try:
            data = self._make_json_api_call(system_prompt, user_prompt)
            queries = data.get("queries") or []
            log(f"Generated {len(queries)} independent search queries", "SUCCESS")
            return queries
        except Exception as e:
            log(f"Search query generation failed: {e}", "WARNING")
            return [subject]

    # ── Post-generation fact verification ────────────────────────────────

    def _verify_factual_claims(self, paragraphs: list, subject: str) -> list:
        """Cross-check dates, scores, tabus, and numbers in script against web search results."""
        if not paragraphs:
            return paragraphs
        script_text = " ".join(paragraphs)
        verification_queries: list[str] = []

        # 1. Extract years
        years = set(re.findall(r"\b(1[4-9]\d{2}|20[0-2]\d)\b", script_text))
        for y in sorted(years):
            verification_queries.append(f"{subject} {y}")

        # 2. Extract score/result patterns: "3 a 2", "3x2", "por 3 a 2", "3-2"
        score_matches = re.findall(
            r"(\d+)\s*(?:[a\u00e0x-]\s*|a\s+|venceu por\s+|por\s+)(\d+)",
            script_text,
            re.IGNORECASE,
        )
        for s1, s2 in score_matches:
            for sep in (" a ", "x"):
                q = f"{subject} {s1}{sep}{s2}"
                if q not in verification_queries:
                    verification_queries.append(q)

        # 3. Detect tabu/streak claims
        if re.search(
            r"(?:n\u00e3o\s+\w+\s+(?:vence|ganha|perde|supera)|tabu|"
            r"sem\s+\w+\s+(?:vence|ganha|perde|supera))",
            script_text,
            re.IGNORECASE,
        ):
            tabu_q = f"{subject} tabu hist\u00f3rico"
            if tabu_q not in verification_queries:
                verification_queries.append(tabu_q)

        # 4. Extract "em [month] de [year]" / "desde [month] de [year]" contexts
        context_years = re.findall(
            r"(?:em|desde|no|na)\s+\w+\s+de\s+(\d{4})", script_text, re.IGNORECASE
        )
        for y in context_years:
            q = f"{subject} {y}"
            if q not in verification_queries:
                verification_queries.append(q)

        verification_queries.append(
            f"{subject} hist\u00f3rico funda\u00e7\u00e3o dados"
        )

        if not verification_queries:
            return paragraphs

        log(
            f"Verifying claims with {len(verification_queries)} targeted queries",
            "INFO",
        )

        if not self.searcher:
            log("Fact verification skipped: searcher not available", "WARNING")
            return paragraphs
        results = self.searcher.search_with_queries(
            list(dict.fromkeys(verification_queries))
        )
        if not results:
            log("Fact verification: no web sources found", "WARNING")
            return paragraphs

        context = self.searcher.format_context(results[:10])
        system_prompt = (
            "You are a strict fact-checker. Output ONLY valid JSON with exactly these keys:\n"
            '1. "verified": boolean \u2014 true if ALL claims match the web sources\n'
            '2. "corrections": array of objects with "claim" and "correction" strings '
            "\u2014 empty if verified is true\n"
            '3. "paragraphs": array of strings (PT-BR) \u2014 corrected script paragraphs, '
            "or the original if no changes needed\n\n"
            "CRITICAL rules:\n"
            "- Compare EVERY date, number, name, and place against the web sources.\n"
            "- If a source contradicts a script claim, the SOURCE wins. "
            "NEVER leave a hallucination uncorrected.\n"
            "- If NO source confirms a specific claim (score, streak, percentage, event), "
            "consider it UNVERIFIED and REMOVE the claim from the paragraphs entirely.\n"
            "- The paragraphs are spoken narration for viewers. NEVER write commentary "
            "about the fact-check process or its source set inside them "
            "(no 'nao foi confirmado', 'segundo as fontes fornecidas', 'nao deixa claro'). "
            "Keep legitimate attribution to named sources and meaningful qualifications. "
            "Put fact-check explanations only in the corrections array.\n"
            "- Pay attention to chronology: if sources mention an event ended or a record was broken in year X, "
            "do NOT let the script claim it still holds in a later year."
        )
        user_prompt = (
            f"Subject: {subject}\n\n"
            f"SCRIPT:\n{script_text}\n\n"
            f"WEB SOURCES:\n{context}\n\n"
            "Cross-check every date, number, score, name, and factual claim. "
            "Output corrected paragraphs."
        )
        target_count = len(paragraphs)
        prev_count = 0
        corrections_flagged = False
        corrected_best: list = []
        retry_corruption = False
        for attempt in range(2):
            try:
                prompt = user_prompt
                if attempt == 1:
                    if prev_count != target_count:
                        prompt += (
                            f"\n\nCORREÇÃO: Na tentativa anterior você retornou "
                            f"{prev_count} parágrafos, "
                            f"mas o script original tem {target_count}. "
                            f"Retorne EXATAMENTE {target_count} parágrafos. "
                            f"Não mescle, não remova, não junte parágrafos. "
                            f"Apenas corrija erros factuais mantendo a estrutura original."
                        )
                    if retry_corruption:
                        prompt += (
                            "\n\nA narração anterior continha texto corrompido. "
                            "Reescreva o trecho afetado em português claro, "
                            "usando apenas fatos verificados. Não repita o texto corrompido."
                        )
                data = self._make_json_api_call(system_prompt, prompt)
                proposed = data.get("paragraphs") or []
                if has_observed_narration_corruption(proposed):
                    retry_corruption = True
                    prev_count = len(proposed)
                    corrections_flagged = True
                    log(
                        "Fact-checker returned malformed narration; retrying", "WARNING"
                    )
                    continue
                corrected = self._strip_verification_leakage(proposed)
                removed_commentary = corrected != proposed
                if removed_commentary:
                    corrections_flagged = True
                    corrected = self._validate_paragraphs(corrected)
                prev_count = len(corrected)
                corrections = data.get("corrections") or []
                is_verified = data.get("verified")
                if is_verified is False:
                    corrections_flagged = True
                    if not corrections:
                        # An explicit negative verdict without corrections does
                        # not identify a repaired script we can safely narrate.
                        corrected = []
                if corrections:
                    corrections_flagged = True
                    log(
                        f"Fact verification: {len(corrections)} corrections applied",
                        "WARNING",
                    )
                    for c in corrections:
                        log(
                            f"  '{c.get('claim', '?')}' -> '{c.get('correction', '?')}'",
                            "INFO",
                        )
                    corrected = self._validate_paragraphs(corrected)
                    if corrected:
                        corrected_best = corrected
                elif is_verified is True:
                    log("Fact verification: all claims match sources", "SUCCESS")
                if removed_commentary and corrected:
                    corrected_best = corrected
                if corrected and len(corrected) >= 3:
                    return self._ensure_paragraph_count(corrected, target_count)
                log(
                    f"Verification returned {len(corrected)} paragraphs, need >= 3, retrying...",
                    "WARNING",
                )
            except Exception as e:
                log(f"Fact verification attempt {attempt + 1} failed: {e}", "WARNING")
                corrected = []
        if corrections_flagged:
            # The checker rejected claims in the original script. Paragraph
            # count is structure, not factual acceptance: rebuild structure
            # deterministically from the checker-corrected text itself (no
            # LLM rewrite, so no fact can be added, dropped or rephrased).
            if corrected_best:
                split = self._split_into_paragraphs(corrected_best, target_count)
                if len(split) >= 3:
                    log(
                        "Paragraph structure rebuilt deterministically from "
                        "checker-corrected text",
                        "INFO",
                    )
                    return split
            # A structurally valid corrected script could not be produced:
            # fail closed instead of narrating the flagged original.
            log(
                "Fact verification flagged corrections or commentary but produced no valid "
                "cleaned script; refusing to narrate the flagged original",
                "ERROR",
            )
            return []
        log(
            "Fact verification inconclusive (no verdict from checker); keeping "
            "original paragraphs",
            "WARNING",
        )
        return paragraphs

    # Fact-check process leakage: sentences where the checker narrates its own
    # verification (what sources did or did not confirm) instead of the story.
    # Deliberately narrow: ordinary attribution ("segundo a CBF"), qualified
    # claims ("cerca de 70 mil") and the word "fonte" alone are never matched.
    _SOURCE_SET = (
        r"fontes?(?:\s+(?:dispon[\u00edi]ve(?:l|is)|fornecidas?|consultadas?|"
        r"pesquisadas?))?\s*(?=[.!?;,:\u2026]|$)"
    )
    _VERIFICATION_LEAK = re.compile(
        r"\b(?:"
        r"(?:segundo|de\s+acordo\s+com)\s+as\s+fontes\s+"
        r"(?:fornecidas|consultadas|pesquisadas)\s*(?=[,;:]|$)"
        r"|(?:n[\u00e3a]o\s+(?:(?:foi|foram|est[\u00e1a]|est[\u00e3a]o|"
        r"ser[\u00e1a]|ser[\u00e3a]o)\s+(?:\w+\s+){0,2}?"
        r"(?:confirmad|verificad|comprovad)[oa]s?|consta(?:m)?)"
        r"|sem\s+confirma[\u00e7c][\u00e3a]o)\s+"
        rf"(?:pelas?|nas?)\s+{_SOURCE_SET}"
        r"|(?:a\s+fonte|as\s+fontes)(?:\s+(?:dispon[\u00edi]ve(?:l|is)|fornecidas?|consultadas?|pesquisadas?))?"
        r"\s+n[\u00e3a]o\s+confirm(?:a|am)\b"
        r"|(?:a\s+fonte|as\s+fontes)(?:\s+(?:dispon[\u00edi]ve(?:l|is)|fornecidas?|consultadas?|pesquisadas?))?"
        r"\s+(?:mencion(?:a|am)\s+[^.!?;\u2026]*?,\s*mas\s+)?"
        r"n[\u00e3a]o\s+deix(?:a|am)\s+claro\b"
        r")",
        re.IGNORECASE,
    )

    @classmethod
    def _strip_verification_leakage(cls, paragraphs: list) -> list:
        """Drop sentences that narrate the fact-check itself.

        Only removes; never rewrites or adds a fact. A paragraph left empty is
        dropped. Does not log the removed prose.
        """
        out: list = []
        for p in paragraphs:
            if not isinstance(p, str):
                out.append(p)
                continue
            masked = cls._SENTENCE_SPLIT_ABBREV.sub(
                lambda m: m.group(0)[:-1] + "<DOT>", p
            )
            masked = cls._SENTENCE_SPLIT_INITIAL.sub(
                lambda m: m.group(0)[:-1] + "<DOT>", masked
            )
            kept: list[str] = []
            removed = False
            for sent in re.split(r"(?<=[.!?\u2026])\s+", masked):
                sent = sent.strip().replace("<DOT>", ".")
                if not sent:
                    continue
                if cls._VERIFICATION_LEAK.search(sent):
                    removed = True
                    log("Removed fact-check commentary from narration", "WARNING")
                    continue
                kept.append(sent)
            if not removed:
                out.append(p)
            elif kept:
                out.append(" ".join(kept))
        return out

    _SENTENCE_SPLIT_ABBREV = re.compile(
        r"\b(?:dr|dra|sr|sra|srta|prof|profa|pe|etc|obs|vs|pag|tel|av|jr"
        r"|sao|sant|dom|bis|frei|med|eng|arq|sec|gen|cel|maj|cap|ten|sgt)\.",
        re.IGNORECASE,
    )
    # Initials ("J. Arias"): an uppercase letter that is its own token, so
    # all-caps words like "UFMG." do not get masked.
    _SENTENCE_SPLIT_INITIAL = re.compile(r"(?<![A-Za-zÀ-ú0-9])[A-ZÀ-Ú]\.")

    @classmethod
    def _split_into_paragraphs(cls, paragraphs: list, target: int) -> list:
        """Rebuild paragraph structure deterministically from corrected text.

        Splits at sentence boundaries only, preserving every sentence
        verbatim and in order - no content is added, removed, reordered or
        rephrased, so no fact can drift. Abbreviations ("Dr."), initials
        ("J. Arias"), decimals ("4.78", "87,2%") and scores ("6x1") are
        never split points. Returns [] when fewer than 3 sentences exist.
        """
        masked: list[str] = []
        for p in paragraphs:
            # Two passes: abbreviation matching is case-insensitive, but the
            # initial guard must stay case-sensitive or every lowercase
            # sentence-ending letter would be masked.
            p = cls._SENTENCE_SPLIT_ABBREV.sub(lambda m: m.group(0)[:-1] + "<DOT>", p)
            p = cls._SENTENCE_SPLIT_INITIAL.sub(lambda m: m.group(0)[:-1] + "<DOT>", p)
            masked.append(p)
        sentences: list[str] = []
        for p in masked:
            for s in re.split(r"(?<=[.!?…])\s+", p):
                s = s.strip().replace("<DOT>", ".")
                if s:
                    sentences.append(s)
        if len(sentences) < 3 or target < 1:
            return []
        n = min(target, len(sentences))
        base, extra = divmod(len(sentences), n)
        result: list[str] = []
        idx = 0
        for i in range(n):
            take = base + (1 if i < extra else 0)
            result.append(" ".join(sentences[idx : idx + take]))
            idx += take
        return result

    # ── Title generation ─────────────────────────────────────────────────

    @staticmethod
    def _validate_title(title: str) -> tuple[bool, list[str]]:
        issues: list[str] = []
        hashtags = re.findall(r"#\w+", title)
        if not hashtags:
            issues.append("n\u00e3o possui hashtags")
        elif len(hashtags) < 3:
            issues.append(f"tem apenas {len(hashtags)} hashtags (m\u00ednimo 3)")
        if len(title) > 100:
            issues.append(f"tem {len(title)} caracteres (m\u00e1ximo 100)")
        return len(issues) == 0, issues

    @staticmethod
    def _fix_hashtags_case(title: str) -> str:
        return re.sub(r"#(\w+)", lambda m: f"#{m.group(1).lower()}", title)

    def _generate_title_from_script(self, paragraphs: list, subject: str) -> str | None:
        """Generate a YouTube Shorts title from the final script."""
        script_text = " ".join(paragraphs)[:500]
        system_prompt = (
            "Output ONLY a JSON object with one key: 'title'.\n"
            "Title must be in PT-BR, max 100 characters, YouTube Shorts title.\n"
            "UPPERCASE RULES:\n"
            "- Use UPPERCASE for key words or short sections of the title text itself.\n"
            "- Example: 'A VERDADE sobre o Caso Girabank' (title before tags).\n"
            "- Do NOT put tags in uppercase.\n\n"
            "TAGS RULES:\n"
            "- Append EXACTLY 3-4 lowercase tags at the end, no spaces between words.\n"
            "- Tags MUST be SPECIFIC to the video subject, not generic categories.\n"
            "- Example tags for Mario: '#supermario #nintendo #galaxy'\n"
            "- Example tags for Carlinhos Maia: '#carlinhosmaia #girabank'\n"
            "- NEVER tag unrelated topics like #futebol for a movie.\n\n"
            "FULL EXAMPLE:\n"
            "'A VERDADE sobre o Caso Girabank #carlinhosmaia #girabank'"
        )
        user_prompt = f"Crie um t\u00edtulo PT-BR para este roteiro sobre {subject}, com se\u00e7\u00f5es em UPPERCASE e tags SPECIFICAS em lowercase: {script_text}"
        for attempt in range(2):
            try:
                prompt = user_prompt
                if attempt == 1:
                    prompt += (
                        "\n\nCORRE\u00c7\u00c3O: Na tentativa anterior o t\u00edtulo tinha problemas. "
                        "Siga as regras: max 100 chars, 3-4 hashtags em lowercase, "
                        "nada de hashtags gen\u00e9ricas."
                    )
                data = self._make_json_api_call(system_prompt, prompt)
                title = data.get("title") or ""
                title = self._fix_hashtags_case(title)
                ok, issues = self._validate_title(title)
                if ok:
                    return title
                log(f"Title validation: {', '.join(issues)}, retrying...", "WARNING")
            except Exception:
                return None
        return None

    def _repair_paragraphs(self, good: list, subject: str, target: int) -> list:
        """Extend existing good paragraphs to reach target count instead of regenerating everything."""
        if len(good) >= target or not good:
            return good

        needed = target - len(good)
        good_text = "\n".join(good)

        system_prompt = (
            f"Output ONLY a JSON object with one key:\n"
            f"'paragraphs': Array of {needed} strings (PT-BR), each 1-2 short sentences.\n"
            "Extend an existing script. Match the style, tone, and factual density of the existing paragraphs.\n"
            "Each paragraph MUST contain a verifiable fact. No filler, no generalities, no conclusions.\n"
            "Write paragraphs that would fit naturally BETWEEN the existing ones or after them.\n"
        )
        user_prompt = (
            f"Topic: {subject}\n\n"
            f"EXISTING PARAGRAPHS:\n{good_text}\n\n"
            f"Write {needed} more paragraphs (PT-BR) that extend this story. "
            "Do NOT repeat existing content."
        )
        try:
            data = self._make_json_api_call(system_prompt, user_prompt)
            new_p = data.get("paragraphs") or []
            log(
                f"Repair attempt: API returned {len(new_p)} paragraphs, "
                f"had {len(good)} good",
                "INFO",
            )
            combined = good + new_p
            before = len(combined)
            combined = self._validate_paragraphs(combined)
            after_validation = len(combined)
            if before != after_validation:
                log(
                    f"Repair validation: {before} -> {after_validation} "
                    f"({before - after_validation} removed as filler)",
                    "INFO",
                )
            combined = self._ensure_paragraph_count(combined, target)
            if combined:
                log(
                    f"Repair success: {len(good)} -> {len(combined)} paragraphs",
                    "SUCCESS",
                )
                return combined
            log(
                f"Repair failed: only {after_validation} good paragraphs "
                f"after validation, needed {target}",
                "WARNING",
            )
            return []
        except Exception as e:
            log(f"Repair LLM call failed: {e}", "WARNING")
            return []

    # ── API helpers ──────────────────────────────────────────────────────

    def _make_json_api_call(self, system_prompt: str, user_prompt: str) -> dict:
        """Make API call expecting JSON response.

        Retries transient failures (empty content, invalid JSON, request
        errors) with exponential backoff. Empty content is logged with the
        provider's finish_reason so token-budget exhaustion stays visible.
        """

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.7,
        }
        if API_TEXT_MAX_TOKENS > 0:
            payload["max_tokens"] = API_TEXT_MAX_TOKENS
        last_error = "no response"
        overall_deadline = time.monotonic() + API_TIMEOUT_TEXT_TOTAL
        for attempt in range(API_TEXT_MAX_ATTEMPTS):
            suffix = f"(attempt {attempt + 1}/{API_TEXT_MAX_ATTEMPTS})"
            remaining = overall_deadline - time.monotonic()
            if remaining <= 0:
                last_error = f"overall deadline of {API_TIMEOUT_TEXT_TOTAL}s exhausted"
                log(f"JSON API call stopped: {last_error} {suffix}", "WARNING")
                break
            try:
                body = _post_with_deadline(
                    self.api_url,
                    headers=headers,
                    payload=payload,
                    read_timeout=API_TIMEOUT_TEXT,
                    total_deadline=remaining,
                    absolute_deadline=overall_deadline,
                )
                stop_reason = _explicit_stop_reason(body)
                if stop_reason is not None:
                    raise ValueError(f"JSON API call stopped: {stop_reason}")
                choice = json.loads(body)["choices"][0]
                finish_reason = choice.get("finish_reason")
                content = choice["message"].get("content")
                if content and content.strip():
                    try:
                        result = json.loads(content)
                    except json.JSONDecodeError as e:
                        last_error = f"invalid JSON: {e}"
                        log(f"JSON API call got {last_error} {suffix}", "WARNING")
                    else:
                        if isinstance(result, dict):
                            return result
                        # Non-dict JSON keeps its pre-existing contract:
                        # log and return {} immediately so unguarded callers
                        # keep their established behavior.
                        log(
                            f"API returned {type(result).__name__} instead of dict",
                            "WARNING",
                        )
                        return {}
                else:
                    last_error = f"empty content (finish_reason={finish_reason})"
                    log(f"JSON API call returned {last_error} {suffix}", "WARNING")
            except requests.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if _retry_after_present(e):
                    raise ValueError(
                        "JSON API call stopped: explicit Retry-After throttle "
                        f"(HTTP {status}) {suffix}"
                    ) from e
                if status is not None and status < 500 and status != 408:
                    # 401/403 auth, 402 payment, 429 throttle, other client
                    # errors: retrying cannot help and risks hammering a
                    # provider that already refused or challenged us.
                    # 408 Request Timeout stays retryable: it is transient.
                    raise ValueError(
                        f"JSON API call got non-retryable HTTP {status} {suffix}"
                    ) from e
                last_error = str(e)
                log(f"JSON API call failed {suffix}: {e}", "WARNING")
            except (
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
                requests.RequestException,
            ) as e:
                # TypeError/IndexError/AttributeError cover malformed provider
                # payloads (top-level list, non-dict or empty choices,
                # message=None, non-string content) that would otherwise
                # crash instead of entering the retry path.
                last_error = str(e)
                log(f"JSON API call failed {suffix}: {e}", "WARNING")
            if attempt + 1 < API_TEXT_MAX_ATTEMPTS:
                time.sleep(
                    min(2**attempt, 8, max(overall_deadline - time.monotonic(), 0))
                )
        raise ValueError(
            f"JSON API call failed after {API_TEXT_MAX_ATTEMPTS} attempts: {last_error}"
        )

    def _make_text_api_call(self, system_prompt: str, user_prompt: str) -> list:
        """Make API call and parse plain text response into paragraphs."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
        }
        if API_TEXT_MAX_TOKENS > 0:
            payload["max_tokens"] = API_TEXT_MAX_TOKENS

        overall_deadline = time.monotonic() + API_TIMEOUT_TEXT_TOTAL
        for attempt in range(API_TEXT_MAX_ATTEMPTS):
            suffix = f"(attempt {attempt + 1}/{API_TEXT_MAX_ATTEMPTS})"
            remaining = overall_deadline - time.monotonic()
            if remaining <= 0:
                log(
                    "Text API call stopped: overall deadline of "
                    f"{API_TIMEOUT_TEXT_TOTAL}s exhausted {suffix}",
                    "WARNING",
                )
                break
            try:
                body = _post_with_deadline(
                    self.api_url,
                    headers=headers,
                    payload=payload,
                    read_timeout=API_TIMEOUT_TEXT,
                    total_deadline=remaining,
                    absolute_deadline=overall_deadline,
                )
                stop_reason = _explicit_stop_reason(body)
                if stop_reason is not None:
                    log(f"Text API call stopped: {stop_reason} {suffix}", "ERROR")
                    return []
                response_data = json.loads(body)

                finish_reason = None
                if isinstance(response_data, list):
                    log(
                        "API returned a list, attempting to extract content...",
                        "WARNING",
                    )
                    if len(response_data) > 0 and isinstance(response_data[0], dict):
                        content = response_data[0].get("content", "") or response_data[
                            0
                        ].get("text", "")
                    else:
                        content = str(response_data[0]) if response_data else ""
                else:
                    choice = response_data["choices"][0]
                    finish_reason = choice.get("finish_reason")
                    # Providers can emit null content with a finish_reason;
                    # treat it as the retryable empty-content case, not a crash.
                    content = choice["message"].get("content") or ""

                content = strip_markdown(content).strip()

                if not content:
                    log(
                        "Text API call returned empty content "
                        f"(finish_reason={finish_reason}) {suffix}",
                        "WARNING",
                    )
                else:
                    lines = [
                        line.strip() for line in content.split("\n") if line.strip()
                    ]

                    if len(lines) <= 1:
                        lines = [
                            para.strip()
                            for para in content.split("\n\n")
                            if para.strip()
                        ]

                    if len(lines) <= 1:
                        sentences = [
                            s.strip() + "." for s in content.split(".") if s.strip()
                        ]
                        lines = []
                        current_para = ""
                        for sentence in sentences[:15]:
                            if current_para:
                                current_para += " "
                            current_para += sentence
                            if len(current_para) > 100:
                                lines.append(current_para)
                                current_para = ""
                        if current_para:
                            lines.append(current_para)

                    if len(lines) < 4:
                        log(
                            f"Only {len(lines)} paragraphs generated, "
                            "expected at least 4",
                            "WARNING",
                        )

                    return lines[:5]

            except requests.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if _retry_after_present(e):
                    log(
                        "Text API call stopped: explicit Retry-After throttle "
                        f"(HTTP {status}) {suffix}",
                        "ERROR",
                    )
                    return []
                if status is not None and status < 500 and status != 408:
                    # 401/403 auth, 402 payment, 429 throttle, other client
                    # errors: retrying cannot help and risks hammering a
                    # provider that already refused or challenged us.
                    # 408 Request Timeout stays retryable: it is transient.
                    log(
                        f"Text API call got non-retryable HTTP {status} {suffix}",
                        "ERROR",
                    )
                    return []
                log(f"Text API call failed {suffix}: {e}", "WARNING")
            except Exception as e:
                log(f"Text API call failed {suffix}: {e}", "WARNING")
            if attempt + 1 < API_TEXT_MAX_ATTEMPTS:
                time.sleep(
                    min(2**attempt, 8, max(overall_deadline - time.monotonic(), 0))
                )

        log(
            f"Script generation failed after {API_TEXT_MAX_ATTEMPTS} attempts",
            "ERROR",
        )
        return []

    # Bureaucratic / news-reader openers ("atraiu atenção", "ganhou destaque")
    # are a STYLE problem handled by the prompt's tone rules. They are never a
    # reason to drop a paragraph: without a model there is no reliable way to
    # tell empty prose from a grounded fact that happens to use the phrase, and
    # a wrong drop silently loses facts (5->4) or aborts the whole video (5->2).
    # They are only reported so the weakness stays visible in the logs.
    _BUREAUCRATIC_OPENERS = (
        "recentes desenvolvimentos",
        "atraiu aten\u00e7\u00e3o",
        "atraindo aten\u00e7\u00e3o",
        "aten\u00e7\u00e3o significativa",
        "ganhou destaque",
        "tem sido tema",
        "\u00e9 um tema que",
        "\u00e9 importante notar",
        "vale ressaltar",
        "nos \u00faltimos tempos",
    )

    @staticmethod
    def _is_filler(paragraph: str) -> bool:
        """Flag possible filler for a warning, never a factual deletion decision."""
        filler_patterns = [
            "fica uma li\u00e7\u00e3o",
            "vale a pena conhecer",
            "li\u00e7\u00e3o que vale",
            "ningu\u00e9m sabia",
            "o segredo",
            "a verdade escondida",
            "voc\u00ea n\u00e3o vai acreditar",
            "poucos conhecem",
            "pouca gente sabe",
            "muita gente n\u00e3o sabe",
            "o que poucos sabem",
            # meta-commentary about the video itself
            "neste v\u00eddeo",
            "vamos explorar",
            "ltda",
            "s.a.",
            "institui\u00e7\u00e3o de pagamento",
            "pessoa jur\u00eddica",
        ]
        lower = paragraph.lower()
        return any(p in lower for p in filler_patterns)

    @staticmethod
    def _validate_paragraphs(paragraphs: list) -> list:
        """Strip markdown and warn about style without silently deleting facts."""
        if not paragraphs:
            return []
        cleaned = [strip_markdown(p) for p in paragraphs if isinstance(p, str)]
        legacy_flagged = sum(ScriptGenerator._is_filler(p) for p in cleaned)
        if legacy_flagged:
            log(
                f"{legacy_flagged} paragraph(s) match legacy filler phrasing; kept "
                "(never dropped: substring matches cannot establish absence of facts)",
                "WARNING",
            )
        flagged = sum(
            1
            for p in cleaned
            if any(o in p.lower() for o in ScriptGenerator._BUREAUCRATIC_OPENERS)
        )
        if flagged:
            log(
                f"{flagged} paragraph(s) use news-reader phrasing; kept "
                "(never dropped: facts take priority over style)",
                "WARNING",
            )
        if len(cleaned) < 3:
            log(
                f"Validation: {len(paragraphs)} input, {len(cleaned)} text paragraphs",
                "WARNING",
            )
        return cleaned

    @staticmethod
    def _ensure_paragraph_count(paragraphs: list, target: int) -> list:
        """Trim or validate paragraph count. Never pads with filler."""
        if len(paragraphs) >= target:
            return paragraphs[:target]
        if len(paragraphs) < 3:
            log(
                f"Only {len(paragraphs)} paragraphs, need at least 3 \u2014 returning empty",
                "ERROR",
            )
            return []
        return paragraphs

    # ── Single-pass path for images-only without web search ──────────────

    def _generate_script_with_context(
        self, subject: str, search_context: str
    ) -> list | None:
        """Generate paragraphs grounded in search context (JSON API call)."""
        tone_block = self._tone_instructions()
        system_prompt = (
            "You are a master storyteller for viral YouTube Shorts.\n"
            "Output ONLY a JSON object with:\n"
            "1.'paragraphs': Array of 7 strings (PT-BR), each 1-2 short sentences.\n"
            f"{tone_block}"
            'NEVER use "ningu\u00e9m sabia", "o segredo", or "a verdade" \u2014 these are vague.\n'
            "Every paragraph MUST contain a verifiable fact \u2014 no generalities, no filler.\n"
            "Keep each paragraph 1-2 sentences (~2-3 seconds audio each).\n"
            "End with a strong conclusion, NOT 'fica uma li\u00e7\u00e3o' or similar.\n"
            "Use the provided web sources as your primary source of facts. Verify every number against them."
        )
        user_prompt = (
            f"Tell a story about: {subject}. "
            f"Include origin, key facts, and specific details. "
            f"Double-check every date and number \u2014 calculate ranges correctly.\n\n"
            f"WEB SOURCES:\n{search_context}"
        )
        try:
            data = self._make_json_api_call(system_prompt, user_prompt)
            return data.get("paragraphs")
        except Exception as e:
            log(f"Script generation with context failed: {e}", "WARNING")
            return None

    def _generate_script_with_prompts_single(self, subject: str) -> tuple:
        """Original single-pass JSON generation (no web search)."""
        tone_block = self._tone_instructions()
        system_prompt = (
            "You are a master storyteller for viral YouTube Shorts.\n"
            "Output ONLY a JSON object with:\n"
            "1.'paragraphs': Array of 7 strings (PT-BR), each 1-2 short sentences.\n"
            f"{tone_block}"
            'NEVER use "ningu\u00e9m sabia", "o segredo", or "a verdade" \u2014 these are vague.\n'
            "Every paragraph MUST contain a verifiable fact \u2014 no generalities, no filler.\n"
            "Keep each paragraph 1-2 sentences (~2-3 seconds audio each).\n"
            'End with a strong conclusion, NOT "fica uma li\u00e7\u00e3o" or similar.\n'
            "Do the math yourself. If you mention a date range, calculate the years correctly."
        )
        user_prompt = (
            f"Tell a story about: {subject}. "
            f"Include origin, key facts, and specific details. "
            f"Double-check every date and number."
        )
        try:
            data = self._make_json_api_call(system_prompt, user_prompt)
            return data.get("paragraphs", []), data.get("image_prompts", [])
        except Exception as e:
            log(f"Script generation failed: {e}", "ERROR")
            raise


# ── Prompt templates for single-pass text path ──────────────────────────

_SYSTEM_PROMPT_SINGLE = (
    "You are a master storyteller for viral YouTube Shorts.\n"
    "CRITICAL RETENTION RULES:\n"
    "1.Write in Brazilian Portuguese (PT-BR).\n"
    "2.TONE: Curiosity-driven, narrative, engaging. "
    "Write like a storyteller uncovering a fascinating truth \u2014 "
    "never like Wikipedia or a corporate press release.\n"
    "3.FIRST SENTENCE: Drop the viewer right into the action \u2014 "
    "the goal, the controversy, the fact itself. "
    "NO: 'Prepare-se', 'Voc\u00ea sabia', rhetorical questions. "
    "Never waste the first 2 seconds on setup.\n"
    "4.STRUCTURE: Hook (the fact itself) \u2192 Context \u2192 Revelation \u2192 Strong conclusion\n"
    '5.NEVER start with "ningu\u00e9m sabia", "o segredo", "a verdade escondida" '
    'or "voc\u00ea n\u00e3o vai acreditar" \u2014 these are weak.\n'
    "6.FORBIDDEN: Legal names (Ltda, S.A.), addresses, city/state abbreviations. "
    "NO corporate language.\n"
    '6a.FORBIDDEN: Hyperboles, exaggerated claims, "designed by a god", '
    '"you won\'t believe", "shocking truth" \u2014 these sound fake.\n'
    "7.Each paragraph 1-2 punchy sentences (~2-3 seconds audio each).\n"
    "8.Write exactly 4-5 paragraphs.\n"
    "9.NO markdown formatting, NO JSON, just plain text paragraphs.\n"
    "10.Every paragraph must advance the story with a new specific fact \u2014 no filler.\n"
    "11.USE the provided web sources as your primary source of facts. "
    "Cite specific data from them.\n"
    '12.End with a punchy conclusion, NOT "fica uma li\u00e7\u00e3o" or similar generic phrases.\n'
    '13.NEVER use "no final fica uma li\u00e7\u00e3o" or "vale a pena conhecer" \u2014 these are filler.\n'
    "14.Do the math yourself. If you mention a date range or time period, calculate the years correctly."
)


def _user_prompt_single(subject: str, search_context: str) -> str:
    tone_rules = (
        "- TOM: Curiosidade, narrativa envolvente. "
        "Conte como quem revela um fato fascinante \u2014 "
        "NUNCA como Wikipedia ou release corporativo.\n"
        "- PRIMEIRA FRASE: Jogue o espectador direto na a\u00e7\u00e3o \u2014 "
        "o gol, a pol\u00eamica, o pr\u00f3prio fato. "
        "NADA de 'Prepare-se', 'Voc\u00ea sabia', perguntas ret\u00f3ricas. "
        "N\u00c3O desperdice os primeiros 2 segundos com introdu\u00e7\u00e3o.\n"
        "- ESTRUTURA: Gancho (o fato) \u2192 Contexto \u2192 Revela\u00e7\u00e3o \u2192 Conclus\u00e3o forte\n"
        "- PROIBIDO: Nomes jur\u00eddicos (Ltda, S.A.), endere\u00e7os, siglas. "
        "NADA de linguagem corporativa.\n"
        "- PROIBIDO: Hip\u00e9rboles, exageros, 'desenhada por um deus', "
        "'voc\u00ea n\u00e3o vai acreditar', 'a verdade chocante' \u2014 soa falso.\n"
    )
    return (
        f'Crie uma hist\u00f3ria envolvente em 4-5 par\u00e1grafos sobre "{subject}".\n\n'
        f"{search_context}\n\n"
        f"REGRAS CR\u00cdTICAS:\n"
        f"{tone_rules}"
        f'- NUNCA comece com "ningu\u00e9m sabia", "o segredo", '
        f'"a verdade escondida" \u2014 isso \u00e9 vago e fraco\n'
        f"- Inclua nomes, datas, lugares e n\u00fameros espec\u00edficos sempre que poss\u00edvel\n"
        f"- Conte a ORIGEM: como tudo come\u00e7ou, por que existe\n"
        f"- Cada par\u00e1grafo DEVE conter um FATO VERIFIC\u00c1VEL \u2014 nada de generaliza\u00e7\u00f5es\n"
        f"- NADA de frases de enchimento\n"
        f"- TERMINE com uma conclus\u00e3o forte, N\u00c3O com 'fica uma li\u00e7\u00e3o'\n"
        f"- Fa\u00e7a a conta voc\u00ea mesmo: se mencionar um per\u00edodo, calcule os anos corretamente\n"
        f"- Use as FONTES DA WEB fornecidas como base para sua hist\u00f3ria\n\n"
        f"Escreva cada par\u00e1grafo em uma linha separada."
    )


_SYSTEM_PROMPT_METADATA = (
    "You are a master storyteller for viral YouTube Shorts.\n"
    "CRITICAL RETENTION RULES:\n"
    "1.Write in Brazilian Portuguese (PT-BR).\n"
    "2.TONE: Curiosity-driven, narrative, engaging. "
    "Write like a storyteller uncovering a fascinating truth \u2014 "
    "never like Wikipedia or a corporate press release.\n"
    "3.FIRST SENTENCE: Drop the viewer right into the action \u2014 "
    "the goal, the controversy, the fact itself. "
    "NO: 'Prepare-se', 'Voc\u00ea sabia', rhetorical questions. "
    "Never waste the first 2 seconds on setup.\n"
    "4.STRUCTURE: Hook (the fact itself) \u2192 Context \u2192 Revelation \u2192 Strong conclusion\n"
    '5.NEVER start with "ningu\u00e9m sabia", "o segredo", '
    'or "a verdade escondida" \u2014 these are vague and weak.\n'
    "6.FORBIDDEN: Legal names (Ltda, S.A.), addresses, city/state abbreviations. "
    "NO corporate language.\n"
    '6a.FORBIDDEN: Hyperboles, exaggerated claims, "designed by a god", '
    '"you won\'t believe", "shocking truth" \u2014 these sound fake.\n'
    "7.Extract concrete details from the video metadata: "
    "dates, names, places, statistics, historical context.\n"
    "8.Include origin stories \u2014 explain HOW something started, "
    "not just THAT it happened.\n"
    "9.Each paragraph 1-2 punchy sentences (~2-3 seconds audio each).\n"
    "10.Write exactly 4-5 paragraphs.\n"
    "11.NO markdown formatting, NO JSON, just plain text paragraphs.\n"
    "12.Base your story entirely on the video's content, "
    "adding only well-known historical context.\n"
    '13.End with a punchy conclusion, NOT "fica uma li\u00e7\u00e3o" or similar.\n'
    "14.Every paragraph must contain a verifiable fact \u2014 no generalities."
)


def _user_prompt_metadata(combined_content: str) -> str:
    tone_rules = (
        "- TOM: Curiosidade, narrativa envolvente. "
        "Conte como quem revela um fato fascinante \u2014 "
        "NUNCA como Wikipedia ou release corporativo.\n"
        "- PRIMEIRA FRASE: Jogue o espectador direto na a\u00e7\u00e3o \u2014 "
        "o gol, a pol\u00eamica, o pr\u00f3prio fato. "
        "NADA de 'Prepare-se', 'Voc\u00ea sabia', perguntas ret\u00f3ricas. "
        "N\u00c3O desperdice os primeiros 2 segundos com introdu\u00e7\u00e3o.\n"
        "- ESTRUTURA: Gancho (o fato) \u2192 Contexto \u2192 Revela\u00e7\u00e3o \u2192 Conclus\u00e3o forte\n"
        "- PROIBIDO: Nomes jur\u00eddicos (Ltda, S.A.), endere\u00e7os, siglas. "
        "NADA de linguagem corporativa.\n"
        "- PROIBIDO: Hip\u00e9rboles, exageros, 'desenhada por um deus', "
        "'voc\u00ea n\u00e3o vai acreditar' \u2014 soa falso.\n"
    )
    return (
        "Crie uma hist\u00f3ria envolvente em 4-5 par\u00e1grafos baseada "
        "neste v\u00eddeo do YouTube.\n\n"
        "REGRAS CR\u00cdTICAS:\n"
        f"{tone_rules}"
        '- NUNCA comece com "ningu\u00e9m sabia", "o segredo" '
        'ou "a verdade escondida"\n'
        "- Extraia detalhes espec\u00edficos do t\u00edtulo e descri\u00e7\u00e3o: "
        "datas, nomes, locais, estat\u00edsticas\n"
        "- Conte a ORIGEM: como tudo come\u00e7ou, por que \u00e9 importante\n"
        "- Cada par\u00e1grafo DEVE conter um FATO VERIFIC\u00c1VEL \u2014 nada de generaliza\u00e7\u00f5es\n"
        "- NADA de ganchos gen\u00e9ricos ou frases de enchimento\n"
        "- TERMINE com uma conclus\u00e3o forte, N\u00c3O com 'fica uma li\u00e7\u00e3o'\n"
        "- Fa\u00e7a a conta voc\u00ea mesmo: se mencionar um per\u00edodo, calcule os anos corretamente\n\n"
        f"V\u00eddeo:\n{combined_content}\n\n"
        "Escreva cada par\u00e1grafo em uma linha separada."
    )
