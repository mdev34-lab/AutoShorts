import hashlib
import json
import random
import re
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image

from . import image_content, image_sources, image_subject
from .config import (
    ALLOW_UNVERIFIED_IMAGES,
    API_KEY,
    API_TIMEOUT_IMAGE,
    IMAGE_AI_FALLBACK,
    IMAGE_CACHE_DIR,
    IMAGE_MIN_HEIGHT,
    IMAGE_MIN_WIDTH,
    IMAGE_PROVIDERS,
    IMAGE_SEARCH_PER_QUERY,
    IMAGE_SEARCH_SAFE,
    IMAGE_TEXT_REMOVAL,
    IMG_URL,
    MODEL_IMAGE,
    OUTPUT_DIR,
    SUBJECT_FRAMING,
    TARGET_IMAGE_HEIGHT,
    TARGET_IMAGE_WIDTH,
)
from .logging_system import log

BLOCKED_DOMAINS: set[str] = {
    "crossdresser",
    "sissy",
    "femboy",
    "hentai",
    "rule34",
    "xvideos",
    "xnxx",
    "xhamster",
    "pornhub",
    "onlyfans",
    "redtube",
    "youporn",
    "erotic",
    "nsfw",
}

BLOCKED_KEYWORDS: set[str] = {
    "crossdresser",
    "sissy",
    "femboy",
    "hentai",
    "rule34",
    "nsfw",
    "xxx",
    "18+",
    "erotic",
    "nude",
    "naked",
    "seductive",
}


# Searches per scene in the topic-subject tier (names + one scene word each).
MAX_CONTEXT_QUERIES = 4


# Bump when acceptance rules change so older cache entries are refetched.
ACCEPTANCE_POLICY = "specific-requests-fall-back-v1"


class ImageSearcher:
    def __init__(
        self,
        target_width: int = TARGET_IMAGE_WIDTH,
        target_height: int = TARGET_IMAGE_HEIGHT,
        safesearch: str = IMAGE_SEARCH_SAFE,
        min_width: int = IMAGE_MIN_WIDTH,
        min_height: int = IMAGE_MIN_HEIGHT,
        max_per_query: int = IMAGE_SEARCH_PER_QUERY,
        context_query: str | None = None,
        context_subject: str | None = None,
    ):
        self.context_query = (context_query or "").strip()
        self.context_subject = context_subject or ""
        self._used_context_urls: set[str] = set()
        self.target_width = target_width
        self.target_height = target_height
        self.safesearch = safesearch
        self.min_width = min_width
        self.min_height = min_height
        self.max_per_query = max_per_query
        IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _is_nsfw(result: dict) -> bool:
        text = (
            f"{result.get('image') or ''} "
            f"{result.get('url') or result.get('source') or ''} "
            f"{result.get('title') or ''}"
        )
        for d in BLOCKED_DOMAINS:
            if re.search(rf"(?:^|[\W_]){re.escape(d)}(?:$|[\W_])", text, re.IGNORECASE):
                return True
        for kw in BLOCKED_KEYWORDS:
            if re.search(
                rf"(?:^|[\W_]){re.escape(kw)}(?:$|[\W_])", text, re.IGNORECASE
            ):
                return True
        return False

    def search_images(self, query: str) -> list[dict]:
        try:
            from ddgs import DDGS

            results = list(
                DDGS().images(
                    query,
                    safesearch=self.safesearch,
                    max_results=self.max_per_query,
                )
            )
            log(f"DDGS image search '{query[:60]}': {len(results)} results", "INFO")
            return results
        except ImportError:
            log("DDGS not installed, cannot search web images", "WARNING")
            return []
        except Exception as e:
            log(f"DDGS image search failed: {e}", "WARNING")
            return []

    def download_image(self, url: str, cache_path: Path) -> bool:
        try:
            resp = requests.get(url, timeout=API_TIMEOUT_IMAGE, stream=True)
            if resp.status_code != 200:
                return False
            content_type = resp.headers.get("Content-Type", "")
            if not content_type.startswith("image/"):
                return False
            with open(cache_path, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
            if cache_path.stat().st_size == 0:
                cache_path.unlink(missing_ok=True)
                return False
            return True
        except Exception as e:
            log(f"Download failed: {url[:60]}... - {e}", "WARNING")
            return False

    def resize_to_fill(self, image_path: Path, output_path: Path):
        # Order matters: text removal runs FIRST (inpainting needs the
        # untouched source, and removed text must not pull the saliency
        # centroid), subject framing SECOND.
        sidecar = None
        if IMAGE_TEXT_REMOVAL:
            from .text_removal import remove_overlay_text

            sidecar = image_path.with_name(image_path.stem + "_notext.jpg")
            remove_overlay_text(image_path, sidecar)
            image_path = sidecar
        if SUBJECT_FRAMING:
            from .image_framing import frame_subject_file

            try:
                frame_subject_file(
                    image_path, output_path, self.target_width, self.target_height
                )
            finally:
                if sidecar is not None:
                    sidecar.unlink(missing_ok=True)
            return
        img = Image.open(image_path).convert("RGB")
        if sidecar is not None:
            # convert() already copied the pixels; the sidecar can go.
            sidecar.unlink(missing_ok=True)
        target_ratio = self.target_width / self.target_height
        img_ratio = img.width / img.height

        if img_ratio > target_ratio:
            new_height = self.target_height
            new_width = int(new_height * img_ratio)
        else:
            new_width = self.target_width
            new_height = int(new_width / img_ratio)

        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

        left = (new_width - self.target_width) // 2
        top = (new_height - self.target_height) // 2
        img = img.crop((left, top, left + self.target_width, top + self.target_height))

        img.save(output_path, "JPEG", quality=85)
        img.close()

    @staticmethod
    def _cache_key(prompt: str, *, legacy_ai: bool = False) -> str:
        # img4 invalidates the old web framing; img3 is read only for AI.
        # Versioned by provider config: legacy hashes predate provenance/fit
        # gating and must never be reused, and a provider change invalidates.
        # The acceptance policy is part of the key: entries made under the
        # ALLOW_UNVERIFIED_IMAGES opt-in, or under an older/laxer policy
        # version, are never served to a stricter run.
        policy = "optin" if ALLOW_UNVERIFIED_IMAGES else "strict"
        version = "img3" if legacy_ai else "img4"
        scheme = f"{version}|{ACCEPTANCE_POLICY}|{policy}|{','.join(IMAGE_PROVIDERS)}|{prompt}"
        return hashlib.sha256(scheme.encode()).hexdigest()[:16]

    @staticmethod
    def _sidecar_path(image_path: Path) -> Path:
        return image_path.with_suffix(".credits.json")

    @classmethod
    def _is_context_photo(cls, image_path: Path) -> bool:
        """True when the sidecar says the photo came from the topic-subject
        tier (readable even when the record is otherwise incomplete)."""
        try:
            data = json.loads(cls._sidecar_path(image_path).read_text("utf-8"))
            return str(data.get("fit", "")).startswith("context-query:")
        except Exception:
            return False

    @classmethod
    def _read_sidecar(cls, image_path: Path) -> dict | None:
        """Parsed provenance record, or None unless it is complete and valid.

        An empty, unparsable or incomplete sidecar is NOT provenance: the
        image is treated as having none."""
        try:
            data = json.loads(cls._sidecar_path(image_path).read_text("utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict) or data.get("schema") != 1:
            return None
        kind = data.get("kind")
        if kind == "ai":
            return data if data.get("license") and data.get("provider") else None
        if kind != "web":
            return None
        required = ("title", "source_page", "image_url", "license", "provider")
        if not all(isinstance(data.get(k), str) and data[k].strip() for k in required):
            return None
        for key in ("source_page", "image_url"):
            if not data[key].startswith(("http://", "https://")):
                return None
        if not isinstance(data.get("license_verified"), bool):
            return None
        return data

    @staticmethod
    def _content_rejection(path: Path, prompt: str) -> str | None:
        """Pixel gate on the downloaded bytes; fails closed if OCR is missing."""
        try:
            reason = image_content.check_image_content(path, prompt)
        except image_content.ContentUnavailableError as exc:
            return f"pixel content could not be checked ({exc})"
        if reason or ALLOW_UNVERIFIED_IMAGES:
            return reason
        try:
            # Broad-class similarity only (see image_subject.VERIFICATION_SCOPE).
            return image_subject.check_subject(path, prompt)
        except image_subject.SubjectUnavailableError as exc:
            return f"pictured subject could not be verified ({exc})"

    @classmethod
    def _usable_cache(
        cls, cached_path: Path, prompt: str, *, ai_only: bool = False
    ) -> bool:
        """Reusable only with a valid provenance record that is still allowed
        (legacy stock, interrupted runs, empty/UNVERIFIED records are
        refetched; so are AI images while the AI fallback is disabled)."""
        if not cached_path.exists():
            return False
        record = cls._read_sidecar(cached_path)
        if record is None or (ai_only and record["kind"] != "ai"):
            return False
        if record["kind"] == "ai":
            # Cached AI bytes are reusable only while the AI fallback that
            # produced them is allowed: IMAGE_AI_FALLBACK=off fails closed
            # here instead of serving them through the web route. An
            # explicitly selected image_source=ai run caches under its own
            # scheme and never passes through this gate - a chosen source is
            # not a fallback.
            return IMAGE_AI_FALLBACK
        if record["kind"] == "web":
            if not ALLOW_UNVERIFIED_IMAGES:
                # A cache hit must pass the same specificity gate as a fresh
                # download, and an opt-in entry is never reused without opt-in.
                if record.get(
                    "unverified_opt_in"
                ) or not image_subject.is_broad_request(prompt):
                    return False
            if not record["license_verified"]:
                return ALLOW_UNVERIFIED_IMAGES
        return True

    def get_images(
        self, prompts: list[str], *, skip_unfilled: bool = False
    ) -> list[str]:
        """Return accepted images in prompt order; optionally skip empty web slots."""
        img_paths = []
        total = len(prompts)

        for i, prompt in enumerate(prompts):
            log(f"Searching web image {i + 1}/{total}: '{prompt[:60]}...'", "INFO")

            cache_key = self._cache_key(prompt)
            cached_path = IMAGE_CACHE_DIR / f"{cache_key}.jpg"
            if self._usable_cache(cached_path, prompt):
                img_paths.append(str(cached_path))
                log(f"  Using cached: {cached_path.name}", "INFO")
                continue

            if IMAGE_AI_FALLBACK:
                # Old web entries need the new framing, but AI fallback images
                # were never framed here and already passed this cache policy.
                legacy_key = self._cache_key(prompt, legacy_ai=True)
                legacy_path = IMAGE_CACHE_DIR / f"{legacy_key}.jpg"
                if self._usable_cache(legacy_path, prompt, ai_only=True):
                    img_paths.append(str(legacy_path))
                    log(f"  Using cached AI fallback: {legacy_path.name}", "INFO")
                    continue

            candidates = self._candidates(prompt)
            if candidates and not ALLOW_UNVERIFIED_IMAGES:
                # No free local check can verify a specific person, team, model,
                # year or event in a picture; only broad classes are acceptable.
                if not image_subject.is_broad_request(prompt):
                    log(
                        "  Request names a specific entity/date/event; web images "
                        "cannot be verified, using the fallback instead",
                        "WARNING",
                    )
                    candidates = []
            downloaded = False
            # Ask for the next contextual batch only when no image has passed
            # the download and pixel checks in the current batch.
            for pending in chain(
                (candidates,), self._context_candidate_batches(prompt)
            ):
                for candidate in pending:
                    url = candidate.url
                    if not url:
                        continue
                    # Without the opt-in a web image needs verified reuse rights AND
                    # a passing pictured-subject check on the downloaded pixels.
                    if not candidate.license and not ALLOW_UNVERIFIED_IMAGES:
                        log(
                            f"  Skipping {candidate.provider} image without verified "
                            "reuse rights (set ALLOW_UNVERIFIED_IMAGES=1 to opt in)",
                            "WARNING",
                        )
                        continue
                    temp_path = (
                        IMAGE_CACHE_DIR
                        / f"dl_{cache_key}_{hashlib.md5(url.encode()).hexdigest()[:8]}.jpg"
                    )
                    if self.download_image(url, temp_path):
                        try:
                            with Image.open(temp_path) as check:
                                actual_w, actual_h = check.size
                            if actual_w < 100 or actual_h < 100:
                                log(
                                    f"  Downloaded image too small ({actual_w}×{actual_h}), skipping",
                                    "WARNING",
                                )
                                temp_path.unlink(missing_ok=True)
                                continue
                            reason = self._content_rejection(temp_path, prompt)
                            if reason:
                                log(
                                    f"  Rejected by pixel content check: {reason}",
                                    "WARNING",
                                )
                                temp_path.unlink(missing_ok=True)
                                continue
                            self.resize_to_fill(temp_path, cached_path)
                            temp_path.unlink(missing_ok=True)
                            img_paths.append(str(cached_path))
                            if candidate.fit_evidence.startswith("context-query:"):
                                self._used_context_urls.add(candidate.url)
                            self._write_provenance_sidecar(
                                cached_path, candidate, prompt
                            )
                            log(
                                f"  Downloaded & processed: {cached_path.name} "
                                f"({candidate.provider}, license: "
                                f"{candidate.license or 'unverified'}, "
                                f"fit: {candidate.fit_evidence})",
                                "INFO",
                            )
                            downloaded = True
                            break
                        except Exception as e:
                            log(f"  Resize failed: {e}", "WARNING")
                            temp_path.unlink(missing_ok=True)

                if downloaded:
                    break
            if not downloaded:
                if not IMAGE_AI_FALLBACK:
                    if skip_unfilled:
                        log(
                            "No admissible image for this optional scene; skipping",
                            "WARNING",
                        )
                        continue
                    log(
                        f"  No image for '{prompt[:60]}': every web candidate "
                        "failed and the AI fallback is disabled "
                        "(IMAGE_AI_FALLBACK=off); aborting before render",
                        "ERROR",
                    )
                    raise RuntimeError(
                        f"Prompt '{prompt}' got no image: web candidates were "
                        "exhausted and IMAGE_AI_FALLBACK is disabled"
                    )
                log(
                    "  Web search failed for prompt, generating via AI instead",
                    "WARNING",
                )
                self._fallback_to_ai([prompt], img_paths)

        self._write_credits_file(img_paths)
        return img_paths

    @classmethod
    def _write_provenance_sidecar(
        cls, image_path: Path, candidate: "image_sources.SourceCandidate", prompt: str
    ) -> None:
        """Persist provenance next to the cached image so credits survive cache hits."""
        try:
            extra = candidate.extra or {}
            is_ai = candidate.provider == "ai"
            record = {
                "schema": 1,
                "kind": "ai" if is_ai else "web",
                "provider": candidate.provider,
                "prompt": prompt,
                "title": candidate.title or ("AI-generated image" if is_ai else ""),
                "image_url": candidate.url,
                "source_page": extra.get("source_page") or "",
                "creator": extra.get("creator") or "",
                "license": candidate.license or "",
                "license_url": extra.get("license_url") or "",
                "license_verified": bool(candidate.license) and not is_ai,
                "fit": candidate.fit_evidence,
                # Say exactly what was (not) verified; never "subject verified".
                "pictured_subject_check": (
                    "not-run"
                    if is_ai
                    else "not-run (ALLOW_UNVERIFIED_IMAGES opt-in)"
                    if ALLOW_UNVERIFIED_IMAGES
                    else image_subject.VERIFICATION_SCOPE
                ),
                "unverified_opt_in": bool(ALLOW_UNVERIFIED_IMAGES and not is_ai),
                "modification": (
                    "Resized and cropped to the video frame; overlay text may "
                    "have been removed and framing adjusted."
                ),
            }
            if not is_ai and not record["source_page"]:
                # The image URL is the only locator some providers expose.
                record["source_page"] = candidate.url
            cls._sidecar_path(image_path).write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            log(f"  Could not write provenance sidecar: {e}", "WARNING")

    @classmethod
    def _write_credits_file(cls, img_paths: list[str]) -> None:
        """Deliver per-image credits next to the video output.

        Reusable-license obligations (title, creator, source page, license and
        its URL, modification notice) come from validated sidecars only. Any
        image without a valid record, or without verified rights, makes the
        file start with a PUBLICATION REVIEW REQUIRED status.
        """
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            blocks: list[str] = []
            needs_review = 0
            for p in img_paths:
                record = cls._read_sidecar(Path(p))
                name = Path(p).name
                if record is None:
                    needs_review += 1
                    note = (
                        "\nScope: generic photo of the video's subject; NOT "
                        "verified to show the scene or event it illustrates. "
                        "Do not caption it as that event."
                        if cls._is_context_photo(Path(p))
                        else ""
                    )
                    blocks.append(
                        f"{name}\nUNVERIFIED: no valid provenance record; "
                        f"review before publishing{note}"
                    )
                    continue
                if record["kind"] == "ai":
                    blocks.append(
                        f"{name}\nAI-generated ({record['provider']}); no "
                        "third-party source or license claimed."
                    )
                    continue
                if not record["license_verified"]:
                    needs_review += 1
                lines = [
                    name,
                    f"Title: {record['title']}",
                    f"Creator: {record.get('creator') or 'not provided by source'}",
                    f"Source: {record['source_page']}",
                    f"Image file: {record['image_url']}",
                    "License: "
                    + (
                        record["license"]
                        if record["license_verified"]
                        else "UNVERIFIED - reuse rights unknown"
                    ),
                ]
                if record.get("license_url"):
                    lines.append(f"License URL: {record['license_url']}")
                if str(record.get("fit", "")).startswith("context-query:"):
                    lines.append(
                        "Scope: generic photo of the video's subject; NOT "
                        "verified to show the scene or event it illustrates. "
                        "Do not caption it as that event."
                    )
                lines.append(f"Changes: {record['modification']}")
                blocks.append("\n".join(lines))
            status = (
                f"PUBLICATION REVIEW REQUIRED: {needs_review} image(s) without "
                "verified reuse rights"
                if needs_review
                else "Rights status: all web images carry a verified reusable license"
            )
            (OUTPUT_DIR / "image_credits.txt").write_text(
                status + "\n\n" + "\n\n".join(blocks) + "\n", encoding="utf-8"
            )
            if needs_review:
                log(status, "WARNING")
        except Exception as e:
            log(f"Could not write image credits file: {e}", "WARNING")

    def _candidates(self, query: str) -> list[image_sources.SourceCandidate]:
        """Provider-ordered candidates with provenance and fit evidence."""
        candidates: list[image_sources.SourceCandidate] = []
        for provider in IMAGE_PROVIDERS:
            if provider == "commons":
                candidates.extend(self._commons_candidates(query))
            elif provider == "ddg":
                candidates.extend(self._ddg_candidates(query))
        return candidates

    def _ddg_candidates(self, query: str) -> list[image_sources.SourceCandidate]:
        """DDG candidates, plus an opt-in short-subject re-query (issue #37).

        Real photo titles never repeat a long scene prompt, so the full-query
        fit filter can reject every result. Under the ALLOW_UNVERIFIED_IMAGES
        opt-in only, DDG is re-queried with the prompt's distinctive subject
        tokens and fit evidence is evaluated against that short query: the
        photo must still prove the subject, and the recorded fit evidence
        names the short query it was actually matched to. An explicit
        "vs"/"versus"/"x" pair keeps its opponent even when first-N
        truncation would otherwise drop it. A retried title stating a number
        the FULL prompt does not contain (wrong year, score or edition) is
        rejected. Without the opt-in the behavior is unchanged: one query,
        same wipes, no retry."""
        raw = [r for r in self.search_images(query) if not self._is_nsfw(r)]
        matched = image_sources.filter_ddg_results(query, raw)
        if matched or not ALLOW_UNVERIFIED_IMAGES:
            return matched
        return self._short_retry_candidates(query)

    def _short_retry_candidates(
        self, query: str
    ) -> list[image_sources.SourceCandidate]:
        short = image_sources.retry_subject_query(query)
        if not short or short == query:
            return []
        log(
            "  No DDG result fit the full prompt; retrying with short subject "
            f"query '{short}' (ALLOW_UNVERIFIED_IMAGES opt-in)",
            "INFO",
        )
        raw = [r for r in self.search_images(short) if not self._is_nsfw(r)]
        retried = image_sources.filter_ddg_results(short, raw)
        # The short query carries no numbers, so fit_evidence cannot see a
        # wrong year, score or edition: reject retried candidates whose
        # title states a number the FULL prompt does not contain.
        kept = [
            c
            for c in retried
            if not image_sources.has_contradictory_number(query, c.title)
        ]
        if len(kept) < len(retried):
            log(
                f"  {len(retried) - len(kept)} retried candidate(s) rejected: "
                "title states a number the full prompt does not contain",
                "INFO",
            )
        for candidate in kept:
            candidate.fit_evidence = (
                f"short-query:'{short}' via {candidate.fit_evidence}"
            )
        return kept

    def _context_candidate_batches(
        self, query: str
    ) -> Iterator[list[image_sources.SourceCandidate]]:
        """Yield one batch at a time, for a bounded list of topic variants.

        Identical opt-in, fit, number and reused-URL gates apply to each
        variant. These photos illustrate the subject, not the specific scene.
        """
        ctx = getattr(self, "context_query", "")
        if not ALLOW_UNVERIFIED_IMAGES or not ctx or ctx == query:
            return
        ctx_tokens = {image_sources._normalize(t) for t in ctx.split()}
        extras = [
            word
            for word in image_sources._eligible_pair_words(query)
            if image_sources._normalize(word) not in ctx_tokens
        ]
        # Distinct, bounded queries grounded in the topic names plus one word
        # of this scene ("Flamengo Samuel", "Flamengo Lino", ...), then the
        # bare topic names. At most MAX_CONTEXT_QUERIES searches per scene.
        queries = [f"{ctx} {word}" for word in extras[: MAX_CONTEXT_QUERIES - 1]]
        queries.append(ctx)
        for ctx_query in queries:
            log(
                "  No scene-specific photo found; trying the topic query "
                f"'{ctx_query}' (generic photo, not the specific scene)",
                "INFO",
            )
            raw = [r for r in self.search_images(ctx_query) if not self._is_nsfw(r)]
            found = image_sources.filter_ddg_results(ctx_query, raw)
            kept = []
            for candidate in found:
                if (
                    candidate.url in self._used_context_urls
                    or image_sources.has_contradictory_number(query, candidate.title)
                ):
                    continue
                reason = image_sources.context_asset_rejection(
                    query, self.context_subject, candidate.title, candidate.url
                )
                if reason:
                    log(f"  Rejected topic candidate: {reason}", "INFO")
                    continue
                kept.append(candidate)
            if not kept:
                continue
            for candidate in kept:
                candidate.fit_evidence = (
                    f"context-query:'{ctx_query}' generic subject photo, not "
                    f"verified to show the scene '{query[:60]}'; via "
                    f"{candidate.fit_evidence}"
                )
            yield kept

    def _commons_candidates(self, query: str) -> list[image_sources.SourceCandidate]:
        return image_sources.search_commons(
            query,
            limit=self.max_per_query,
            min_width=self.min_width,
            min_height=self.min_height,
        )

    def _fallback_to_ai(
        self, remaining_prompts: list[str], collected_paths: list[str]
    ) -> list[str]:
        log(
            f"Falling back to Pollinations.ai for {len(remaining_prompts)} images",
            "INFO",
        )
        headers = {"Authorization": f"Bearer {API_KEY}"}

        for prompt in remaining_prompts:
            cache_key = self._cache_key(prompt)
            cached_path = IMAGE_CACHE_DIR / f"{cache_key}.jpg"
            if self._usable_cache(cached_path, prompt):
                collected_paths.append(str(cached_path))
                continue

            log(f"  AI generating: '{prompt[:60]}...'", "INFO")
            try:
                safe_prompt = quote(prompt)
                seed = random.randint(0, 999999)
                url = f"{IMG_URL}{safe_prompt}?model={MODEL_IMAGE}&width={self.target_width}&height={self.target_height}&seed={seed}&nologo=true"
                resp = requests.get(url, headers=headers, timeout=API_TIMEOUT_IMAGE)
                if resp.status_code == 200:
                    with open(cached_path, "wb") as f:
                        f.write(resp.content)
                    self._write_provenance_sidecar(
                        cached_path,
                        image_sources.SourceCandidate(
                            url=url.split("?")[0],
                            provider="ai",
                            license="AI-generated - no source license",
                            attribution=None,
                            fit_evidence="generated-for-prompt",
                        ),
                        prompt,
                    )
                    collected_paths.append(str(cached_path))
                else:
                    raise Exception(f"HTTP {resp.status_code}")
            except Exception as e:
                log(f"  AI image error: {e}", "ERROR")
                raise

        return collected_paths
