"""Keep the framing cache bump from spending on unchanged AI fallback content."""

import hashlib
import json
from unittest.mock import Mock

import pytest
from PIL import Image

from autoshorts.modules import image_searcher as mod

PROMPT = "a bowl of fruit on a table"
AI = {"kind": "ai", "provider": "ai", "license": "AI-generated - no source license"}
WEB = {
    "kind": "web",
    "provider": "commons",
    "title": "File: Fruit.jpg",
    "license": "CC BY 4.0",
    "license_verified": True,
    "source_page": "https://example.org/photo",
    "image_url": "https://example.org/photo.jpg",
}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "IMAGE_CACHE_DIR", tmp_path)
    monkeypatch.setattr(mod, "IMAGE_PROVIDERS", ["commons", "ddg"])
    monkeypatch.setattr(mod, "ALLOW_UNVERIFIED_IMAGES", False)
    monkeypatch.setattr(mod, "IMAGE_AI_FALLBACK", True)
    searcher = mod.ImageSearcher()
    candidates = Mock(return_value=[])
    monkeypatch.setattr(searcher, "_candidates", candidates)
    monkeypatch.setattr(searcher, "_context_candidate_batches", Mock(return_value=()))
    monkeypatch.setattr(searcher, "_write_credits_file", Mock())
    provider = Mock(side_effect=AssertionError("unexpected provider request"))
    monkeypatch.setattr(mod.requests, "get", provider)
    # Compute the stock key independently so the migration is actually tested.
    stock = f"img3|{mod.ACCEPTANCE_POLICY}|strict|commons,ddg|{PROMPT}"
    legacy = tmp_path / f"{hashlib.sha256(stock.encode()).hexdigest()[:16]}.jpg"
    return searcher, legacy, candidates, provider


def seed(path, record):
    Image.new("RGB", (120, 140), "green").save(path, "JPEG")
    path.with_suffix(".credits.json").write_text(json.dumps({"schema": 1, **record}))


def test_eligible_legacy_ai_is_reused_without_request(rig):
    searcher, legacy, candidates, provider = rig
    seed(legacy, AI)
    before = legacy.read_bytes()
    assert searcher.get_images([PROMPT]) == [str(legacy)]
    assert legacy.read_bytes() == before
    candidates.assert_not_called()
    provider.assert_not_called()


def test_legacy_web_is_reframed_even_when_ai_fallback_enabled(rig, monkeypatch):
    searcher, legacy, candidates, provider = rig
    seed(legacy, WEB)
    assert searcher._usable_cache(legacy, PROMPT)  # stock would reuse this photo
    candidate = mod.image_sources.SourceCandidate(
        url=WEB["image_url"],
        provider="commons",
        title=WEB["title"],
        license=WEB["license"],
        fit_evidence="test match",
        extra={"source_page": WEB["source_page"]},
    )
    candidates.return_value = [candidate]

    def download(_url, destination):
        Image.new("RGB", (120, 140), "blue").save(destination, "JPEG")
        return True

    monkeypatch.setattr(searcher, "download_image", download)
    monkeypatch.setattr(searcher, "_content_rejection", lambda *_: None)
    new = legacy.parent / f"{searcher._cache_key(PROMPT)}.jpg"
    assert new != legacy
    assert searcher.get_images([PROMPT]) == [str(new)]
    assert searcher._read_sidecar(new)["kind"] == "web"
    assert searcher.get_images([PROMPT]) == [str(new)]
    candidates.assert_called_once_with(PROMPT)
    provider.assert_not_called()


def test_legacy_ai_is_not_served_when_fallback_disabled(rig, monkeypatch):
    searcher, legacy, candidates, provider = rig
    seed(legacy, AI)
    monkeypatch.setattr(mod, "IMAGE_AI_FALLBACK", False)
    assert searcher.get_images([PROMPT], skip_unfilled=True) == []
    candidates.assert_called_once_with(PROMPT)
    provider.assert_not_called()


def test_current_web_entry_takes_precedence_over_legacy_ai(rig):
    searcher, legacy, candidates, provider = rig
    seed(legacy, AI)
    new = legacy.parent / f"{searcher._cache_key(PROMPT)}.jpg"
    seed(new, WEB)
    assert searcher.get_images([PROMPT]) == [str(new)]
    candidates.assert_not_called()
    provider.assert_not_called()
