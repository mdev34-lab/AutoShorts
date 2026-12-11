from unittest.mock import AsyncMock, Mock

import pytest
import webvtt

from autoshorts.generators import explainer
from autoshorts.generators.explainer import _image_scene_count
from autoshorts.modules import image_searcher as images
from autoshorts.modules import subtitle_system as sub


@pytest.mark.parametrize(
    ("seconds", "target", "count"),
    [(35.18, 3.0, 12), (35.18, 7.0, 6), (6, 3, 3), (35.18, 0, 12)],
)
def test_scene_count_rounds_up_to_target(seconds, target, count):
    assert _image_scene_count(seconds, target) == count


def test_caption_filter_preserves_portuguese_names_and_hyphen():
    assert (
        sub._clean_caption_text("João viu 大谷翔平 □ às 16h � no Rubro-Negro.")
        == "João viu 大谷翔平 às 16h no Rubro-Negro."
    )
    assert (
        sub._clean_caption_text("O time 保证 保证 保证 o título.") == "O time o título."
    )
    assert sub._clean_caption_text("□ �") == ""


def test_new_tracks_remove_placeholders_in_both_generators(tmp_path):
    path = str(tmp_path / "sample.vtt")
    text = "São Paulo □ às 16h 保证iko."
    sub.SubtitleGenerator.generate_vtt_from_paragraphs([text], 3, path)
    assert list(webvtt.read(path))[0].text == "São Paulo às 16h."
    sub.SubtitleGenerator.generate_vtt_from_sentence_timings([(text, 0, 3)], 3, path)
    caption = list(webvtt.read(path))[0]
    assert (caption.start, caption.end, caption.text) == (
        "00:00:00.000",
        "00:00:03.000",
        "São Paulo às 16h.",
    )


@pytest.mark.parametrize("mode", ["simple", "highlight"])
def test_legacy_placeholder_only_cue_does_not_render(tmp_path, monkeypatch, mode):
    path = tmp_path / "legacy.vtt"
    path.write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n□ � 保证 保证 保证\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sub, "SUBTITLE_MODE", mode)
    assert sub.SubtitleSystem().render_subtitles(str(path), (360, 640)) == []


def test_optional_web_slots_skip_only_misses_without_enabling_ai(monkeypatch, tmp_path):
    searcher = images.ImageSearcher(ai_fallback=False)
    monkeypatch.setattr(images, "IMAGE_AI_FALLBACK", True)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        searcher, "_instance_usable_cache", lambda path, prompt: prompt != "missing"
    )
    monkeypatch.setattr(
        searcher, "_cached_pixel_gate", lambda path, prompt: (True, None)
    )
    monkeypatch.setattr(searcher, "_candidates", lambda prompt: [])
    monkeypatch.setattr(searcher, "_write_credits_file", Mock())
    monkeypatch.setattr(searcher, "_fallback_to_ai", Mock())
    prompts = ["first", "missing", "third", "fourth"]
    expected = [
        str(tmp_path / f"{searcher._instance_cache_key(p)}.jpg")
        for p in ("first", "third", "fourth")
    ]
    assert searcher.get_images(prompts, skip_unfilled=True) == expected
    searcher._fallback_to_ai.assert_not_called()
    with pytest.raises(RuntimeError, match="missing"):
        searcher.get_images(prompts)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "prompt_count", "found", "renders"),
    [(3.0, 12, 5, True), (7.0, 6, 3, True), (3.0, 12, 2, False)],
)
async def test_images_only_uses_available_web_images_above_minimum(
    monkeypatch, tmp_path, target, prompt_count, found, renders
):
    gen = explainer.ExplainerGenerator(subject="futebol", images_only=True)
    monkeypatch.setattr(explainer, "setup_directories", Mock())
    monkeypatch.setattr(explainer, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(explainer, "SCENE_DURATION_SECONDS", target)
    monkeypatch.setattr(
        explainer, "AudioFileClip", Mock(return_value=Mock(duration=35.18))
    )
    paragraphs = ["A torcida chegou.", "O jogo começou.", "O gol saiu cedo."]
    gen.script_generator.generate_script_with_prompts = Mock(
        return_value=(paragraphs, [])
    )
    prompts = [f"photo {i}" for i in range(prompt_count)]
    gen.script_generator.generate_image_prompts_from_script = Mock(return_value=prompts)
    gen.tts_system.generate_audio_only = AsyncMock(return_value="audio.wav")
    paths = [f"accepted-{i}.jpg" for i in range(found)]
    searcher = Mock()
    searcher.get_images.return_value = paths
    monkeypatch.setattr(explainer, "ImageSearcher", Mock(return_value=searcher))
    gen._create_flux_video = Mock()
    assert await gen.generate() is renders
    gen.script_generator.generate_image_prompts_from_script.assert_called_once_with(
        paragraphs, prompt_count
    )
    searcher.get_images.assert_called_once_with(prompts, skip_unfilled=True)
    if renders:
        assert gen._create_flux_video.call_args.args[0] == paths
    else:
        gen._create_flux_video.assert_not_called()


@pytest.mark.parametrize("duration", [float("nan"), float("inf"), None, 0, -1])
def test_invalid_narration_duration_fails_before_image_planning(duration):
    with pytest.raises(ValueError, match="finite positive duration"):
        _image_scene_count(duration, 3)


def test_explicit_empty_prompts_keep_existing_helper_contract(monkeypatch):
    gen = explainer.ExplainerGenerator(subject="futebol", image_source="ai")
    paragraphs = ["O jogo começou."]
    generate = Mock(return_value=[{"ai_prompt": "pitch", "web_query": "field"}])
    monkeypatch.setattr(
        gen.script_generator, "generate_image_prompts_from_script", generate
    )
    monkeypatch.setattr(gen, "_call_pollinations_api", Mock(return_value=["photo.jpg"]))
    assert gen._generate_ai_images("futebol", paragraphs, 4, prompts=[]) == [
        "photo.jpg"
    ]
    generate.assert_called_once_with(paragraphs, 4)
