from unittest.mock import AsyncMock, Mock

import pytest

from autoshorts.generators import explainer
from autoshorts.modules.script_generator import (
    ScriptGenerator,
    has_observed_narration_corruption,
)

_BAD = "O time \u4fdd\u8bc1 \u4fdd\u8bc1 \u4fdd\u8bc1 o título."


@pytest.mark.parametrize(
    "text, expected",
    [
        (_BAD, True),
        (f'"{_BAD}"', True),
        ("O time \u4fdd\u8bc1iko o título.", True),
        ("O time \u4fdd\u8bc1iu o título.", True),
        ("Ohtani (大谷翔平) visitou o time.", False),
        ("大谷翔平 chegou para treinar.", False),
        ('O público gritou "大谷翔平, 大谷翔平, 大谷翔平!"', False),
        ('O livro traz a palavra "\u4fdd\u8bc1".', False),
        ("O Spartak (Спартак) pagou ￥100.", False),
    ],
)
def test_only_observed_corruption_is_flagged(text, expected):
    assert has_observed_narration_corruption([text]) is expected


@pytest.mark.parametrize("recover", [True, False])
def test_checker_retries_observed_corruption_without_restoring_it(monkeypatch, recover):
    generator = ScriptGenerator(web_search=False)
    generator.searcher = Mock()
    generator.searcher.search_with_queries.return_value = [{"title": "Report"}]
    generator.searcher.format_context.return_value = "report"
    valid = [
        "O jogo terminou empatado.",
        "O primeiro gol saiu cedo.",
        "A torcida comemorou.",
    ]
    bad = {"verified": True, "corrections": [], "paragraphs": [_BAD, *valid[1:]]}
    good = {"verified": True, "corrections": [], "paragraphs": valid}
    call = Mock(side_effect=[bad, good if recover else bad])
    monkeypatch.setattr(generator, "_make_json_api_call", call)
    assert generator._verify_factual_claims(valid, "futebol") == (
        valid if recover else []
    )
    assert call.call_count == 2
    retry_prompt = call.call_args.args[1]
    assert "texto corrompido" in retry_prompt
    assert "retornou 0 parágrafos" not in retry_prompt
    assert _BAD not in retry_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("images_only", [True, False])
async def test_final_pre_tts_guard_in_both_explainer_paths(monkeypatch, images_only):
    gen = explainer.ExplainerGenerator(subject="futebol", images_only=images_only)
    monkeypatch.setattr(explainer, "setup_directories", Mock())
    background = Mock()
    background.search_and_download.return_value = "fixture.mp4"
    monkeypatch.setattr(
        explainer, "VideoBackgroundManager", Mock(return_value=background)
    )
    script = [_BAD, "O primeiro gol saiu cedo.", "A torcida comemorou."]
    gen.script_generator.generate_script_with_prompts = Mock(return_value=(script, []))
    gen.script_generator.generate_script = Mock(return_value=script)
    gen.tts_system.generate_audio_only = AsyncMock()
    gen.tts_system.generate_audio_and_subtitles = AsyncMock()
    assert await gen.generate() is False
    script_method = (
        gen.script_generator.generate_script_with_prompts
        if images_only
        else gen.script_generator.generate_script
    )
    script_method.assert_called_once_with("futebol")
    gen.tts_system.generate_audio_only.assert_not_called()
    gen.tts_system.generate_audio_and_subtitles.assert_not_called()
