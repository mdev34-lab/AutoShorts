"""Grounding fallback is visible by default and rejectable before narration."""

from unittest.mock import Mock

import pytest

from autoshorts.modules import script_generator as sg


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.setattr(sg, "SCRIPT_REQUIRE_GROUNDED", False)
    # Fail fast on any unexpected provider request in these tests.
    monkeypatch.setattr(sg, "_post_with_deadline", Mock(side_effect=AssertionError))
    subject = sg.ScriptGenerator(web_search=False)
    subject.web_search = True
    subject.searcher = Mock()
    subject.searcher.search_with_queries.return_value = None
    monkeypatch.setattr(
        subject, "_generate_search_queries", Mock(return_value=["tema"])
    )
    monkeypatch.setattr(
        subject,
        "_generate_draft",
        Mock(
            return_value={
                "title": "Rascunho",
                "draft": ["Primeiro fato.", "Segundo fato.", "Terceiro fato."],
            }
        ),
    )
    return subject


@pytest.mark.parametrize("with_prompts", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_empty_search_fallback(generator, monkeypatch, capsys, with_prompts, strict):
    monkeypatch.setattr(sg, "SCRIPT_REQUIRE_GROUNDED", strict)
    generator.last_script_grounded = True
    generator.generated_title = "Older title"
    if with_prompts:
        paragraphs, prompts = generator.generate_script_with_prompts("Tema")
        assert prompts == []
    else:
        paragraphs = generator.generate_script("Tema")
    if strict:
        assert paragraphs == []
        assert generator.last_script_grounded is None
        assert generator.generated_title is None
        generator._generate_draft.assert_not_called()
    else:
        assert len(paragraphs) == 3
        assert generator.last_script_grounded is False
        assert generator.generated_title == "Rascunho"
        assert "not web-grounded" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["plain", "prompts", "metadata"])
def test_strict_mode_disallows_no_search_routes(generator, monkeypatch, entry):
    monkeypatch.setattr(sg, "SCRIPT_REQUIRE_GROUNDED", True)
    generator.web_search = False
    for name in ("_make_text_api_call", "_generate_script_with_prompts_single"):
        monkeypatch.setattr(generator, name, Mock(side_effect=AssertionError))
    calls = {
        "plain": (generator.generate_script, ("Tema",), []),
        "prompts": (generator.generate_script_with_prompts, ("Tema",), ([], [])),
        "metadata": (
            generator.generate_script_from_metadata,
            ("Título", "Descrição"),
            [],
        ),
    }
    call, args, expected = calls[entry]
    assert call(*args) == expected
    assert generator.last_script_grounded is None
    generator._make_text_api_call.assert_not_called()
    generator._generate_script_with_prompts_single.assert_not_called()


@pytest.mark.parametrize("with_prompts", [False, True])
def test_strict_mode_preserves_grounded_path(generator, monkeypatch, with_prompts):
    monkeypatch.setattr(sg, "SCRIPT_REQUIRE_GROUNDED", True)
    paragraphs = ["Primeiro fato.", "Segundo fato.", "Terceiro fato."]
    generator.searcher.search_with_queries.return_value = [
        {"url": "https://example.test"}
    ]
    generator.searcher.format_context.return_value = "Fontes de teste"
    for name in (
        "_make_text_api_call",
        "_generate_script_with_context",
        "_verify_factual_claims",
    ):
        monkeypatch.setattr(generator, name, Mock(return_value=paragraphs))
    monkeypatch.setattr(
        generator, "_generate_title_from_script", Mock(return_value="Tema")
    )
    if with_prompts:
        assert generator.generate_script_with_prompts("Tema") == (paragraphs, [])
    else:
        assert generator.generate_script("Tema") == paragraphs
    assert generator.last_script_grounded is True
    generator._generate_draft.assert_not_called()
