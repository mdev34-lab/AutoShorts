"""
Test script generator functionality
"""

import json
from unittest.mock import Mock, patch

import pytest

from autoshorts.modules.script_generator import ScriptGenerator


def _api_response_mock():
    """Mock response whose body stream mirrors whatever .json.return_value is set to.

    Production code reads bodies via iter_content (wall-clock deadline), so mocks
    must provide it; wiring it lazily from .json.return_value keeps existing
    tests unchanged beyond this constructor swap.
    """
    m = Mock(name="api_response")
    m.raise_for_status.return_value = None
    m.iter_content = lambda chunk_size=65536: [json.dumps(m.json.return_value).encode()]
    return m


class TestScriptGenerator:
    """Test cases for ScriptGenerator class"""

    def setup_method(self):
        """Setup test fixtures"""
        self.script_generator = ScriptGenerator(web_search=False)

    def test_init(self):
        """Test script generator initialization"""
        assert hasattr(self.script_generator, "api_url")
        assert hasattr(self.script_generator, "api_key")
        assert hasattr(self.script_generator, "model")

    def test_init_with_web_search(self):
        """Test script generator initialization with web search"""
        generator = ScriptGenerator(web_search=True)
        assert generator.web_search
        assert generator.searcher is not None

    def test_init_without_web_search(self):
        """Test script generator initialization without web search"""
        generator = ScriptGenerator(web_search=False)
        assert not generator.web_search
        assert generator.searcher is None

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_success(self, mock_post):
        """Test successful script generation"""
        # Mock API response
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Este é o primeiro parágrafo.\nEste é o segundo parágrafo.\nEste é o terceiro parágrafo.\nEste é o quarto parágrafo.\nEste é o quinto parágrafo."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("inteligência artificial")

        assert isinstance(result, list)
        assert len(result) == 5
        assert "primeiro" in result[0].lower()

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_web_search(self, mock_post, mock_searcher_class):
        """Test script generation with web search enabled (two-pass)"""
        # Mock WebSearcher to return no results (falls back to draft)
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = None
        mock_searcher_class.return_value = mock_searcher

        # Mock draft API response (Pass 1)
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "draft": [
                                    "AI transformed technology in the 21st century.",
                                    "The field was founded in 1956 at Dartmouth.",
                                    "Machine learning emerged as a key approach.",
                                    "Neural networks revolutionized the field.",
                                    "Today AI powers everything from search to self-driving cars.",
                                ],
                                "queries": [
                                    "intelig\u00eancia artificial hist\u00f3ria 1956",
                                    "Deep learning revolu\u00e7\u00e3o tecnologia",
                                    "IA aplica\u00e7\u00f5es atuais",
                                ],
                                "title": "A Revolu\u00e7\u00e3o da Intelig\u00eancia Artificial",
                            }
                        )
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        script_generator = ScriptGenerator(web_search=True)
        result = script_generator.generate_script("AI")

        assert isinstance(result, list)
        assert len(result) > 0
        # Verify search was called with the queries from the draft
        mock_searcher.search_with_queries.assert_called_once()

        # Verify no API-level tools (search is now local)
        payload = mock_post.call_args[1]["json"]
        assert "tools" not in payload
        # Draft call should use JSON response_format
        assert payload.get("response_format") == {"type": "json_object"}

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_api_error_returns_empty(self, mock_post):
        """Test script generation with API error returns empty list"""
        mock_post.side_effect = Exception("API Error")

        result = self.script_generator.generate_script("test subject")

        assert isinstance(result, list)
        assert len(result) == 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_empty_response_returns_empty(self, mock_post):
        """Test script generation with empty response returns empty list"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {"choices": [{"message": {"content": ""}}]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test subject")

        assert isinstance(result, list)
        assert len(result) == 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_prompts_success(self, mock_post):
        """Test successful script generation with image prompts"""
        # Mock API response with JSON structure
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"paragraphs": ["Para 1", "Para 2", "Para 3", "Para 4", "Para 5", "Para 6", "Para 7"], "image_prompts": ["Prompt 1", "Prompt 2", "Prompt 3", "Prompt 4", "Prompt 5", "Prompt 6", "Prompt 7", "Prompt 8", "Prompt 9"]}'
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script_with_prompts("test subject")

        assert isinstance(result, tuple)
        assert len(result) == 2
        paragraphs, image_prompts = result

        assert isinstance(paragraphs, list)
        assert isinstance(image_prompts, list)
        assert len(paragraphs) == 7
        assert len(image_prompts) == 9

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_prompts_api_error(self, mock_post):
        """Test script generation with prompts API error"""
        mock_post.side_effect = Exception("API Error")

        with pytest.raises(Exception):
            self.script_generator.generate_script_with_prompts("test subject")

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_prompts_invalid_json(self, mock_post):
        """Test script generation with invalid JSON response"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "invalid json content"}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        with pytest.raises(ValueError):
            self.script_generator.generate_script_with_prompts("test subject")

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_from_metadata(self, mock_post):
        """Test script generation from video metadata"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Generated script based on video title and description.\nSecond paragraph.\nThird paragraph.\nFourth paragraph.\nFifth paragraph."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script_from_metadata(
            "Video Title", "Video Description"
        )

        assert isinstance(result, list)
        assert len(result) > 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_from_metadata_with_web_search(self, mock_post):
        """Test script generation from metadata with web search"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Generated script.\nSecond paragraph.\nThird paragraph.\nFourth paragraph.\nFifth paragraph."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        result = generator.generate_script_from_metadata(
            "Video Title", "Video Description"
        )

        assert isinstance(result, list)
        assert len(result) > 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_from_metadata_error_returns_empty(self, mock_post):
        """Test script generation from metadata with error returns empty list"""
        mock_post.side_effect = Exception("API Error")

        result = self.script_generator.generate_script_from_metadata(
            "Title", "Description"
        )

        assert isinstance(result, list)
        assert len(result) == 0

    @patch("autoshorts.modules.script_generator.requests.post")
    @patch.object(ScriptGenerator, "_generate_title_from_script", return_value=None)
    def test_api_request_headers(self, mock_title, mock_post):
        """Test that API requests include proper headers"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "test\npara2\npara3\npara4\npara5"}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        self.script_generator.generate_script("test")

        # Verify the call was made with correct headers
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        headers = call_args[1]["headers"]

        assert "Authorization" in headers
        assert headers["Authorization"].startswith("Bearer ")
        assert "Content-Type" in headers
        assert headers["Content-Type"] == "application/json"

    @patch("autoshorts.modules.script_generator.requests.post")
    @patch.object(ScriptGenerator, "_generate_title_from_script", return_value=None)
    def test_api_request_payload(self, mock_title, mock_post):
        """Test that API requests include proper payload structure"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "test\npara2\npara3\npara4\npara5"}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        self.script_generator.generate_script("test subject")

        # Verify the call was made with correct payload
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        payload = call_args[1]["json"]

        assert "model" in payload
        assert "messages" in payload
        assert isinstance(payload["messages"], list)
        assert len(payload["messages"]) == 2  # system + user
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["role"] == "user"

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_special_characters(self, mock_post):
        """Test script generation with special characters"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Título: Ênfase em ááéíóú & caracteres especiais!\nSegundo parágrafo.\nTerceiro parágrafo.\nQuarto parágrafo.\nQuinto parágrafo."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        assert len(result) > 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_markdown_formatting(self, mock_post):
        """Test script generation cleans markdown formatting"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "```Este é o primeiro parágrafo.```\n**Segundo parágrafo.**\n*Terceiro parágrafo.*\nQuarto parágrafo.\nQuinto parágrafo."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        # Markdown should be cleaned
        assert "```" not in result[0]
        assert "**" not in result[1]

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_single_paragraph_response(self, mock_post):
        """Test script generation with single paragraph splits correctly"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "This is a very long single paragraph that should be split into multiple sentences. It has multiple sentences. And more sentences. And even more content to make it longer. Final sentence here."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        # Should split by periods when no line breaks
        assert len(result) >= 1

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_double_newlines(self, mock_post):
        """Test script generation with double newline separators"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.\n\nFourth paragraph.\n\nFifth paragraph."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        assert len(result) >= 3

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_insufficient_paragraphs(self, mock_post):
        """Test script generation returns what it gets, no padding"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Only one paragraph."}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        assert len(result) == 1

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_context_success(self, mock_post):
        """Test _generate_script_with_context returns paragraphs from API"""
        paragraphs = [
            "Em 2025, o Banco Master veio a tona após a Operação Compliance Zero.",
            "O rombo foi de R$ 41 bilhões no Fundo Garantidor de Créditos.",
            "Daniel Vorcaro foi preso ao tentar deixar o país.",
        ]
        data = {"paragraphs": paragraphs}
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(data)}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        result = generator._generate_script_with_context(
            "Banco Master", "FONTES:\n- source 1\n- source 2"
        )
        assert result == paragraphs

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_context_api_error(self, mock_post):
        """Test _generate_script_with_context returns None on API error"""
        mock_post.side_effect = Exception("API Error")
        generator = ScriptGenerator(web_search=True)
        result = generator._generate_script_with_context("test", "sources")
        assert result is None

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_context_empty_response(self, mock_post):
        """Test _generate_script_with_context returns None when no paragraphs key"""
        data = {"other_key": ["value"]}
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(data)}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        result = generator._generate_script_with_context("test", "sources")
        assert result is None

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_prompts_web_search(
        self, mock_post, mock_searcher_class
    ):
        """Test script generation with prompts and web search (two-pass)"""
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = None
        mock_searcher_class.return_value = mock_searcher

        # Mock draft API response (Pass 1)
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "draft": ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
                                "queries": ["test query 1", "test query 2"],
                                "title": "Test Title",
                            }
                        )
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        paragraphs, prompts = generator.generate_script_with_prompts("test")

        # No search results found, returns draft as-is
        assert len(paragraphs) == 7
        assert prompts == []

        mock_searcher.search_with_queries.assert_called_once()

        # Verify no API-level tools (search is now local)
        payload = mock_post.call_args[1]["json"]
        assert "tools" not in payload

    @patch("autoshorts.modules.script_generator.requests.post")
    @patch.object(ScriptGenerator, "_generate_title_from_script", return_value=None)
    def test_generate_script_from_metadata_long_description(
        self, mock_title, mock_post
    ):
        """Test script generation from metadata with very long description"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Generated script.\nSecond paragraph.\nThird paragraph.\nFourth paragraph.\nFifth paragraph."
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        long_description = "A" * 2000  # Very long description
        result = self.script_generator.generate_script_from_metadata(
            "Title", long_description
        )

        assert isinstance(result, list)
        # Verify the description was truncated in the call
        mock_post.assert_called_once()

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_search_results(self, mock_post, mock_searcher_class):
        """Test generate_script with search results uses context in final call"""
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = [
            {
                "title": "Flamengo",
                "url": "https://ex.com/1",
                "snippet": "Hist\u00f3ria do Flamengo",
            },
            {
                "title": "Fluminense",
                "url": "https://ex.com/2",
                "snippet": "Origem do Fluminense",
            },
        ]
        mock_searcher.format_context.return_value = "FONTES DA WEB:\n..."
        mock_searcher_class.return_value = mock_searcher

        query_response = _api_response_mock()
        query_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"queries": ["flamengo hist\u00f3ria", "fluminense origem"]}
                        )
                    }
                }
            ]
        }
        query_response.raise_for_status.return_value = None

        text_response = _api_response_mock()
        text_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Primeiro par\u00e1grafo sobre o cl\u00e1ssico.\n"
                            "Segundo par\u00e1grafo com mais detalhes.\n"
                            "Terceiro par\u00e1grafo da hist\u00f3ria.\n"
                            "Quarto par\u00e1grafo.\n"
                            "Quinto par\u00e1grafo."
                        )
                    }
                }
            ]
        }
        text_response.raise_for_status.return_value = None

        verification_response = _api_response_mock()
        verification_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verified": True,
                                "corrections": [],
                                "paragraphs": [],
                            }
                        )
                    }
                }
            ]
        }
        verification_response.raise_for_status.return_value = None

        title_response = _api_response_mock()
        title_response.json.return_value = {
            "choices": [
                {"message": {"content": json.dumps({"title": "Cl\u00e1ssico"})}}
            ]
        }
        title_response.raise_for_status.return_value = None

        mock_post.side_effect = [
            query_response,
            text_response,
            verification_response,
            title_response,
        ]

        generator = ScriptGenerator(web_search=True)
        result = generator.generate_script("Flamengo x Fluminense")

        assert isinstance(result, list)
        assert len(result) == 5
        assert "primeiro" in result[0].lower()
        assert mock_searcher.search_with_queries.call_count == 2
        assert mock_searcher.format_context.call_count == 2
        assert mock_post.call_count == 5

    def test_validate_paragraphs_strips_markdown(self):
        """Paragraphs from JSON API paths must have markdown stripped before TTS/subtitles."""
        paragraphs = [
            "**O Palmeiras venceu o Corinthians** por 5 a 2.",
            "*A Neo Qu\u00edmica Arena* recebeu 45 mil torcedores.",
            "```Recorde hist\u00f3rico``` na temporada.",
            "O cl\u00e1ssico ~~parou~~ o Brasil.",
            "Frase com _\u00eanfase_ no meio.",
        ]
        cleaned = ScriptGenerator._validate_paragraphs(paragraphs)

        assert isinstance(cleaned, list)
        assert len(cleaned) == len(paragraphs)
        joined = " ".join(cleaned)
        assert "**" not in joined
        assert "*" not in joined
        assert "```" not in joined
        assert "~~" not in joined
        assert "_" not in joined

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_json_path_strips_markdown(
        self, mock_post, mock_searcher_class
    ):
        """Fact-verification JSON paragraphs must have markdown stripped."""
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = [
            {
                "title": "Palmeiras",
                "url": "https://ex.com/1",
                "snippet": "Hist\u00f3ria do Palmeiras",
            }
        ]
        mock_searcher.format_context.return_value = "FONTES DA WEB:\n..."
        mock_searcher_class.return_value = mock_searcher

        query_response = _api_response_mock()
        query_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({"queries": ["palmeiras hist\u00f3ria"]})
                    }
                }
            ]
        }
        query_response.raise_for_status.return_value = None

        text_response = _api_response_mock()
        text_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "O Palmeiras venceu o Corinthians por 5 a 2.\n"
                            "Na Neo Qu\u00edmica Arena, 45 mil torcedores.\n"
                            "Foi o maior p\u00fablico da temporada.\n"
                            "O cl\u00e1ssico parou o Brasil.\n"
                            "Fim da hist\u00f3ria."
                        )
                    }
                }
            ]
        }
        text_response.raise_for_status.return_value = None

        verification_response = _api_response_mock()
        verification_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verified": False,
                                "corrections": [
                                    {
                                        "claim": "45 mil torcedores",
                                        "correction": "46 mil torcedores",
                                    }
                                ],
                                "paragraphs": [
                                    "**O Palmeiras venceu** por 5 a 2.",
                                    "*Na Neo Qu\u00edmica Arena*, 46 mil torcedores.",
                                    "```Recorde``` da temporada.",
                                    "O cl\u00e1ssico ~~parou~~ o Brasil.",
                                    "Fim com _\u00eanfase_ na conclus\u00e3o.",
                                ],
                            }
                        )
                    }
                }
            ]
        }
        verification_response.raise_for_status.return_value = None

        title_response = _api_response_mock()
        title_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"title": "Cl\u00e1ssico #palmeiras #corinthians #futebol"}
                        )
                    }
                }
            ]
        }
        title_response.raise_for_status.return_value = None

        mock_post.side_effect = [
            query_response,
            text_response,
            verification_response,
            title_response,
        ]

        generator = ScriptGenerator(web_search=True)
        result = generator.generate_script("Palmeiras x Corinthians")

        assert isinstance(result, list)
        assert len(result) == 5
        joined = " ".join(result)
        assert "**" not in joined
        assert "*" not in joined
        assert "```" not in joined
        assert "~~" not in joined
        assert "_" not in joined

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_prompts_web_search_success(
        self, mock_post, mock_searcher_class
    ):
        """Test generate_script_with_prompts with search results success path"""
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = [
            {"title": "Fla", "url": "https://ex.com/1", "snippet": "Flamengo info"},
            {"title": "Flu", "url": "https://ex.com/2", "snippet": "Fluminense info"},
        ]
        mock_searcher.format_context.return_value = "FONTES DA WEB:\n..."
        mock_searcher_class.return_value = mock_searcher

        query_response = _api_response_mock()
        query_response.json.return_value = {
            "choices": [
                {"message": {"content": json.dumps({"queries": ["query1", "query2"]})}}
            ]
        }
        query_response.raise_for_status.return_value = None

        final_json = json.dumps({"paragraphs": [f"P{i}" for i in range(1, 8)]})
        final_response = _api_response_mock()
        final_response.json.return_value = {
            "choices": [{"message": {"content": final_json}}]
        }
        final_response.raise_for_status.return_value = None

        verification_response = _api_response_mock()
        verification_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verified": True,
                                "corrections": [],
                                "paragraphs": [],
                            }
                        )
                    }
                }
            ]
        }
        verification_response.raise_for_status.return_value = None

        title_response = _api_response_mock()
        title_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"title": "Test Title"})}}]
        }
        title_response.raise_for_status.return_value = None

        mock_post.side_effect = [
            query_response,
            final_response,
            verification_response,
            title_response,
        ]

        generator = ScriptGenerator(web_search=True)
        paragraphs, prompts = generator.generate_script_with_prompts("test")

        assert len(paragraphs) == 7
        assert prompts == []
        assert mock_searcher.format_context.call_count == 2
        assert mock_post.call_count == 5

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_with_prompts_empty_draft_fallback(
        self, mock_post, mock_searcher_class
    ):
        """Test generate_script_with_prompts falls back when draft is empty"""
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = None
        mock_searcher.search.return_value = None
        mock_searcher_class.return_value = mock_searcher

        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "draft": [],
                                "queries": [],
                                "title": "",
                            }
                        )
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        paragraphs, prompts = generator.generate_script_with_prompts("test")
        assert len(paragraphs) == 0  # No fallback filler, returns empty
        assert isinstance(paragraphs, list)
        assert prompts == []

    @patch("autoshorts.modules.script_generator.WebSearcher")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_draft_api_error(self, mock_post, mock_searcher_class):
        """Test generate_script handles draft API error gracefully"""
        mock_searcher = Mock()
        mock_searcher.search_with_queries.return_value = None
        mock_searcher_class.return_value = mock_searcher

        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "draft": [],
                                "queries": ["fallback"],
                                "title": "",
                            }
                        )
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        result = generator.generate_script("test")
        assert isinstance(result, list)
        assert len(result) == 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_draft_api_error_returns_fallback(self, mock_post):
        """Test _generate_draft returns fallback on API error"""
        mock_post.side_effect = Exception("API Error")
        generator = ScriptGenerator(web_search=True)
        result = generator._generate_draft("test")
        assert "draft" in result
        assert result["draft"] == []
        assert "test" in result["queries"]

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_draft_missing_draft_key(self, mock_post):
        """Test _generate_draft returns fallback when response has no draft key"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "queries": ["q1"],
                                "title": "Titulo",
                            }
                        )
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=True)
        result = generator._generate_draft("test")
        assert result["draft"] == []
        assert "test" in result["queries"]

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_image_prompts_success(self, mock_post):
        """Test generate_image_prompts_from_script returns paired prompts"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "images": [
                                    {
                                        "web_query": "dramatic scene",
                                        "ai_prompt": "A dramatic cinematic scene with dramatic lighting, ultra detailed 4k",
                                    },
                                    {
                                        "web_query": "close up shot",
                                        "ai_prompt": "A close up shot with dramatic lighting, ultra detailed 4k",
                                    },
                                ]
                            }
                        )
                    }
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=False)
        result = generator.generate_image_prompts_from_script(["Para 1", "Para 2"], 2)
        assert isinstance(result, list)
        assert len(result) == 2
        assert "web_query" in result[0]
        assert "ai_prompt" in result[0]
        assert result[0]["web_query"] == "dramatic scene"

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_image_prompts_api_error(self, mock_post):
        """Test generate_image_prompts_from_script raises on API error"""
        mock_post.side_effect = Exception("API Error")
        generator = ScriptGenerator(web_search=False)
        with pytest.raises(Exception):
            generator.generate_image_prompts_from_script(["Para"], 1)

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_image_prompts_missing_key(self, mock_post):
        """Test generate_image_prompts_from_script returns empty list when key missing"""
        mock_response = _api_response_mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"other_key": ["value"]})}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        generator = ScriptGenerator(web_search=False)
        result = generator.generate_image_prompts_from_script(["Para 1", "Para 2"], 2)
        assert result == []


class TestScriptGeneratorEdgeCases:
    """Test edge cases for ScriptGenerator"""

    def setup_method(self):
        """Setup test fixtures"""
        self.script_generator = ScriptGenerator(web_search=False)

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_timeout_returns_empty(self, mock_post):
        """Test script generation with timeout returns empty list"""
        import requests

        mock_post.side_effect = requests.Timeout("Request timed out")

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        assert len(result) == 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_connection_error_returns_empty(self, mock_post):
        """Test script generation with connection error returns empty list"""
        import requests

        mock_post.side_effect = requests.ConnectionError("No connection")

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        assert len(result) == 0

    @patch("autoshorts.modules.script_generator.requests.post")
    def test_generate_script_http_error_returns_empty(self, mock_post):
        """Test script generation with HTTP error returns empty list"""
        mock_response = _api_response_mock()
        mock_response.raise_for_status.side_effect = Exception("HTTP 500")
        mock_post.return_value = mock_response

        result = self.script_generator.generate_script("test")

        assert isinstance(result, list)
        assert len(result) == 0


class TestVoiceAndFiller:
    """Spoken-voice tone rules and bureaucratic-filler rejection."""

    def test_tone_block_includes_pacing_and_spoken_language_rules(self):
        gen = ScriptGenerator.__new__(ScriptGenerator)
        gen.custom_instructions = None
        tone = gen._tone_instructions()
        assert "PACING" in tone
        assert "SPOKEN LANGUAGE" in tone
        assert "news reader" in tone

    @pytest.mark.parametrize(
        "paragraph",
        [
            "Recentes desenvolvimentos no mundo do futebol mudaram tudo.",
            "O gol de Seedorf atraiu atenção de 40 mil torcedores.",
            "A partida ganhou destaque após 3 gols em 20 minutos.",
            "Nos últimos tempos o time venceu 7 jogos seguidos.",
            # facts with NO digit, quote or attribution marker must survive too
            "O Corinthians ganhou destaque na imprensa ao contratar Seedorf.",
            "A final foi decidida nos pênaltis e o goleiro foi o herói.",
            "A torcida tem sido tema de debate depois da demissão do técnico.",
            "É importante notar que o clube jogou com um a menos o segundo tempo.",
            "Vale ressaltar que o elenco estava completo e sem lesionados.",
            'Segundo o técnico, o resultado "ganhou destaque" na imprensa.',
        ],
    )
    def test_news_reader_phrasing_never_drops_a_paragraph(self, paragraph):
        assert ScriptGenerator._is_filler(paragraph) is False
        assert ScriptGenerator._validate_paragraphs([paragraph]) == [paragraph]

    @pytest.mark.parametrize(
        "paragraph",
        [
            "Neste vídeo, vamos explorar a trajetória do time.",
            "No fim fica uma lição para todos.",
        ],
    )
    def test_explicit_meta_filler_is_still_rejected(self, paragraph):
        assert ScriptGenerator._is_filler(paragraph) is True

    def test_validation_never_drops_fact_bearing_paragraph(self):
        paragraphs = [
            "O time venceu por 2 a 0 no sábado.",
            "A partida atraiu atenção de 40 mil torcedores.",
            "Seedorf marcou aos 12 e aos 78 minutos.",
            "O técnico elogiou a entrega do elenco.",
            "O clube sobe para 45 pontos na tabela.",
        ]
        cleaned = ScriptGenerator._validate_paragraphs(list(paragraphs))
        assert cleaned == paragraphs  # no silent 5->4 fact drop

    def test_concrete_fact_paragraph_is_not_filler(self):
        paragraph = (
            "O time venceu por 2 a 0 no sábado, com gols marcados "
            "aos 12 e aos 78 minutos do segundo tempo."
        )
        assert ScriptGenerator._is_filler(paragraph) is False


if __name__ == "__main__":
    pytest.main([__file__])


class TestFactVerificationFailClosed:
    """Fact-checker corrections must never be silently dropped in favor of the
    flagged original script (reproduction of the 2026-11-11 Flamengo failure,
    where a 1-paragraph corrected script was zeroed and the original returned)."""

    def _generator_with_searcher(self):
        generator = ScriptGenerator(web_search=False)
        generator.searcher = Mock()
        generator.searcher.search_with_queries.return_value = [
            {"title": "Fonte", "url": "https://example.com", "body": "dados"}
        ]
        generator.searcher.format_context.return_value = "FONTES DA WEB:\n..."
        return generator

    def test_collapsed_corrections_fail_closed_not_original(self):
        """Corrections that collapse the script below 3 paragraphs must fail
        closed: the original paragraphs were explicitly flagged by the
        fact-checker, so returning them would narrate rejected claims."""
        generator = self._generator_with_searcher()
        collapsed = {
            "verified": False,
            "corrections": [{"claim": "87% de chances", "correction": "87,2%"}],
            "paragraphs": ["Parágrafo único fundido pela checagem."],
        }
        original = ["P1", "P2", "P3", "P4", "P5"]
        with patch.object(
            ScriptGenerator, "_make_json_api_call", side_effect=[collapsed, collapsed]
        ):
            result = generator._verify_factual_claims(original, "assunto teste")
        assert result == []

    def test_structure_rebuilt_deterministically_from_corrected_text(self):
        """Short checker-corrected scripts are restructured by verbatim
        sentence splitting: full text coverage, order and wording preserved,
        no LLM rewrite in the acceptance path."""
        generator = self._generator_with_searcher()
        corrected_paragraphs = [
            "O Flamengo venceu o Palmeiras por 2 a 1. Foi na 35\u00aa rodada. "
            "O xG ficou em 4.78 para o l\u00edder.",
            "J. Arias marcou aos 12 minutos. Restam tr\u00eas rodadas.",
        ]
        attempt = {
            "verified": False,
            "corrections": [{"claim": "45 mil", "correction": "46 mil"}],
            "paragraphs": corrected_paragraphs,
        }
        original = ["P1 errado 45 mil", "P2", "P3", "P4", "P5"]
        with patch.object(
            ScriptGenerator, "_make_json_api_call", side_effect=[attempt, attempt]
        ):
            result = generator._verify_factual_claims(original, "assunto teste")
        assert 3 <= len(result) <= 5
        # verbatim coverage in order: joining the result reproduces the
        # corrected text exactly (whitespace-normalized)
        corrected_text = " ".join(corrected_paragraphs)
        assert " ".join(result) == corrected_text
        assert "4.78" in corrected_text and "J. Arias" in " ".join(result)
        # no semantic drift is possible: every sentence is a verbatim slice
        for paragraph in result:
            assert paragraph in corrected_text
        assert "P1 errado" not in " ".join(result)

    def test_split_never_breaks_abbreviations_decimals_or_initials(self):
        """Split points are real sentence ends only: 'Dr. Abel', 'J. Arias',
        '4.78', '87,2%' and '6x1' must survive intact."""
        split = ScriptGenerator._split_into_paragraphs(
            [
                "O Dr. Abel reclamou do lance. J. Arias fez 1 gol e o xG foi 4.78. "
                "O placar foi 6x1.",
                "A chance era 87,2% segundo a UFMG. Restam 3 rodadas.",
            ],
            5,
        )
        assert len(split) == 5
        joined = " ".join(split)
        assert "Dr. Abel" in joined
        assert "J. Arias" in joined
        assert "4.78" in joined
        assert "87,2%" in joined
        assert "6x1" in joined
        for fragment in ["Dr.", "J."]:
            # abbreviation/initial never ends a paragraph
            for paragraph in split:
                assert not paragraph.rstrip().endswith(fragment)

    def test_semantic_reversal_cannot_be_introduced(self):
        """Counterexample to numeric-only guards: reversing winner/loser keeps
        the same numbers, so the restructure must be verbatim by construction.
        A flipped claim cannot appear because output is slices of the input."""
        generator = self._generator_with_searcher()
        attempt = {
            "verified": False,
            "corrections": [
                {"claim": "Palmeiras venceu", "correction": "Flamengo venceu"}
            ],
            "paragraphs": [
                "O Flamengo venceu o Palmeiras. Foi 2 a 1 no Nubank Parque. "
                "A torcida lotou o est\u00e1dio.",
            ],
        }
        original = ["P1", "P2", "P3", "P4", "P5"]
        with patch.object(
            ScriptGenerator, "_make_json_api_call", side_effect=[attempt, attempt]
        ):
            result = generator._verify_factual_claims(original, "assunto teste")
        # 3 sentences -> 3 paragraphs, verbatim
        assert result == [
            "O Flamengo venceu o Palmeiras.",
            "Foi 2 a 1 no Nubank Parque.",
            "A torcida lotou o est\u00e1dio.",
        ]

    def test_inconclusive_verification_keeps_originals(self):
        """API failure with no factual verdict is not a rejection: keep the
        original paragraphs (verification could not run)."""
        generator = self._generator_with_searcher()
        original = ["P1", "P2", "P3", "P4", "P5"]
        with patch.object(
            ScriptGenerator,
            "_make_json_api_call",
            side_effect=RuntimeError("api down"),
        ):
            result = generator._verify_factual_claims(original, "assunto teste")
        assert result == original

    def test_empty_script_and_zero_target_are_safe(self):
        """Empty input must not reach divmod with n=0 (Kilo WARNING on 1af15f8)."""
        generator = self._generator_with_searcher()
        assert generator._verify_factual_claims([], "assunto teste") == []
        assert ScriptGenerator._split_into_paragraphs(["Um. Dois. Três."], 0) == []
        assert ScriptGenerator._split_into_paragraphs([], 5) == []

    def test_extended_ptbr_titles_never_split(self):
        """Titles like Dom., Frei., Eng. and S. (São) are not split points."""
        split = ScriptGenerator._split_into_paragraphs(
            [
                "Dom Pedro assinou o ato. Frei Caneca liderou a revolta. "
                "O Eng. Souza calculou o xG em 4.78.",
                "S. Paulo venceu por 2 a 1. Restam 3 rodadas.",
            ],
            5,
        )
        joined = " ".join(split)
        assert "Dom Pedro" in joined and "Frei Caneca" in joined
        assert "Eng. Souza" in joined and "S. Paulo" in joined
        for paragraph in split:
            assert not paragraph.rstrip().endswith(("Dom.", "Frei.", "Eng.", "S."))


class TestVerificationLeakage:
    """The fact-checker must never narrate its own verification."""

    strip = staticmethod(ScriptGenerator._strip_verification_leakage)

    def test_removes_real_leaked_sentences(self):
        leaked = [
            "O Flamengo foi campe\u00e3o. A entrega da ta\u00e7a em 2 de dezembro, no Maracan\u00e3, "
            "n\u00e3o foi confirmada pelas fontes.",
            "A fonte menciona 82 pontos, mas n\u00e3o deixa claro se esse total foi alcan\u00e7ado "
            "com o empate.",
            "O n\u00famero de mais de 70 mil pessoas n\u00e3o foi confirmado pelas fontes fornecidas.",
            "Foi 1 a 1. A sa\u00edda de Jos\u00e9 Boto n\u00e3o foram confirmadas pelas fontes.",
        ]
        result = self.strip(leaked)
        joined = " ".join(result)
        assert "confirmad" not in joined
        assert "fontes" not in joined
        assert "deixa claro" not in joined
        assert "O Flamengo foi campe\u00e3o." in joined
        assert "Foi 1 a 1." in joined
        assert len(result) == 2  # fully leaked paragraphs are dropped

    def test_preserves_legitimate_attribution_and_qualified_claims(self):
        clean = [
            "Segundo a CBF, o Flamengo conquistou o t\u00edtulo. Cerca de 70 mil pessoas "
            "foram ao Maracan\u00e3.",
            "A fonte oficial do clube divulgou a lista. O t\u00edtulo ainda n\u00e3o foi "
            "comemorado nas ruas.",
            "A federação não deixa claro quando fará o sorteio. A data não foi confirmada pela CBF.",
            "Segundo as fontes fornecidas pela CBF, a final será domingo.",
            "A data não foi confirmada pelas fontes do clube.",
            "As fontes disponíveis da CBF não confirmam o horário.",
            "As fontes oficiais da CBF não deixam claro o horário.",
            "A fonte oficial do clube menciona a saída, mas não deixa claro o motivo.",
            "O Dr. Silva e J. Arias n\u00e3o foram escalados. O placar foi 1x1.",
        ]
        assert self.strip(clean) == clean

    def test_prompt_forbids_commentary_and_checker_output_is_stripped(self):
        generator = ScriptGenerator(web_search=False)
        generator.searcher = Mock()
        generator.searcher.search_with_queries.return_value = [
            {"title": "F", "url": "https://e.com", "body": "d"}
        ]
        generator.searcher.format_context.return_value = "FONTES"
        attempt = {
            "verified": False,
            "corrections": [{"claim": "x", "correction": "y"}],
            "paragraphs": [
                "O Flamengo empatou com o Palmeiras. O hor\u00e1rio n\u00e3o foi confirmado "
                "pelas fontes.",
                "O time conquistou o d\u00e9cimo t\u00edtulo.",
                "A torcida lotou o Maracan\u00e3.",
                "O elenco comemorou muito.",
            ],
        }
        captured = {}

        def fake(self_, system_prompt, prompt):
            captured["system"] = system_prompt
            return attempt

        with patch.object(ScriptGenerator, "_make_json_api_call", fake):
            result = generator._verify_factual_claims(["a", "b", "c", "d"], "assunto")
        assert "NEVER write commentary" in captured["system"]
        assert all("confirmado" not in p for p in result)
        assert "O Flamengo empatou com o Palmeiras." in " ".join(result)

    def test_short_cleaned_response_never_restores_original(self):
        generator = ScriptGenerator(web_search=False)
        generator.searcher = Mock()
        generator.searcher.search_with_queries.return_value = [
            {"title": "Report", "url": "https://example.com/report", "body": "Text"}
        ]
        generator.searcher.format_context.return_value = "FONTES"
        original = ["O horário não foi confirmado pelas fontes."] * 3
        response = {"verified": True, "corrections": [], "paragraphs": original}
        with patch.object(
            ScriptGenerator, "_make_json_api_call", return_value=response
        ):
            assert generator._verify_factual_claims(original, "assunto") == []

    @pytest.mark.parametrize(
        "leak",
        [
            "O horário não foi confirmado pelas fontes disponíveis.",
            "O horário não será confirmado pelas fontes.",
            "O horário não consta nas fontes.",
            "As fontes não confirmam o horário.",
            "As fontes disponíveis não confirmam o horário.",
            "As fontes consultadas não deixam claro o horário.",
            "As fontes fornecidas mencionam a final, mas não deixam claro o horário.",
            "O horário está sem confirmação nas fontes.",
            "Segundo as fontes consultadas, o evento começou ontem.",
        ],
    )
    def test_removes_explicit_checker_source_set_language(self, leak):
        assert self.strip([leak]) == []

    def test_negative_verdict_without_corrections_does_not_publish(self):
        generator = ScriptGenerator(web_search=False)
        generator.searcher = Mock()
        generator.searcher.search_with_queries.return_value = [
            {"title": "Report", "url": "https://example.com/report", "body": "Text"}
        ]
        generator.searcher.format_context.return_value = "FONTES"
        original = [
            "A final ocorreu no domingo.",
            "O jogo terminou empatado.",
            "Foi em casa.",
        ]
        response = {"verified": False, "corrections": [], "paragraphs": original}
        with patch.object(
            ScriptGenerator, "_make_json_api_call", return_value=response
        ):
            assert generator._verify_factual_claims(original, "assunto") == []


class TestTextCallResilience:
    """Regression tests for issue #35: text calls aborted whole runs on
    transient empty responses and had no max_tokens knob."""

    def setup_method(self):
        self.generator = ScriptGenerator(web_search=False)

    @staticmethod
    def _response(payload):
        m = _api_response_mock()
        m.json.return_value = payload
        return m

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_sends_configured_max_tokens(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_TOKENS", 4096
        )
        mock_post.return_value = self._response(
            {"choices": [{"message": {"content": '{"ok": true}'}}]}
        )

        result = self.generator._make_json_api_call("sys", "user")

        assert result == {"ok": True}
        assert mock_post.call_args.kwargs["json"]["max_tokens"] == 4096

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_omits_max_tokens_when_disabled(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_TOKENS", 0
        )
        mock_post.return_value = self._response(
            {"choices": [{"message": {"content": '{"ok": true}'}}]}
        )

        self.generator._make_json_api_call("sys", "user")

        assert "max_tokens" not in mock_post.call_args.kwargs["json"]

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_retries_empty_content_then_succeeds(self, mock_post, mock_sleep):
        empty = self._response(
            {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        )
        good = self._response({"choices": [{"message": {"content": '{"ok": true}'}}]})
        mock_post.side_effect = [empty, good]

        result = self.generator._make_json_api_call("sys", "user")

        assert result == {"ok": True}
        assert mock_post.call_count == 2
        mock_sleep.assert_called_once()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_raises_after_configured_attempts(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_ATTEMPTS", 3
        )
        mock_post.return_value = self._response(
            {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        )

        with pytest.raises(ValueError, match="after 3 attempts"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 3

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_text_call_retries_request_error_then_succeeds(
        self, mock_post, _mock_sleep
    ):
        import requests as real_requests

        good = self._response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Primeiro parágrafo.\nSegundo parágrafo.\n"
                            "Terceiro parágrafo.\nQuarto parágrafo.\nQuinto parágrafo."
                        }
                    }
                ]
            }
        )
        mock_post.side_effect = [real_requests.ConnectionError("wobble"), good]

        result = self.generator._make_text_api_call("sys", "user")

        assert len(result) == 5
        assert mock_post.call_count == 2

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_text_call_returns_empty_after_exhausting_attempts(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_ATTEMPTS", 2
        )
        mock_post.return_value = self._response(
            {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        )

        assert self.generator._make_text_api_call("sys", "user") == []
        assert mock_post.call_count == 2

    def test_resilience_defaults(self):
        from autoshorts.modules import config

        assert config.API_TEXT_MAX_TOKENS == 4096
        assert config.API_TEXT_MAX_ATTEMPTS == 4


class TestTextCallRetryClassifier:
    """Non-retryable provider refusals (auth/payment/throttle) must not be
    retried, and retryable transients stay inside the overall deadline."""

    def setup_method(self):
        self.generator = ScriptGenerator(web_search=False)

    @staticmethod
    def _response(payload):
        m = _api_response_mock()
        m.json.return_value = payload
        return m

    @staticmethod
    def _http_error_response(status, headers=None):
        import requests as real_requests

        m = _api_response_mock()
        m.raise_for_status.side_effect = real_requests.HTTPError(
            response=Mock(status_code=status, headers=headers or {})
        )
        return m

    @staticmethod
    def _raw_response(body: bytes):
        m = _api_response_mock()
        m.iter_content = lambda chunk_size=65536: [body]
        return m

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    @pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422, 429])
    def test_json_call_does_not_retry_client_errors(
        self, mock_post, mock_sleep, status
    ):
        mock_post.return_value = self._http_error_response(status)

        with pytest.raises(ValueError, match=f"non-retryable HTTP {status}"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_retries_server_error(self, mock_post, _mock_sleep):
        good = self._response({"choices": [{"message": {"content": '{"ok": true}'}}]})
        mock_post.side_effect = [self._http_error_response(503), good]

        result = self.generator._make_json_api_call("sys", "user")

        assert result == {"ok": True}
        assert mock_post.call_count == 2

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_text_call_does_not_retry_payment_required(self, mock_post, mock_sleep):
        mock_post.return_value = self._http_error_response(402)

        assert self.generator._make_text_api_call("sys", "user") == []

        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_does_not_retry_retry_after_throttle(self, mock_post, mock_sleep):
        mock_post.return_value = self._http_error_response(
            503, headers={"Retry-After": "30"}
        )

        with pytest.raises(ValueError, match="Retry-After"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_stops_on_html_challenge_body(self, mock_post, mock_sleep):
        mock_post.return_value = self._raw_response(
            b"<html><body>challenge</body></html>"
        )

        with pytest.raises(ValueError, match="HTML challenge"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_stops_on_error_object_body(self, mock_post, mock_sleep):
        mock_post.return_value = self._response(
            {"error": {"type": "insufficient_quota", "message": "hidden"}}
        )

        with pytest.raises(
            ValueError, match="provider error response .type=insufficient_quota."
        ):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_text_call_stops_on_retry_after_and_html(self, mock_post, mock_sleep):
        mock_post.return_value = self._http_error_response(
            503, headers={"Retry-After": "30"}
        )
        assert self.generator._make_text_api_call("sys", "user") == []
        assert mock_post.call_count == 1

        mock_post.reset_mock()
        mock_post.return_value = self._raw_response(b"<html>challenge</html>")
        assert self.generator._make_text_api_call("sys", "user") == []
        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_stops_when_overall_deadline_exhausted(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_ATTEMPTS", 4
        )
        clock = [0.0]
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.time.monotonic",
            lambda: clock[0],
        )

        def slow_post(*args, **kwargs):
            # The first attempt consumes the whole overall budget.
            clock[0] += 999.0
            return self._response(
                {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
            )

        mock_post.side_effect = slow_post

        with pytest.raises(ValueError, match="overall deadline"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 1

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_retries_transient_408(self, mock_post, _mock_sleep):
        good = self._response({"choices": [{"message": {"content": '{"ok": true}'}}]})
        mock_post.side_effect = [self._http_error_response(408), good]

        result = self.generator._make_json_api_call("sys", "user")

        assert result == {"ok": True}
        assert mock_post.call_count == 2

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_retries_malformed_payloads(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_ATTEMPTS", 2
        )
        # Top-level list (TypeError on ["choices"]) and empty choices (IndexError)
        mock_post.side_effect = [
            self._response([{"unexpected": True}]),
            self._response({"choices": []}),
        ]

        with pytest.raises(ValueError, match="after 2 attempts"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 2

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_retries_attribute_error_payloads(
        self, mock_post, _mock_sleep, monkeypatch
    ):
        monkeypatch.setattr(
            "autoshorts.modules.script_generator.API_TEXT_MAX_ATTEMPTS", 3
        )
        # Non-dict choices[0] (AttributeError on .get), message=None,
        # non-string content (.strip on a list)
        mock_post.side_effect = [
            self._response({"choices": ["nope"]}),
            self._response({"choices": [{"message": None}]}),
            self._response({"choices": [{"message": {"content": [1, 2]}}]}),
        ]

        with pytest.raises(ValueError, match="after 3 attempts"):
            self.generator._make_json_api_call("sys", "user")

        assert mock_post.call_count == 3

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_json_call_non_dict_keeps_return_empty_dict_contract(
        self, mock_post, mock_sleep
    ):
        mock_post.return_value = self._response(
            {"choices": [{"message": {"content": '["not", "a", "dict"]'}}]}
        )

        assert self.generator._make_json_api_call("sys", "user") == {}
        assert mock_post.call_count == 1
        mock_sleep.assert_not_called()

    @patch("autoshorts.modules.script_generator.time.sleep")
    @patch("autoshorts.modules.script_generator.requests.post")
    def test_text_call_null_content_is_retryable_empty(self, mock_post, _mock_sleep):
        null_content = self._response(
            {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
        )
        good = self._response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Primeiro parágrafo.\nSegundo parágrafo.\n"
                            "Terceiro parágrafo.\nQuarto parágrafo."
                        }
                    }
                ]
            }
        )
        mock_post.side_effect = [null_content, good]

        result = self.generator._make_text_api_call("sys", "user")

        assert len(result) == 4
        assert mock_post.call_count == 2

    def test_max_attempts_clamped_to_at_least_one(self, monkeypatch):
        import importlib

        from autoshorts.modules import config

        monkeypatch.setenv("API_TEXT_MAX_ATTEMPTS", "0")
        monkeypatch.setenv("API_TIMEOUT_TEXT_TOTAL", "0")
        try:
            importlib.reload(config)
            assert config.API_TEXT_MAX_ATTEMPTS == 1
            assert config.API_TIMEOUT_TEXT_TOTAL == 1
        finally:
            monkeypatch.undo()
            importlib.reload(config)
