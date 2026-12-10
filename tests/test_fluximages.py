"""
Test FluxImages module functionality
"""

import json
import tempfile
import warnings
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from autoshorts.generators.explainer import ExplainerGenerator
from autoshorts.modules import IMAGE_CACHE_DIR
from autoshorts.modules.image_searcher import ImageSearcher
from autoshorts.modules.utils import shutdown_computer

warnings.filterwarnings("ignore", category=DeprecationWarning)


def _api_response_mock():
    """Mock response whose body stream mirrors .json.return_value (see
    test_script_generator._api_response_mock)."""
    import json as _json

    m = Mock(name="api_response")
    m.raise_for_status.return_value = None
    m.iter_content = lambda chunk_size=65536: [
        _json.dumps(m.json.return_value).encode()
    ]
    return m


# Backward-compatible wrappers for existing test structure
class ScriptEngine:
    def __init__(self):
        self.gen = ExplainerGenerator(
            subject="test", images_only=True, image_source="ai"
        )
        self.script_generator = self.gen.script_generator

    def generate(self, subject):
        return self.script_generator.generate_script_with_prompts(subject)


class AssetManager:
    def __init__(self, temp_dir):
        self.temp_dir = temp_dir
        self.gen = ExplainerGenerator(
            subject="test", images_only=True, image_source="ai"
        )
        self.tts_system = self.gen.tts_system

    def generate_ai_images(self, prompts):
        import shutil

        if hasattr(self.gen, "temp_dir") and self.gen.temp_dir.exists():
            shutil.rmtree(self.gen.temp_dir)
        self.gen.temp_dir = self.temp_dir
        return self.gen._generate_ai_images("test", [], prompts=prompts)

    async def generate_audio(self, paragraphs):
        self.gen.temp_dir = self.temp_dir
        return await self.gen.tts_system.generate_audio_only(paragraphs, self.temp_dir)


class TestScriptEngine:
    """Test cases for ScriptEngine class"""

    def setup_method(self):
        """Setup test fixtures"""
        self.script_engine = ScriptEngine()

    def test_init(self):
        """Test ScriptEngine initialization"""
        assert hasattr(self.script_engine, "script_generator")

    @patch("autoshorts.generators.explainer.ScriptGenerator")
    def test_generate(self, mock_generator_class):
        """Test script generation with prompts"""
        mock_generator = Mock()
        mock_generator.generate_script_with_prompts.return_value = (
            ["Paragraph 1", "Paragraph 2"],
            ["Prompt 1", "Prompt 2"],
        )
        mock_generator_class.return_value = mock_generator

        engine = ScriptEngine()
        engine.script_generator = mock_generator

        result = engine.generate("test subject")

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert len(result[0]) == 2  # paragraphs
        assert len(result[1]) == 2  # prompts


class TestAssetManager:
    """Test cases for AssetManager class"""

    def setup_method(self):
        """Setup test fixtures"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.asset_manager = AssetManager(self.temp_dir)

    def teardown_method(self):
        """Cleanup test fixtures"""
        import shutil

        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_init(self):
        """Test AssetManager initialization"""
        assert hasattr(self.asset_manager, "temp_dir")
        assert hasattr(self.asset_manager, "tts_system")

    @patch("autoshorts.generators.explainer.requests.get")
    @patch("autoshorts.generators.explainer.random.randint")
    def test_generate_ai_images_success(self, mock_randint, mock_get):
        """Test successful AI image generation"""
        mock_randint.return_value = 12345

        # Mock successful response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_image_data"
        mock_get.return_value = mock_response

        prompts = ["A beautiful sunset", "A mountain landscape"]

        result = self.asset_manager.generate_ai_images(prompts)

        assert isinstance(result, list)
        assert len(result) == 2
        assert all(path.endswith(".jpg") for path in result)

    @patch("autoshorts.generators.explainer.requests.get")
    @patch("autoshorts.generators.explainer.random.randint")
    def test_generate_ai_images_failure(self, mock_randint, mock_get):
        """Test AI image generation failure"""
        mock_randint.return_value = 12345

        # Mock failed response
        mock_response = Mock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        prompts = ["A beautiful sunset"]

        with pytest.raises(Exception):
            self.asset_manager.generate_ai_images(prompts)

    @patch("autoshorts.generators.explainer.requests.get")
    @patch("autoshorts.generators.explainer.random.randint")
    def test_generate_ai_images_network_error(self, mock_randint, mock_get):
        """Test AI image generation with network error"""
        mock_randint.return_value = 12345
        mock_get.side_effect = Exception("Network error")

        prompts = ["A beautiful sunset"]

        with pytest.raises(Exception):
            self.asset_manager.generate_ai_images(prompts)

    @pytest.mark.asyncio
    async def test_generate_audio(self):
        """Test audio generation"""
        with patch("autoshorts.generators.explainer.TTSSystem") as mock_tts_class:
            mock_tts = Mock()
            mock_tts.generate_audio_only = AsyncMock(return_value="audio.mp3")
            mock_tts_class.return_value = mock_tts

            asset_manager = AssetManager(self.temp_dir)
            asset_manager.tts_system = mock_tts

            paragraphs = ["Test paragraph"]

            result = await asset_manager.generate_audio(paragraphs)

            assert result == "audio.mp3"


class VideoEngine:
    def __init__(self):
        self.gen = ExplainerGenerator(
            subject="test", images_only=True, image_source="ai"
        )

    def _u_curve_zoom(self, *a, **kw):
        return self.gen._u_curve_zoom(*a, **kw)

    def _apply_u_curve_zoom(self, *a, **kw):
        return self.gen._apply_u_curve_zoom(*a, **kw)

    def create_video(self, img_paths, audio_path, paragraphs, output_path):
        self.gen._create_flux_video(img_paths, audio_path, paragraphs, output_path)


class TestVideoEngine:
    """Test cases for VideoEngine class"""

    def setup_method(self):
        """Setup test fixtures"""
        self.video_engine = VideoEngine()

    def test_init(self):
        """Test VideoEngine initialization"""
        assert hasattr(self.video_engine, "gen")

    @patch("autoshorts.generators.explainer.AudioFileClip")
    @patch("autoshorts.generators.explainer.ImageClip")
    @patch("autoshorts.generators.explainer.concatenate_videoclips")
    @patch("autoshorts.generators.explainer.CompositeVideoClip")
    @patch("autoshorts.generators.explainer.SubtitleSystem")
    def test_create_video_basic(
        self,
        mock_subtitle_class,
        mock_composite,
        mock_concat,
        mock_image_clip,
        mock_audio_clip,
    ):
        """Test basic video creation"""
        # Create temp files for images first
        temp_dir = Path(tempfile.mkdtemp())

        # Mock audio
        mock_audio = Mock()
        mock_audio.duration = 30.0
        mock_audio.close = Mock()
        mock_audio_clip.return_value = mock_audio

        # Mock image clips
        mock_clip = Mock()
        mock_clip.size = (1080, 1920)
        mock_clip.with_duration = Mock(return_value=mock_clip)
        mock_clip.resized = Mock(return_value=mock_clip)
        mock_clip.with_effects = Mock(return_value=mock_clip)
        mock_clip.close = Mock()
        mock_image_clip.return_value = mock_clip

        # Mock concatenated video
        mock_video = Mock()
        mock_video.duration = 30.0
        mock_video.with_audio = Mock(return_value=mock_video)
        mock_video.write_videofile = Mock()
        mock_video.close = Mock()
        mock_concat.return_value = mock_video

        # Mock composite
        mock_final = Mock()
        mock_final.write_videofile = Mock()
        mock_final.close = Mock()
        mock_composite.return_value = mock_final

        # Mock subtitle system
        mock_subtitle = Mock()
        mock_subtitle.generate_subtitles = Mock(return_value=str(temp_dir / "subs.vtt"))
        mock_subtitle.render_subtitles = Mock(return_value=[])
        mock_subtitle_class.return_value = mock_subtitle

        img_paths = []
        for i in range(5):
            img_path = temp_dir / f"ai_img_{i}.jpg"
            img_path.write_bytes(b"fake_image")
            img_paths.append(str(img_path))

        # Create temp audio file
        audio_path = temp_dir / "audio.mp3"
        audio_path.write_bytes(b"fake_audio")

        output_path = temp_dir / "output.mp4"

        try:
            self.video_engine.create_video(
                img_paths,
                str(audio_path),
                ["Paragraph 1", "Paragraph 2"],
                str(output_path),
            )

            # Verify audio was loaded
            mock_audio_clip.assert_called_once()
        finally:
            import shutil

            if temp_dir.exists():
                shutil.rmtree(temp_dir)

    @patch("autoshorts.generators.explainer.AudioFileClip")
    def test_create_video_no_clips(self, mock_audio_clip):
        """Test video creation with no clips raises error"""
        mock_audio = Mock()
        mock_audio.duration = 30.0
        mock_audio.close = Mock()
        mock_audio_clip.return_value = mock_audio

        # The function should handle empty clips gracefully
        # It raises ZeroDivisionError due to division by num_imgs (0)
        # This is a known issue in the source code
        with pytest.raises((ValueError, ZeroDivisionError)):
            self.video_engine.create_video([], "audio.mp3", [], "output.mp4")


class TestShutdownComputer:
    """Test cases for shutdown_computer function"""

    @patch("autoshorts.modules.utils.platform.system")
    @patch("autoshorts.modules.utils.os.system")
    @patch("autoshorts.modules.utils.log")
    def test_shutdown_windows(self, mock_log, mock_system, mock_platform):
        """Test shutdown on Windows"""
        mock_platform.return_value = "Windows"

        shutdown_computer()

        mock_system.assert_called_once_with("shutdown /s /t 30")

    @patch("autoshorts.modules.utils.platform.system")
    @patch("autoshorts.modules.utils.os.system")
    @patch("autoshorts.modules.utils.log")
    def test_shutdown_linux(self, mock_log, mock_system, mock_platform):
        """Test shutdown on Linux"""
        mock_platform.return_value = "Linux"

        shutdown_computer()

        mock_system.assert_called_once_with("shutdown -h +1")

    @patch("autoshorts.modules.utils.platform.system")
    @patch("autoshorts.modules.utils.os.system")
    @patch("autoshorts.modules.utils.log")
    def test_shutdown_macos(self, mock_log, mock_system, mock_platform):
        """Test shutdown on macOS"""
        mock_platform.return_value = "Darwin"

        shutdown_computer()

        mock_system.assert_called_once_with("shutdown -h +1")

    @patch("autoshorts.modules.utils.platform.system")
    @patch("autoshorts.modules.utils.log")
    def test_shutdown_unsupported_os(self, mock_log, mock_platform):
        """Test shutdown on unsupported OS"""
        mock_platform.return_value = "UnsupportedOS"

        shutdown_computer()

        # Should log warning about unsupported OS
        assert mock_log.called

    @patch("autoshorts.modules.utils.platform.system")
    @patch("autoshorts.modules.utils.os.system")
    @patch("autoshorts.modules.utils.log")
    def test_shutdown_exception_handling(self, mock_log, mock_system, mock_platform):
        """Test shutdown handles exceptions gracefully"""
        mock_platform.return_value = "Windows"
        mock_system.side_effect = Exception("Permission denied")

        # Should not raise exception
        shutdown_computer()

        # Should log error
        assert mock_log.called


class TestExplainerGenerator:
    """Test cases for ExplainerGenerator.generate()"""

    @pytest.mark.asyncio
    @patch("autoshorts.generators.explainer.ScriptGenerator")
    @patch("autoshorts.generators.explainer.VideoBackgroundManager")
    @patch("autoshorts.generators.explainer.VideoCompositor")
    async def test_generate_normal_mode(
        self, mock_compositor_class, mock_bg_class, mock_script_class
    ):
        gen = ExplainerGenerator(subject="test", image_source="ai")
        mock_script = Mock()
        mock_script.generate_script.return_value = ["Para 1", "Para 2", "Para 3"]
        mock_script.generate_script_from_metadata.return_value = [
            "Para 1",
            "Para 2",
            "Para 3",
        ]
        gen.script_generator = mock_script

        mock_bg = Mock()
        mock_bg.search_and_download.return_value = "video.mp4"
        gen.video_bg = mock_bg

        mock_compositor = Mock()
        mock_compositor.create_output_video.return_value = True
        mock_compositor_class.return_value = mock_compositor

        with patch.object(
            gen.tts_system,
            "generate_audio_and_subtitles",
            AsyncMock(return_value=("audio.mp3", "subs.vtt", 30.0)),
        ):
            with patch.object(gen, "_generate_ai_images", return_value=["img.jpg"] * 5):
                result = await gen.generate()
                assert result is True

    @pytest.mark.asyncio
    @patch("autoshorts.generators.explainer.AudioFileClip")
    @patch("autoshorts.generators.explainer.SubtitleSystem")
    async def test_generate_images_only_mode(
        self, mock_subtitle_class, mock_audio_clip
    ):
        gen = ExplainerGenerator(subject="test", images_only=True, image_source="ai")
        mock_script = Mock()
        mock_script.generate_script_with_prompts.return_value = (
            ["Para 1", "Para 2", "Para 3"],
            ["Prompt 1", "Prompt 2", "Prompt 3"],
        )
        gen.script_generator = mock_script

        mock_audio = Mock()
        mock_audio.duration = 10.0
        mock_audio.close = Mock()
        mock_audio_clip.return_value = mock_audio

        mock_subtitle = Mock()
        mock_subtitle.generate_subtitles.return_value = "subs.vtt"
        mock_subtitle.render_subtitles.return_value = []
        mock_subtitle_class.return_value = mock_subtitle

        with patch.object(
            gen.tts_system, "generate_audio_only", AsyncMock(return_value="audio.mp3")
        ):
            with patch.object(gen, "_generate_ai_images", return_value=["img.jpg"] * 3):
                with patch.object(gen, "_create_flux_video"):
                    result = await gen.generate()
                    assert result is True

    @pytest.mark.asyncio
    @patch("autoshorts.generators.explainer.AudioFileClip")
    async def test_images_only_render_not_invoked_after_image_stage_runtimeerror(
        self, mock_audio_clip
    ):
        """IMAGE_AI_FALLBACK=off aborts the image stage before render: the
        string-prompt web route raises RuntimeError from the searcher, the
        run fails, and no video is composed (script/TTS/network mocked)."""
        gen = ExplainerGenerator(subject="test", images_only=True, image_source="web")
        string_prompts = [
            "PSG vs Inter UCL final 2025",
            "a bowl of fruit on a table",
            "Flamengo vs Grêmio Maracanã 2026",
        ]
        mock_script = Mock()
        mock_script.generate_script_with_prompts.return_value = (
            ["Para 1", "Para 2", "Para 3"],
            string_prompts,
        )
        mock_script.generate_image_prompts_from_script.return_value = string_prompts
        gen.script_generator = mock_script

        mock_audio = Mock()
        mock_audio.duration = 10.0
        mock_audio.close = Mock()
        mock_audio_clip.return_value = mock_audio

        with (
            patch.object(
                gen.tts_system,
                "generate_audio_only",
                AsyncMock(return_value="audio.mp3"),
            ),
            patch("autoshorts.generators.explainer.ImageSearcher") as mock_searcher,
            patch.object(gen, "_create_flux_video") as spy_render,
            patch.object(
                gen,
                "_call_pollinations_api",
                side_effect=AssertionError("direct AI path forbidden in web mode"),
            ) as spy_ai,
            patch(
                "requests.sessions.Session.request",
                side_effect=AssertionError("network forbidden in test"),
            ) as spy_network,
        ):
            mock_searcher.return_value.get_images.side_effect = RuntimeError(
                "Prompt 'PSG vs Inter UCL final 2025' got no image: web "
                "candidates were exhausted and IMAGE_AI_FALLBACK is disabled"
            )
            result = await gen.generate()
        mock_searcher.return_value.get_images.assert_called_once_with(string_prompts)
        spy_ai.assert_not_called()
        spy_network.assert_not_called()
        assert result is False
        spy_render.assert_not_called()  # generation held, no render attempted


class TestEdgeCases:
    """Test edge cases and error handling"""

    def setup_method(self):
        """Setup test fixtures"""
        self.temp_dir = Path(tempfile.mkdtemp())

    def teardown_method(self):
        """Cleanup test fixtures"""
        import shutil

        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    @patch("autoshorts.modules.script_generator.requests.post")
    @patch("autoshorts.generators.explainer.requests.get")
    @patch("autoshorts.generators.explainer.random.randint")
    def test_generate_ai_images_empty_prompts(self, mock_randint, mock_get, mock_post):
        """Test AI image generation with empty prompts"""
        mock_randint.return_value = 12345
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_image"
        mock_get.return_value = mock_response
        # Building the image prompts calls the LLM API: mock the HTTP layer
        # so the test never reaches the network.
        mock_post_response = _api_response_mock()
        mock_post_response.raise_for_status.return_value = None
        mock_post_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"images": []})}}]
        }
        mock_post.return_value = mock_post_response

        asset_manager = AssetManager(self.temp_dir)
        result = asset_manager.generate_ai_images([])

        assert result == []
        mock_get.assert_not_called()

    @patch("autoshorts.generators.explainer.requests.get")
    @patch("autoshorts.generators.explainer.random.randint")
    def test_generate_ai_images_special_characters_in_prompt(
        self, mock_randint, mock_get
    ):
        """Test AI image generation with special characters in prompt"""
        mock_randint.return_value = 12345
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_image"
        mock_get.return_value = mock_response

        asset_manager = AssetManager(self.temp_dir)

        # Prompt with special characters
        prompts = ["A sunset with 'quotes' and \"double quotes\""]

        result = asset_manager.generate_ai_images(prompts)

        assert len(result) == 1
        # Verify the URL was properly encoded
        call_args = mock_get.call_args
        assert "quotes" in str(call_args)

    def test_script_engine_with_web_search(self):
        """Test ScriptEngine with web search enabled"""
        with patch("autoshorts.generators.explainer.ScriptGenerator") as mock_gen_class:
            mock_gen = Mock()
            mock_gen.generate_script_with_prompts.return_value = (
                ["Para 1"],
                ["Prompt 1"],
            )
            mock_gen_class.return_value = mock_gen

            engine = ScriptEngine()
            engine.script_generator = mock_gen

            result = engine.generate("test subject")

            assert result is not None


class TestOverlayAnimation:
    """Test cases for overlay animation helper methods."""

    def setup_method(self):
        self.gen = ExplainerGenerator(
            subject="test", images_only=True, image_source="ai"
        )

    def test_ease_in_out_cubic_boundaries(self):
        assert self.gen._ease_in_out_cubic(0.0) == 0.0
        assert self.gen._ease_in_out_cubic(1.0) == 1.0

    def test_ease_in_out_cubic_midpoint(self):
        assert self.gen._ease_in_out_cubic(0.5) == 0.5

    def test_ease_in_out_cubic_symmetric(self):
        for t in [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]:
            assert (
                abs(
                    self.gen._ease_in_out_cubic(t)
                    - (1 - self.gen._ease_in_out_cubic(1 - t))
                )
                < 1e-10
            )

    def test_ease_in_out_cubic_monotonic(self):
        prev = -1.0
        for i in range(101):
            val = self.gen._ease_in_out_cubic(i / 100.0)
            assert val >= prev
            prev = val

    def test_ease_in_out_cubic_out_of_range(self):
        assert self.gen._ease_in_out_cubic(-0.5) == 0.0
        assert self.gen._ease_in_out_cubic(1.5) == 1.0

    @patch("autoshorts.generators.explainer.vfx.Resize")
    def test_apply_overlay_animation_returns_clip(self, mock_resize):
        mock_clip = Mock()
        mock_clip.size = (1080, 1920)
        mock_clip.with_effects = Mock(return_value=mock_clip)
        mock_clip.with_mask = Mock(return_value=mock_clip)
        mock_clip.with_position = Mock(return_value=mock_clip)

        result = self.gen._apply_overlay_animation(mock_clip, 3.0)

        assert result is mock_clip
        mock_clip.with_effects.assert_called_once()
        # fade is an alpha mask now, not a pixel multiply (issue #12)
        mock_clip.with_mask.assert_called_once()
        mock_clip.with_position.assert_called_once_with(("center", "center"))

    @patch("autoshorts.generators.explainer.vfx.Resize")
    def test_apply_overlay_animation_zero_duration(self, mock_resize):
        mock_clip = Mock()
        mock_clip.size = (1080, 1920)
        mock_clip.with_effects = Mock(return_value=mock_clip)
        mock_clip.with_mask = Mock(return_value=mock_clip)
        mock_clip.with_position = Mock(return_value=mock_clip)

        result = self.gen._apply_overlay_animation(mock_clip, 0.0)

        assert result is mock_clip


class TestImageSearcher:
    """Test cases for ImageSearcher class"""

    def setup_method(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.searcher = ImageSearcher()

    def teardown_method(self):
        import shutil

        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    @patch("ddgs.DDGS")
    def test_search_images_returns_all_results(self, mock_ddgs_class):
        mock_ddgs = Mock()
        mock_ddgs.images.return_value = [
            {"image": "http://example.com/big.jpg", "width": "1920", "height": "1080"},
            {"image": "http://example.com/small.jpg", "width": "100", "height": "100"},
            {"image": "http://example.com/tall.jpg", "width": "800", "height": "1200"},
        ]
        mock_ddgs_class.return_value = mock_ddgs

        results = self.searcher.search_images("test query")

        assert (
            len(results) == 3
        )  # metadata dimensions not filtered — resizer handles upscale

    @patch("ddgs.DDGS")
    def test_search_images_empty_results(self, mock_ddgs_class):
        mock_ddgs = Mock()
        mock_ddgs.images.return_value = []
        mock_ddgs_class.return_value = mock_ddgs

        results = self.searcher.search_images("test query")
        assert results == []

    @patch("ddgs.DDGS")
    def test_search_images_handles_missing_dims(self, mock_ddgs_class):
        mock_ddgs = Mock()
        mock_ddgs.images.return_value = [
            {"image": "http://example.com/no_dims.jpg"},
            {"image": "http://example.com/partial.jpg", "width": "800"},
        ]
        mock_ddgs_class.return_value = mock_ddgs

        results = self.searcher.search_images("test query")
        assert (
            len(results) == 2
        )  # metadata not filtered — real PIL check happens after download

    def test_download_image_success(self):
        cache_path = self.temp_dir / "test.jpg"
        with patch("autoshorts.modules.image_searcher.requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.iter_content.return_value = [b"data_chunk"]
            mock_get.return_value = mock_response

            result = self.searcher.download_image(
                "http://example.com/img.jpg", cache_path
            )

            assert result is True
            assert cache_path.exists()
            assert cache_path.read_bytes() == b"data_chunk"

    def test_download_image_failure(self):
        cache_path = self.temp_dir / "test.jpg"
        with patch("autoshorts.modules.image_searcher.requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 404
            mock_get.return_value = mock_response

            result = self.searcher.download_image(
                "http://example.com/img.jpg", cache_path
            )
            assert result is False
            assert not cache_path.exists()

    def test_resize_to_fill_landscape(self):
        source = self.temp_dir / "source.jpg"
        output = self.temp_dir / "output.jpg"
        from PIL import Image as PILImage

        img = PILImage.new("RGB", (1920, 1080), color="red")
        img.save(source)

        self.searcher.resize_to_fill(source, output)

        assert output.exists()
        result_img = PILImage.open(output)
        assert result_img.size == (1080, 1920)
        result_img.close()

    def test_resize_to_fill_portrait(self):
        source = self.temp_dir / "source.jpg"
        output = self.temp_dir / "output.jpg"
        from PIL import Image as PILImage

        img = PILImage.new("RGB", (1080, 1920), color="blue")
        img.save(source)

        self.searcher.resize_to_fill(source, output)

        assert output.exists()
        result_img = PILImage.open(output)
        assert result_img.size == (1080, 1920)
        result_img.close()

    def test_resize_to_fill_square(self):
        source = self.temp_dir / "source.jpg"
        output = self.temp_dir / "output.jpg"
        from PIL import Image as PILImage

        img = PILImage.new("RGB", (1000, 1000), color="green")
        img.save(source)

        self.searcher.resize_to_fill(source, output)

        assert output.exists()
        result_img = PILImage.open(output)
        assert result_img.size == (1080, 1920)
        result_img.close()

    @patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", True)
    @patch("autoshorts.modules.image_searcher.IMAGE_PROVIDERS", ["commons", "ddg"])
    @patch(
        "autoshorts.modules.image_searcher.ImageSearcher._commons_candidates",
        return_value=[],
    )
    @patch("autoshorts.modules.image_searcher.ImageSearcher.search_images")
    @patch("autoshorts.modules.image_searcher.ImageSearcher.download_image")
    def test_get_images_all_from_web(self, mock_download, mock_search, _mock_commons):
        import time

        uid = str(time.time())
        mock_search.side_effect = lambda q: [
            {"image": "http://example.com/img1.jpg", "title": f"{q} photo"},
        ]
        mock_download.return_value = True

        with (
            patch("autoshorts.modules.image_searcher.Image.open") as mock_open,
            patch.object(self.searcher, "resize_to_fill"),
            # fixture downloads no real file; the pixel gate has its own tests
            patch.object(self.searcher, "_content_rejection", return_value=None),
            patch.object(ImageSearcher, "_pixel_gate", return_value=(None, None)),
            patch.object(
                self.searcher,
                "_fallback_to_ai",
                Mock(
                    side_effect=AssertionError(
                        "AI fallback forbidden in web-success fixture"
                    )
                ),
            ),
        ):
            mock_open.return_value.__enter__.return_value.size = (800, 600)
            paths = self.searcher.get_images(
                [f"prompt A {uid}", f"prompt B {uid}", f"prompt C {uid}"]
            )

        assert len(paths) == 3
        assert mock_search.call_count == 3
        assert mock_download.call_count == 3

    @patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", True)
    @patch("autoshorts.modules.image_searcher.IMAGE_PROVIDERS", ["commons", "ddg"])
    @patch(
        "autoshorts.modules.image_searcher.ImageSearcher._commons_candidates",
        return_value=[],
    )
    @patch("autoshorts.modules.image_searcher.ImageSearcher.search_images")
    @patch("autoshorts.modules.image_searcher.ImageSearcher.download_image")
    def test_get_images_uses_cache(self, mock_download, mock_search, _mock_commons):
        mock_search.side_effect = lambda q: [
            {"image": "http://example.com/img.jpg", "title": f"{q} image"},
        ]
        mock_download.return_value = True

        prompt = "cached prompt"
        cache_key = ImageSearcher._cache_key(prompt)
        cached_path = IMAGE_CACHE_DIR / f"{cache_key}.jpg"
        cached_path.parent.mkdir(parents=True, exist_ok=True)
        cached_path.write_bytes(b"cached_data")
        cached_path.with_suffix(".credits.json").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "kind": "web",
                    "provider": "commons",
                    "title": "File:Cached.jpg",
                    "image_url": "https://upload.wikimedia.org/cached.jpg",
                    "source_page": "https://commons.wikimedia.org/wiki/File:Cached.jpg",
                    "license": "CC BY 4.0",
                    "license_verified": True,
                }
            )
        )

        with (
            patch("autoshorts.modules.image_searcher.Image.open") as mock_open,
            patch.object(self.searcher, "resize_to_fill"),
            # fixture downloads no real file; the pixel gate has its own tests
            patch.object(self.searcher, "_content_rejection", return_value=None),
            patch.object(ImageSearcher, "_pixel_gate", return_value=(None, None)),
            patch.object(
                self.searcher,
                "_fallback_to_ai",
                Mock(
                    side_effect=AssertionError(
                        "AI fallback forbidden in web-success fixture"
                    )
                ),
            ),
        ):
            mock_open.return_value.__enter__.return_value.size = (800, 600)
            paths = self.searcher.get_images(["uncached A", prompt, "uncached B"])

        assert len(paths) == 3
        assert str(cached_path) in paths
        assert mock_search.call_count == 2  # cached prompt doesn't search

        cached_path.unlink(missing_ok=True)
        cached_path.with_suffix(".credits.json").unlink(missing_ok=True)

    @patch("autoshorts.modules.image_searcher.IMAGE_PROVIDERS", ["commons", "ddg"])
    @patch(
        "autoshorts.modules.image_searcher.ImageSearcher._commons_candidates",
        return_value=[],
    )
    @patch("autoshorts.modules.image_searcher.ImageSearcher.search_images")
    def test_get_images_fallback_to_ai(self, mock_search, _mock_commons):
        mock_search.return_value = []

        with patch("autoshorts.modules.image_searcher.requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.content = b"ai_fake_image"
            mock_get.return_value = mock_response

            paths = self.searcher.get_images(["prompt A", "prompt B", "prompt C"])

        assert len(paths) == 3  # 3 AI fallbacks

    def test_explainer_branches_to_web(self):
        gen = ExplainerGenerator(subject="test", image_source="web")
        paired = [{"web_query": "test query", "ai_prompt": "test prompt"}]
        with patch.object(
            gen.script_generator,
            "generate_image_prompts_from_script",
            return_value=paired,
        ):
            with patch(
                "autoshorts.generators.explainer.ImageSearcher"
            ) as mock_searcher:
                mock_searcher.return_value.get_images.return_value = ["img.jpg"]
                result = gen._generate_ai_images("test", [], 1)
                mock_searcher.return_value.get_images.assert_called_once_with(
                    ["test query"]
                )
                assert result == ["img.jpg"]

    def test_explainer_branches_to_ai(self):
        gen = ExplainerGenerator(subject="test", image_source="ai")
        paired = [{"web_query": "test query", "ai_prompt": "test prompt"}]
        with patch.object(
            gen.script_generator,
            "generate_image_prompts_from_script",
            return_value=paired,
        ):
            with patch.object(
                gen, "_call_pollinations_api", return_value=["img.jpg"]
            ) as mock_ai:
                result = gen._generate_ai_images("test", [], 1)
                mock_ai.assert_called_once_with(["test prompt"])
                assert result == ["img.jpg"]

    def test_string_prompts_web_mode_use_image_searcher_never_pollinations(self):
        """Plain-string prompts in image_source=web mode go through the DDGS
        ImageSearcher route (with its provenance/fit gates and its
        IMAGE_AI_FALLBACK=off abort) - never straight to Pollinations, even
        with the fallback knob off."""
        gen = ExplainerGenerator(subject="test", image_source="web")
        prompts = ["PSG vs Inter UCL final 2025", "a bowl of fruit on a table"]
        with (
            patch.object(gen, "_call_pollinations_api") as spy_ai,
            patch("autoshorts.generators.explainer.ImageSearcher") as spy_searcher,
            patch("autoshorts.modules.image_searcher.IMAGE_AI_FALLBACK", False),
        ):
            spy_searcher.return_value.get_images.return_value = ["web.jpg"]
            result = gen._generate_ai_images("test", [], prompts=prompts)
        spy_searcher.return_value.get_images.assert_called_once_with(prompts)
        spy_ai.assert_not_called()
        assert result == ["web.jpg"]

    def test_string_prompts_ai_mode_keep_pollinations(self):
        """Explicitly selected image_source=ai retains the direct AI path for
        plain-string prompts (a chosen source, not a fallback)."""
        gen = ExplainerGenerator(subject="test", image_source="ai")
        with (
            patch.object(
                gen, "_call_pollinations_api", return_value=["ai.jpg"]
            ) as spy_ai,
            patch("autoshorts.generators.explainer.ImageSearcher") as spy_searcher,
        ):
            result = gen._generate_ai_images("test", [], prompts=["plain prompt"])
        spy_ai.assert_called_once_with(["plain prompt"])
        spy_searcher.assert_not_called()
        assert result == ["ai.jpg"]


if __name__ == "__main__":
    pytest.main([__file__])


def test_images_only_overlay_fade_never_darkens_the_scene_behind():
    """Real frames through the images-only overlay path: over a red scene a
    fading white overlay must show red-to-white mixes, never the black the old
    pixel multiply produced at the start and end of the fade."""
    import numpy as np
    from moviepy import CompositeVideoClip, ImageClip

    gen = ExplainerGenerator(subject="t", images_only=True, image_source="ai")
    size = (64, 36)
    red = ImageClip(np.full((size[1], size[0], 3), (200, 0, 0), dtype="uint8"))
    red = red.with_duration(3.0)
    white = ImageClip(np.full((size[1], size[0], 3), 255, dtype="uint8"))
    overlay = gen._apply_overlay_animation(white.with_duration(3.0), 3.0)
    comp = CompositeVideoClip([red, overlay], size=size)
    for t in (0.0, 0.075, 0.2, 1.5, 2.6, 2.9):
        r, g, b = (int(v) for v in comp.get_frame(t)[18, 32])
        assert r >= 195, f"t={t}: darkened to {(r, g, b)}"  # never below the red scene
        assert g == b, f"t={t}: not a red-to-white mix: {(r, g, b)}"
    assert comp.get_frame(1.5)[18, 32].min() > 240  # fully shown mid-clip


class TestCacheRespectsAcceptancePolicy:
    def _web_record(self, path, **extra):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cached_data")
        rec = {
            "schema": 1,
            "kind": "web",
            "provider": "commons",
            "title": "File:X.jpg",
            "image_url": "https://upload.wikimedia.org/x.jpg",
            "source_page": "https://commons.wikimedia.org/wiki/File:X.jpg",
            "license": "CC BY 4.0",
            "license_verified": True,
        }
        rec.update(extra)
        path.with_suffix(".credits.json").write_text(json.dumps(rec))

    def test_opt_in_entry_is_not_served_after_opt_in_is_turned_off(self):
        prompt = "Clarence Seedorf Corinthians 2012 cache regression"
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", True):
            on_key = ImageSearcher._cache_key(prompt)
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", False):
            off_key = ImageSearcher._cache_key(prompt)
        assert on_key != off_key

    def test_specific_request_cache_hit_is_refused_without_opt_in(self):
        prompt = "Clarence Seedorf Corinthians 2012 hit regression"
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", False):
            path = IMAGE_CACHE_DIR / f"{ImageSearcher._cache_key(prompt)}.jpg"
            self._web_record(path)
            try:
                assert ImageSearcher._usable_cache(path, prompt) is False
            finally:
                path.unlink(missing_ok=True)
                path.with_suffix(".credits.json").unlink(missing_ok=True)

    def test_opt_in_marked_entry_is_refused_without_opt_in(self):
        prompt = "a bowl of fruit on a table"
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", False):
            path = IMAGE_CACHE_DIR / f"{ImageSearcher._cache_key(prompt)}.jpg"
            self._web_record(path, unverified_opt_in=True)
            try:
                assert ImageSearcher._usable_cache(path, prompt) is False
            finally:
                path.unlink(missing_ok=True)
                path.with_suffix(".credits.json").unlink(missing_ok=True)

    def test_broad_verified_entry_is_reused(self):
        prompt = "a bowl of fruit on a table"
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", False):
            path = IMAGE_CACHE_DIR / f"{ImageSearcher._cache_key(prompt)}.jpg"
            self._web_record(path)
            try:
                assert ImageSearcher._usable_cache(path, prompt) is True
            finally:
                path.unlink(missing_ok=True)
                path.with_suffix(".credits.json").unlink(missing_ok=True)

    def test_sidecar_says_clip_did_not_run_under_opt_in(self, tmp_path):
        from autoshorts.modules import image_sources

        cand = image_sources.SourceCandidate(
            url="https://x.example/i.jpg",
            provider="ddg",
            fit_evidence="test",
            title="t",
            license="CC0",
            extra={"source_page": "https://x.example/p"},
        )
        img = tmp_path / "a.jpg"
        img.write_bytes(b"x")
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", True):
            ImageSearcher._write_provenance_sidecar(img, cand, "any prompt")
        rec = json.loads(img.with_suffix(".credits.json").read_text())
        assert rec["pictured_subject_check"].startswith("not-run")
        assert rec["unverified_opt_in"] is True
        with patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", False):
            ImageSearcher._write_provenance_sidecar(img, cand, "any prompt")
        rec = json.loads(img.with_suffix(".credits.json").read_text())
        assert "clip" in rec["pictured_subject_check"]
        assert rec["unverified_opt_in"] is False


class TestSpecificRequestsNeverUseWebImages:
    def test_get_images_falls_back_for_a_specific_request_even_with_a_licensed_candidate(
        self,
    ):
        from autoshorts.modules import image_sources

        searcher = ImageSearcher()
        cand = image_sources.SourceCandidate(
            url="https://upload.wikimedia.org/seedorf.jpg",
            provider="commons",
            fit_evidence="all tokens",
            license="CC BY 4.0",
            title="File:Seedorf.jpg",
        )
        prompt = "Clarence Seedorf Corinthians 2012 integration regression"
        with (
            patch("autoshorts.modules.image_searcher.ALLOW_UNVERIFIED_IMAGES", False),
            patch.object(searcher, "_candidates", return_value=[cand]),
            patch.object(searcher, "download_image") as dl,
            patch("autoshorts.modules.image_searcher.requests.get") as mock_get,
            patch.object(searcher, "resize_to_fill"),
        ):
            mock_get.return_value = Mock(status_code=200, content=b"ai_fake_image")
            searcher.get_images([prompt])
        dl.assert_not_called()  # the web candidate was never downloaded
