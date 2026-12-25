import os
import tempfile
import unittest
from pathlib import Path

from pdf_assistant import PDFAssistantConfig
from pdf_assistant.config import PDFAssistantConfig as ConfigFromModule


class ConfigurationTests(unittest.TestCase):
    def test_config_reads_environment_mapping(self):
        config = PDFAssistantConfig.from_env({
            "OPENAI_API_KEY": "test-key",
            "OPENAI_MODEL": "test-model",
            "PDF_ASSISTANT_EMBEDDING_MODEL": "test-embedding",
            "PDF_ASSISTANT_CHROMA_PATH": ".test-chroma",
            "PDF_ASSISTANT_MAX_PDF_MB": "25",
            "PDF_ASSISTANT_WORKERS": "8",
            "PDF_ASSISTANT_RETRIEVAL_K": "5",
            "PDF_ASSISTANT_RETRIEVAL_USE_MMR": "true",
        })

        self.assertEqual(config.openai_model, "test-model")
        self.assertEqual(config.embedding_model, "test-embedding")
        self.assertEqual(config.chroma_path, Path(".test-chroma"))
        self.assertEqual(config.max_pdf_mb, 25)
        self.assertEqual(config.workers, 8)
        self.assertEqual(config.get_api_key(), "test-key")
        self.assertEqual(config.retrieval_k, 5)
        self.assertTrue(config.retrieval_use_mmr)

    def test_config_rejects_invalid_worker_count(self):
        with self.assertRaises(ValueError):
            PDFAssistantConfig(workers=0)

    def test_public_and_module_config_types_match(self):
        self.assertIs(PDFAssistantConfig, ConfigFromModule)

    def test_default_chroma_directory_is_not_absolute(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            old_cwd = os.getcwd()
            try:
                os.chdir(temp_dir)
                config = PDFAssistantConfig.from_env({})
                self.assertEqual(config.chroma_path, Path(".chroma"))
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
