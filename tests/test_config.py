import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from didi_taxi.config import load_dotenv


class DotenvTest(unittest.TestCase):
    def test_loads_file_and_keeps_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, ".env").write_text(
                "DIDI_TEST_LLM_KEY=file-value\nDIDI_TEST_NEW_KEY=file-value\n",
                encoding="utf-8",
            )
            previous_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with mock.patch.dict(
                    os.environ, {"DIDI_TEST_LLM_KEY": "env-value"}, clear=False
                ):
                    os.environ.pop("DIDI_TEST_NEW_KEY", None)
                    load_dotenv()
                    self.assertEqual(os.environ["DIDI_TEST_LLM_KEY"], "env-value")
                    self.assertEqual(os.environ["DIDI_TEST_NEW_KEY"], "file-value")
                os.environ.pop("DIDI_TEST_NEW_KEY", None)
            finally:
                os.chdir(previous_cwd)


if __name__ == "__main__":
    unittest.main()