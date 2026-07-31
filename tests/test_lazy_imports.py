"""The top-level package must remain lightweight."""

import subprocess
import sys
import unittest


class LazyImportTest(unittest.TestCase):
    def test_import_does_not_eagerly_load_inference_or_dataset(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, vyvotts; "
                    "assert 'vyvotts.inference' not in sys.modules; "
                    "assert 'vyvotts.dataset.prepare' not in sys.modules"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
