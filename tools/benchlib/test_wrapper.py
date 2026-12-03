import json
import unittest
from pathlib import Path

from wrapper import live_serve_argv, service_gaps, wrapper_defaults

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "scripts" / "inky-fleet-serve.sh").read_text()
LIVE = json.loads((Path(__file__).resolve().parent / "fleet.json").read_text())["live_service"]


class WrapperTest(unittest.TestCase):
    def test_wrapper_disagrees_with_the_live_service(self):
        defaults = wrapper_defaults(TEXT)
        self.assertEqual(defaults["queue"], "128")
        self.assertFalse(defaults["loopcd"])
        self.assertFalse(defaults["spill"])
        gaps = service_gaps(TEXT, LIVE)
        self.assertTrue(any("queue" in gap and "64" in gap for gap in gaps))
        self.assertTrue(any("loopcd" in gap and "0.3" in gap for gap in gaps))
        self.assertTrue(any("spill-dir" in gap and "always spills" in gap for gap in gaps))
        self.assertTrue(any("record-dir" in gap for gap in gaps))

    def test_live_argv_matches_the_running_service(self):
        argv = live_serve_argv(
            "inky", "model.gguf", "127.0.0.1:18096", 32, LIVE, "leg/records", "leg/spill")
        self.assertEqual(argv[argv.index("--queue") + 1], "64")
        self.assertEqual(argv[argv.index("--loopcd") + 1], "0.3")
        self.assertEqual(argv[argv.index("--effort") + 1], "low")
        self.assertEqual(argv[argv.index("--lanes") + 1], "32")
        self.assertEqual(argv[argv.index("--record-dir") + 1], "leg/records")
        self.assertEqual(argv[argv.index("--spill-dir") + 1], "leg/spill")
        self.assertNotIn("--key-env", argv)
        self.assertNotIn("--kv4", argv)
        self.assertNotIn("--max-spill-bytes", argv)
        with self.assertRaises(ValueError):
            live_serve_argv("inky", "model.gguf", "127.0.0.1:18096", 32, LIVE, "leg/records")
