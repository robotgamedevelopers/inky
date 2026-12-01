import unittest
from pathlib import Path

from wrapper import serve_argv, wrapper_defaults

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "scripts" / "inky-fleet-serve.sh").read_text()


class WrapperTest(unittest.TestCase):
    def test_defaults_match_the_fleet_wrapper(self):
        defaults = wrapper_defaults(TEXT)
        self.assertEqual(defaults["queue"], "128")
        self.assertEqual(defaults["ctx"], "131072")
        self.assertTrue(defaults["kv4"])
        self.assertFalse(defaults["loopcd"])
        self.assertFalse(defaults["spill"])

    def test_serve_argv_omits_loopcd_spill_record_and_key(self):
        argv = serve_argv("inky", "model.gguf", "127.0.0.1:18096", 32, TEXT)
        self.assertEqual(argv[argv.index("--queue") + 1], "128")
        self.assertIn("--kv4", argv)
        self.assertNotIn("--loopcd", argv)
        self.assertNotIn("--spill-dir", argv)
        self.assertNotIn("--record-dir", argv)
        self.assertNotIn("--key-env", argv)
