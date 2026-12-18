"""Unit tests for query_deepsymm_allreduce_size and env overrides."""

import os
import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401

from deep_symm.collectives import query_deepsymm_allreduce_size

_KIB = 1024


class TestQueryDeepSymmAllReduceSize(unittest.TestCase):
    def test_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEEPSYMM_CROSS_SWITCH_WITH_UPI", None)
            os.environ.pop("DEEPSYMM_ALLREDUCE_MAX_BYTES", None)
            self.assertEqual(query_deepsymm_allreduce_size(2), 1024 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(4), 384 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(8), 400 * _KIB)

    def test_empty_env_uses_defaults(self) -> None:
        for val in ("", "   "):
            env = {"DEEPSYMM_CROSS_SWITCH_WITH_UPI": val, "DEEPSYMM_ALLREDUCE_MAX_BYTES": val}
            with self.subTest(val=val), patch.dict(os.environ, env, clear=False):
                self.assertEqual(query_deepsymm_allreduce_size(2), 1024 * _KIB)
                self.assertEqual(query_deepsymm_allreduce_size(4), 384 * _KIB)
                self.assertEqual(query_deepsymm_allreduce_size(8), 400 * _KIB)

    def test_unsupported_world_size(self) -> None:
        for ws in (0, 1, 3, 6, 16):
            with self.subTest(world_size=ws), self.assertRaises(ValueError):
                query_deepsymm_allreduce_size(ws)

    def test_cross_switch_with_upi_enlarges_8_ranks_only(self) -> None:
        for val in ("1", "true", "TRUE", "yes", "on"):
            with self.subTest(val=val), patch.dict(os.environ, {"DEEPSYMM_CROSS_SWITCH_WITH_UPI": val}, clear=False):
                os.environ.pop("DEEPSYMM_ALLREDUCE_MAX_BYTES", None)
                self.assertEqual(query_deepsymm_allreduce_size(2), 1024 * _KIB)
                self.assertEqual(query_deepsymm_allreduce_size(4), 384 * _KIB)
                self.assertEqual(query_deepsymm_allreduce_size(8), 4096 * _KIB)

    def test_cross_switch_with_upi_disabled_values(self) -> None:
        for val in ("0", "false", "no", "off"):
            with self.subTest(val=val), patch.dict(os.environ, {"DEEPSYMM_CROSS_SWITCH_WITH_UPI": val}, clear=False):
                os.environ.pop("DEEPSYMM_ALLREDUCE_MAX_BYTES", None)
                self.assertEqual(query_deepsymm_allreduce_size(8), 400 * _KIB)

    def test_single_override_preserves_other_defaults(self) -> None:
        with patch.dict(os.environ, {"DEEPSYMM_ALLREDUCE_MAX_BYTES": "8:4194304"}, clear=False):
            os.environ.pop("DEEPSYMM_CROSS_SWITCH_WITH_UPI", None)
            self.assertEqual(query_deepsymm_allreduce_size(2), 1024 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(4), 384 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(8), 4096 * _KIB)

    def test_max_bytes_takes_precedence_over_upi_flag(self) -> None:
        env = {"DEEPSYMM_CROSS_SWITCH_WITH_UPI": "1", "DEEPSYMM_ALLREDUCE_MAX_BYTES": "8:1048576"}
        with patch.dict(os.environ, env, clear=False):
            self.assertEqual(query_deepsymm_allreduce_size(8), 1024 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(4), 384 * _KIB)

    def test_multiple_overrides_and_zero_disable(self) -> None:
        env = {"DEEPSYMM_CROSS_SWITCH_WITH_UPI": "1", "DEEPSYMM_ALLREDUCE_MAX_BYTES": " 2:1048576 , 4:524288 , 8:0 "}
        with patch.dict(os.environ, env, clear=False):
            self.assertEqual(query_deepsymm_allreduce_size(2), 1024 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(4), 512 * _KIB)
            self.assertEqual(query_deepsymm_allreduce_size(8), 0)

    def test_invalid_env_values(self) -> None:
        err = self.assertRaisesRegex(ValueError, "DEEPSYMM_CROSS_SWITCH_WITH_UPI")
        with patch.dict(os.environ, {"DEEPSYMM_CROSS_SWITCH_WITH_UPI": "maybe"}, clear=False), err:
            query_deepsymm_allreduce_size(8)

        bad_values = (
            "8",
            "8:1024:2048",
            "8:",
            ":1024",
            "8:1024,",
            ",8:1024",
            "8:1024,,4:524288",
            "eight:1024",
            "8:4M",
            "3:1024",
            "16:4194304",
            "8:1024,8:2048",
            "8:-1",
        )
        for bad in bad_values:
            env = {"DEEPSYMM_ALLREDUCE_MAX_BYTES": bad}
            err = self.assertRaisesRegex(ValueError, "DEEPSYMM_ALLREDUCE_MAX_BYTES")
            with self.subTest(bad=bad), patch.dict(os.environ, env, clear=False), err:
                query_deepsymm_allreduce_size(8)


if __name__ == "__main__":
    unittest.main()
