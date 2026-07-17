"""Contract tests for the shared tactical prompt builder."""

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from prompts import ROLE_PRIORITIES, build_system_prompt


POSITIONS = [(0, "GK"), (1, "DEF"), (2, "MID"), (3, "FWD1"), (4, "FWD2")]


class PromptContractTests(unittest.TestCase):
    def test_prompt_preserves_single_player_official_contract(self):
        for player_id, label in POSITIONS:
            with self.subTest(label=label):
                prompt = build_system_prompt(player_id, label)

                self.assertIn(f"Assigned player ID: {player_id}", prompt)
                self.assertIn(ROLE_PRIORITIES[label], prompt)
                self.assertIn("PLAN A", prompt)
                self.assertIn("PLAN D", prompt)
                self.assertIn("Duel / 50-50 protocol", prompt)
                self.assertIn(
                    "Return ONLY a JSON array containing exactly one command", prompt
                )

                match = re.search(r"Example: (\[.*\])", prompt)
                self.assertIsNotNone(match)
                command = json.loads(match.group(1))[0]
                self.assertEqual(command["playerId"], player_id)

    def test_prompt_rejects_unknown_position(self):
        with self.assertRaisesRegex(ValueError, "Unsupported position label"):
            build_system_prompt(9, "COACH")


if __name__ == "__main__":
    unittest.main()
