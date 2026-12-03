import json
from pathlib import Path
import tempfile
import unittest
from ai.export_champion import export_champion


CHAMPION_PKL = Path(__file__).resolve().parent.parent / "models" / "champion_genome.pkl"


class TestChampionExport(unittest.TestCase):
    def test_export_champion_json_schema(self) -> None:
        if not CHAMPION_PKL.exists():
            self.skipTest("champion_genome.pkl not generated yet")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "test_champion.json"
            data = export_champion(output_path=out_path, copy_to_web=False)

            self.assertTrue(out_path.exists())
            reloaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(reloaded["input_ids"]), 16)
            self.assertEqual(len(reloaded["output_ids"]), 5)
            self.assertGreater(len(reloaded["eval_nodes"]), 0)
            self.assertEqual(reloaded["metadata"]["num_inputs"], 16)
            self.assertEqual(data["metadata"]["fitness"], reloaded["metadata"]["fitness"])


if __name__ == "__main__":
    unittest.main()