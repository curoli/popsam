"""Run against an installed popsam wheel with python -m unittest discover -s tests."""

import unittest

import popsam


class BindingTests(unittest.TestCase):
    def test_election_preserves_inputs_and_returns_result_schema(self):
        records = [
            popsam.PyEmbeddedTextInput("a", [1.0, 0.0], "First text"),
            popsam.PyEmbeddedTextInput("b", [0.9, 0.1]),
            popsam.PyEmbeddedTextInput("c", [0.0, 1.0], "Third text"),
        ]
        result = popsam.elect(records, report_last_k=2, seed=42)
        self.assertEqual(result, popsam.elect(records, report_last_k=2, seed=42))
        self.assertEqual(records[0].embedding, [1.0, 0.0])
        self.assertIsNone(records[1].text)
        self.assertEqual(result["winner_id"], result["all_ranked_ids"][0])
        self.assertEqual(len(result["representative_ids"]), 2)
        self.assertEqual(len(result["rounds"]), 2)
        self.assertEqual(
            [item["id"] for item in result["candidate_best_results"]],
            result["all_ranked_ids"],
        )
        for best in result["candidate_best_results"]:
            self.assertGreaterEqual(best["full_round_index"], 1)
        self.assertEqual(len(result["embeddings"]), 3)

    def test_input_properties_and_provider_exports(self):
        record = popsam.PyInputRecord("a", "Original")
        record.text = "Changed"
        self.assertEqual(record.text, "Changed")
        self.assertIsNone(popsam.PyInputRecord("b").text)
        self.assertTrue(callable(popsam.elect_texts_local))
        self.assertTrue(callable(popsam.elect_texts_openai))

    def test_invalid_election_raises_value_error(self):
        with self.assertRaises(ValueError):
            popsam.elect([])
        with self.assertRaises(ValueError):
            popsam.elect([popsam.PyEmbeddedTextInput("a", [0.0, 0.0])])


if __name__ == "__main__":
    unittest.main()
