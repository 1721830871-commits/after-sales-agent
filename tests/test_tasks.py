import re
import unittest
from collections import Counter

from sales_agent.tasks import DEFAULT_COUNTS, PRODUCTS, make_tasks


def normalize_utterance(text: str) -> str:
    text = re.sub(r"O\d{6}", "ORDER", text)
    for product in PRODUCTS:
        text = text.replace(product, "PRODUCT")
    return text


class GeneratedTaskTests(unittest.TestCase):
    def test_default_splits_are_deterministic_and_do_not_reuse_templates_or_orders(self):
        all_utterances = set()
        all_orders = set()
        for split, count in DEFAULT_COUNTS.items():
            tasks = make_tasks(split)
            self.assertEqual(tasks, make_tasks(split))
            self.assertEqual(len(tasks), count)
            self.assertEqual(Counter(t["group"] for t in tasks), dict.fromkeys(("normal", "missing", "fault"), count // 3))
            split_utterances = {normalize_utterance(t["initial_user"]) for t in tasks}
            self.assertTrue(all_utterances.isdisjoint(split_utterances))
            all_utterances.update(split_utterances)
            for task in tasks:
                world = task["world"]
                order_ids = {o["order_id"] for o in world["orders"]}
                self.assertEqual(order_ids, {s["order_id"] for s in world["shipments"]})
                self.assertTrue(all_orders.isdisjoint(order_ids))
                all_orders.update(order_ids)

    def test_holdout_includes_unseen_clarification_and_failure_combinations(self):
        known_scenarios = {t["scenario"] for split in ("train", "dev") for t in make_tasks(split)}
        heldout = make_tasks("heldout")
        novel_scenarios = {t["scenario"] for t in heldout if t["is_novel_composition"]}
        self.assertTrue(known_scenarios.isdisjoint(novel_scenarios))
        self.assertIn("return_missing_after", novel_scenarios)
        self.assertIn("cancel_ambiguous_before", novel_scenarios)
        self.assertEqual(sum(t["is_novel_composition"] for t in heldout), 36)
        for task in heldout:
            if task["expect"]["outcome"] == "needs_info":
                self.assertEqual(task["script"]["clarify"], {})


if __name__ == "__main__":
    unittest.main()
