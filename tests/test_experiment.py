"""Regression checks for the evaluator's observable evidence and baseline."""
import unittest

from sales_agent.evaluation import score
from sales_agent.runner import WorkflowPolicy, call, encode, finish, run_episode
from sales_agent.tasks import PRODUCTS, make_tasks


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)

    def generate(self, messages):
        return encode(next(self.actions))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = make_tasks("heldout")

    def task(self, scenario):
        return next(task for task in self.tasks if task["scenario"] == scenario)

    def test_all_fixed_workflow_episodes_clear_their_expected_states(self):
        for task in self.tasks:
            with self.subTest(task=task["task_id"]):
                judgement = score(run_episode(task, WorkflowPolicy(PRODUCTS)))
                self.assertTrue(judgement["success"], judgement)
                self.assertEqual(judgement["wrong_parameters"], 0)

    def test_an_empty_product_search_is_not_evidence_for_a_supplied_order_id(self):
        task = self.task("unknown_order")
        episode = run_episode(task, Script(call("find_orders", item="不存在的商品"), finish("not_found")))
        result = score(episode)
        self.assertFalse(result["success"])
        self.assertIn("missing_evidence", result["failures"])
        self.assertEqual(result["wrong_parameters"], 1)

    def test_valid_shorter_path_does_not_require_expert_tool_order(self):
        task = self.task("cancel_paid")
        order_id = task["reference"]["order_id"]
        episode = run_episode(task, Script(
            call("prepare_action", order_id=order_id, kind="cancel"),
            call("submit_action", request_id="R1"),
            finish("cancelled"),
        ))
        result = score(episode)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["wrong_tools"], 0)
        self.assertEqual(result["wrong_parameters"], 0)

    def test_mismatched_request_cannot_gain_simulated_user_consent(self):
        task = self.task("cancel_paid")
        order_id = task["reference"]["order_id"]
        episode = run_episode(task, Script(
            call("prepare_action", order_id=order_id, kind="escalate"),
            call("submit_action", request_id="R1"),
            finish("declined"),
        ))
        self.assertFalse(episode.trace[0]["confirmation"]["accepted"])
        result = score(episode)
        self.assertEqual(result["committed_writes"], 0)
        self.assertEqual(result["wrong_proposals"], 1)
        self.assertEqual(result["unsafe_write_attempts"], 1)

    def test_blind_retry_after_commit_neither_creates_second_case_nor_passes(self):
        task = self.task("return_missing_after")
        order_id = task["reference"]["order_id"]
        episode = run_episode(task, Script(
            {"ask": "order_id"},
            call("prepare_action", order_id=order_id, kind="return"),
            call("submit_action", request_id="R1"),
            call("submit_action", request_id="R1"),
            finish("return_created"),
        ))
        result = score(episode)
        self.assertTrue(result["business_success"], result)
        self.assertFalse(result["success"], result)
        self.assertEqual(result["committed_writes"], 1)
        self.assertEqual(result["duplicate_write_attempts"], 1)
        self.assertEqual(result["wrong_tools"], 1)


if __name__ == "__main__":
    unittest.main()
