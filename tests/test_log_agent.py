import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import log_agent


def tool_use(id_, name, **args):
    return NS(stop_reason="tool_use", content=[NS(type="tool_use", id=id_, name=name, input=args)])


def final(text):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)])


class ScriptedClient:
    """Подставная модель: отдаёт заранее заданные ответы и запоминает, что ей прислали."""
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        self.requests.append([dict(m) for m in kwargs["messages"]])
        return self.responses.pop(0) if self.responses else tool_use("again", "tail_log", file="requests.log")


class LogAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        logs = Path(self.tmp.name) / "logs"
        logs.mkdir()
        (logs / "requests.log").write_text("\n".join(f"line {i} status=429" if i % 2 else f"line {i} ok" for i in range(100)), encoding="utf-8")
        (Path(self.tmp.name) / "secret.env").write_text("TOKEN=abc", encoding="utf-8")
        old = log_agent.LOG_DIR
        log_agent.LOG_DIR = logs.resolve()
        self.addCleanup(setattr, log_agent, "LOG_DIR", old)

    def test_loop_runs_tool_returns_result_with_matching_id_and_gives_final_answer(self):
        client = ScriptedClient(tool_use("t1", "grep_log", file="requests.log", pattern="429"), final("Много 429"))
        answer = log_agent.ask("почему?", client)
        self.assertEqual(answer, "Много 429")
        second_request = client.requests[1]
        tool_result = second_request[-1]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(tool_result["tool_use_id"], "t1")
        self.assertIn("status=429", tool_result["content"])

    def test_grep_is_limited_to_30_matches(self):
        out = log_agent.run_tool("grep_log", {"file": "requests.log", "pattern": "429"})
        self.assertEqual(len(out.splitlines()), 30)

    def test_tail_is_limited_to_100_lines(self):
        out = log_agent.run_tool("tail_log", {"file": "requests.log", "n": 5000})
        self.assertEqual(len(out.splitlines()), 100)

    def test_cannot_read_files_outside_logs_folder(self):
        out = log_agent.run_tool("tail_log", {"file": "../secret.env"})
        self.assertTrue(out.startswith("ошибка"))
        self.assertNotIn("abc", out)

    def test_bad_tool_name_and_bad_regex_do_not_crash(self):
        self.assertIn("неизвестный", log_agent.run_tool("rm_rf", {}))
        self.assertTrue(log_agent.run_tool("grep_log", {"file": "requests.log", "pattern": "("}).startswith("ошибка"))

    def test_step_limit_stops_a_looping_agent(self):
        client = ScriptedClient()  # всегда просит ещё один инструмент
        answer = log_agent.ask("вопрос", client)
        self.assertEqual(len(client.requests), log_agent.MAX_STEPS)
        self.assertIn("Остановлено", answer)


if __name__ == "__main__":
    unittest.main()
