"""Args on the chunk that opens a tool call must be streamed (#2653).

The start branch used to return before reading them, so a call that arrived in
one chunk had no TOOL_CALL_ARGS, and one that opened with a fragment lost the
beginning of its JSON.
"""
import asyncio
import unittest

from ag_ui.core import EventType

from tests.test_nested_tool_end_dedup import _ai_chunk, _event, _run_stream, _stream_end, _tool_end
from tests.test_parallel_subagent_streaming import _feed, _make_agent, _model_end, _tool_start_chunk

CALL = (EventType.TOOL_CALL_START, EventType.TOOL_CALL_ARGS, EventType.TOOL_CALL_END)


def _open(tool_call_id, args, name="search"):
    chunk = _ai_chunk(name=name, args=args, tool_call_id=tool_call_id)
    return _event("on_chat_model_stream", data={"chunk": chunk})


def _continue(args):
    return _event("on_chat_model_stream", data={"chunk": _ai_chunk(args=args, tool_call_id=None)})


def _calls(events):
    """(type, tool call id, delta) of each streamed tool-call event, in order."""
    dispatched = asyncio.run(_run_stream(events))
    return [(e.type, e.tool_call_id, getattr(e, "delta", None)) for e in dispatched if e.type in CALL]


class TestOpeningChunkArgs(unittest.TestCase):
    def test_whole_call_in_the_opening_chunk(self):
        args = '{"q":"tea"}'
        events = [_open("tc-1", args), _stream_end(), _tool_end("search", "tc-1", input_args={"q": "tea"})]
        self.assertEqual(_calls(events), [
            (EventType.TOOL_CALL_START, "tc-1", None),
            (EventType.TOOL_CALL_ARGS, "tc-1", args),
            (EventType.TOOL_CALL_END, "tc-1", None),
        ])

    def test_partial_fragment_then_continuation_without_id(self):
        events = [_open("tc-1", '{"a":'), _continue("1}"), _stream_end(), _tool_end("search", "tc-1", input_args={"a": 1})]
        self.assertEqual(_calls(events), [
            (EventType.TOOL_CALL_START, "tc-1", None),
            (EventType.TOOL_CALL_ARGS, "tc-1", '{"a":'),
            (EventType.TOOL_CALL_ARGS, "tc-1", "1}"),
            (EventType.TOOL_CALL_END, "tc-1", None),
        ])

    def test_two_whole_calls_back_to_back(self):
        events = [
            _open("tc-A", '{"q":"a"}'), _open("tc-B", '{"q":"b"}'), _stream_end(),
            _tool_end("search", "tc-A", input_args={"q": "a"}),
            _tool_end("search", "tc-B", input_args={"q": "b"}),
        ]
        self.assertEqual(_calls(events), [
            (EventType.TOOL_CALL_START, "tc-A", None),
            (EventType.TOOL_CALL_ARGS, "tc-A", '{"q":"a"}'),
            (EventType.TOOL_CALL_END, "tc-A", None),
            (EventType.TOOL_CALL_START, "tc-B", None),
            (EventType.TOOL_CALL_ARGS, "tc-B", '{"q":"b"}'),
            (EventType.TOOL_CALL_END, "tc-B", None),
        ])

    def test_renamed_id_is_the_same_on_start_and_args(self):
        # Two subagents present the same upstream id, so the second is renamed.
        agent = _make_agent()
        for chunk_id, lane, args in (("m-a", "tools:a", '{"q":1}'), ("m-b", "tools:b", '{"q":2}')):
            event = _tool_start_chunk(chunk_id, "dup", "search")
            event["data"]["chunk"]["tool_call_chunks"][0]["args"] = args
            _feed(agent, event, lane)
        for lane in ("tools:a", "tools:b"):
            _feed(agent, _model_end(), lane)

        def ids(kind):
            return {e.subagent_run_id: e.tool_call_id for e in agent.dispatched if e.type == kind}

        starts = ids(EventType.TOOL_CALL_START)
        self.assertEqual(starts["tools:a"], "dup")
        self.assertNotEqual(starts["tools:b"], "dup")
        self.assertEqual(ids(EventType.TOOL_CALL_ARGS), starts)
        self.assertEqual(
            [e.delta for e in agent.dispatched if e.type == EventType.TOOL_CALL_ARGS], ['{"q":1}', '{"q":2}'])


if __name__ == "__main__":
    unittest.main()
