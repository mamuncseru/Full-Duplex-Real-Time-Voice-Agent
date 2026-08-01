"""End-to-end behaviour of the duplex loop.

The load-bearing tests are the ones about *what the agent believes it said*.
Latency here comes from the Phase 0f calibration constants, so asserting on it
would only be testing arithmetic; these assert on control flow and on state,
which is what the mocks actually determine.
"""

import pytest

from fdx.dialogues import BARGE_IN, CLEAN, Anchor, Cue, Dialogue, Kind, Turn
from fdx.events import Ev
from fdx.metrics import compute
from fdx.orchestrator.policy import ARMS, DUPLEX_FAST, DUPLEX_FAST_NAIVE_STATE
from fdx.runner import run_virtual_session
from fdx.state import StatePolicy


def metrics_of(result):
    return compute(result.log, result.sink_stats, result.is_mock)


# -- the clean path -----------------------------------------------------------


@pytest.mark.parametrize("arm", ["half-duplex", "duplex-conservative", "duplex-fast"])
def test_every_arm_completes_an_uninterrupted_dialogue(arm):
    r = run_virtual_session(arm, "clean")
    assert len(r.turns) == 2
    assert [e.role for e in r.state.entries] == ["user", "assistant", "user", "assistant"]
    assert all(not t.interrupted for t in r.turns)
    assert r.state.divergence_chars == 0
    assert r.sink_stats["underruns"] == 0


def test_uninterrupted_turns_speak_every_generated_character():
    r = run_virtual_session("duplex-conservative", "clean")
    for turn in r.turns:
        assert turn.spoken_chars == len(turn.generated)
        assert turn.generated in r.state.transcript()


def test_first_audio_is_measured_from_the_users_true_speech_offset():
    """Not from the endpointer's decision -- otherwise an arm could buy a good
    score by waiting longer before deciding."""
    r = run_virtual_session("duplex-fast", "clean")
    m = metrics_of(r)
    for t in m.turns:
        assert t.first_audio_ms is not None and t.first_audio_ms > 0
        # The endpoint wait is inside the headline, not excluded from it.
        assert t.endpoint_ms >= DUPLEX_FAST.endpoint_silence_ms - 20
        assert t.first_audio_ms > t.endpoint_ms


def test_stage_decomposition_sums_to_the_headline():
    r = run_virtual_session("duplex-fast", "clean")
    for t in metrics_of(r).turns:
        stages = [t.endpoint_ms, t.asr_final_ms, t.llm_first_token_ms,
                  t.tts_first_frame_ms, t.sink_ms]
        assert all(s is not None for s in stages)
        assert sum(stages) == pytest.approx(t.first_audio_ms, abs=1e-6)


# -- barge-in -----------------------------------------------------------------


def test_half_duplex_cannot_hear_the_interruption():
    """The floor arm's defining failure: it is deaf while speaking, so the
    user's interruption is never transcribed and never answered."""
    r = run_virtual_session("half-duplex", "barge_in")
    assert len(r.turns) == 1
    assert not r.turns[0].interrupted
    m = metrics_of(r)
    assert m.missed_barge_ins == 1
    assert m.unanswered_utterances == 1


@pytest.mark.parametrize("arm", ["duplex-conservative", "duplex-fast"])
def test_duplex_arms_stop_mid_sentence_and_answer_the_interruption(arm):
    r = run_virtual_session(arm, "barge_in")
    assert len(r.turns) == 2
    first, second = r.turns
    assert first.interrupted
    assert 0 < first.spoken_chars < len(first.generated)
    assert second.user_text == "no i don't want pasta"
    assert metrics_of(r).missed_barge_ins == 0


def test_interrupted_history_holds_only_what_was_heard():
    """Contract #1, stated as an assertion about a string."""
    r = run_virtual_session("duplex-fast", "barge_in")
    assistant = [e for e in r.state.entries if e.role == "assistant"][0]
    full = BARGE_IN.replies["what should i cook tonight"]

    assert assistant.interrupted
    assert assistant.text == full[: assistant.spoken_chars]
    assert "risotto" not in assistant.text  # never reached the speaker
    assert "risotto" in assistant.generated  # but was generated
    assert assistant.divergence == 0


def test_the_naive_state_arm_differs_only_in_what_it_remembers():
    """The experiment's load-bearing ablation.

    Same audio, same timing, same characters heard -- and a history containing
    a clause the user never received. No latency metric can see this.
    """
    fast = run_virtual_session("duplex-fast", "barge_in")
    naive = run_virtual_session("duplex-fast-naive-state", "barge_in")

    f_turn, n_turn = fast.turns[0], naive.turns[0]
    assert f_turn.spoken_chars == n_turn.spoken_chars
    assert f_turn.generated == n_turn.generated
    assert f_turn.tts_frames == n_turn.tts_frames

    f_metrics, n_metrics = metrics_of(fast), metrics_of(naive)
    assert f_metrics.turns[0].first_audio_ms == pytest.approx(
        n_metrics.turns[0].first_audio_ms, abs=1.0
    )
    assert f_metrics.turns[0].stop_ms == pytest.approx(
        n_metrics.turns[0].stop_ms, abs=1.0
    )

    # Identical everywhere a benchmark looks; divergent where it matters.
    assert fast.state.divergence_chars == 0
    assert naive.state.divergence_chars > 40
    assert "risotto" in [e for e in naive.state.entries if e.role == "assistant"][0].text


def test_barge_in_discards_synthesised_audio_and_reports_it():
    r = run_virtual_session("duplex-fast", "barge_in")
    flush = r.turns[0].flush
    assert flush is not None
    assert flush.frames_dropped > 0
    assert flush.audio_ms_wasted > 1000  # a whole clause thrown away
    assert metrics_of(r).turns[0].wasted_audio_ms == flush.audio_ms_wasted


def test_stop_latency_is_bounded_by_the_uncancellable_buffer():
    """A flush cannot recall audio already committed to hardware, so stop
    latency can never be lower than the buffer depth."""
    for hw in (0, 1, 3):
        r = run_virtual_session("duplex-fast", "barge_in", hw_buffer_frames=hw)
        m = metrics_of(r).turns[0]
        assert m.stop_ms is not None
        assert m.stop_ms >= m.barge_in_detect_ms + hw * 20 - 1


def test_faster_confirmation_stops_sooner_and_wastes_more():
    slow = metrics_of(run_virtual_session("duplex-conservative", "barge_in")).turns[0]
    fast = metrics_of(run_virtual_session("duplex-fast", "barge_in")).turns[0]
    assert fast.stop_ms < slow.stop_ms
    assert fast.spoken_chars <= slow.spoken_chars


# -- backchannels -------------------------------------------------------------


def test_a_fast_vad_stops_for_a_backchannel_and_it_is_counted():
    """"mhm" is not an interruption. The fast arm cannot tell, and the false
    barge-in rate is the price of its 120 ms confirmation window."""
    r = run_virtual_session("duplex-fast", "backchannel")
    assert metrics_of(r).false_barge_ins == 1


def test_not_answering_a_backchannel_is_not_counted_as_unanswered():
    r = run_virtual_session("duplex-conservative", "backchannel")
    m = metrics_of(r)
    assert m.false_barge_ins == 0
    assert m.unanswered_utterances == 0


# -- state policies -----------------------------------------------------------


def test_drop_policy_forgets_the_interrupted_turn_entirely():
    policy = DUPLEX_FAST.with_(name="drop", state_policy=StatePolicy.DROP)
    r = run_virtual_session(policy, "barge_in")
    assistants = [e for e in r.state.entries if e.role == "assistant"]
    # The interrupted turn leaves no record at all -- a different failure from
    # the naive arm's, and equally invisible to latency.
    assert all("ravioli" not in e.text for e in assistants)


def test_state_commit_event_records_the_policy_that_produced_it():
    r = run_virtual_session("duplex-fast-naive-state", "barge_in")
    commit = r.log.first(Ev.STATE_COMMITTED)
    assert commit.data["policy"] == "full_generation"
    interrupted = [
        e for e in r.log.select(Ev.STATE_COMMITTED) if e.data.get("interrupted")
    ]
    assert interrupted and interrupted[0].data["divergence"] > 0


# -- the oracle ---------------------------------------------------------------


def test_oracle_endpoints_without_waiting_and_beats_every_arm():
    """The ceiling. If a real arm ever matches this, the endpointer is not the
    bottleneck and the roadmap's sweep axis is wrong."""
    oracle = metrics_of(run_virtual_session("oracle", "clean"))
    fast = metrics_of(run_virtual_session("duplex-fast", "clean"))
    assert oracle.median("first_audio_ms") < fast.median("first_audio_ms")
    assert oracle.median("endpoint_ms") < 25.0


# -- determinism --------------------------------------------------------------


def test_virtual_sessions_are_byte_identical_across_runs():
    a = run_virtual_session("duplex-fast", "barge_in")
    b = run_virtual_session("duplex-fast", "barge_in")
    assert [(e.type, round(e.t, 9), e.turn) for e in a.log] == [
        (e.type, round(e.t, 9), e.turn) for e in b.log
    ]


def test_metrics_refuse_to_call_a_mock_run_reportable():
    r = run_virtual_session("duplex-fast", "clean")
    assert metrics_of(r).reportable is False


# -- the endpoint threshold, the primary sweep axis ---------------------------


@pytest.mark.parametrize("threshold", [300.0, 600.0])
def test_latency_tracks_the_endpoint_threshold_one_for_one(threshold):
    """Phase 0f's headline finding, as a regression test: the endpoint wait is
    the dominant term, so the headline moves with it nearly one-for-one."""
    base = ARMS["duplex-fast"]
    ref_ms = 150.0
    m = metrics_of(run_virtual_session(base.with_(endpoint_silence_ms=threshold), "clean"))
    ref = metrics_of(run_virtual_session(base.with_(endpoint_silence_ms=ref_ms), "clean"))
    delta = m.median("first_audio_ms") - ref.median("first_audio_ms")
    assert delta == pytest.approx(threshold - ref_ms, abs=40.0)


def test_the_vad_hangover_is_a_floor_under_every_endpoint():
    """Lowering the threshold below the hangover buys nothing.

    The VAD stays active for its hangover window after speech stops, so silence
    is not even *observable* until then. An arm configured with a 50 ms
    threshold still waits 120 ms, which is a real limit on how fast any
    detector-driven arm can be -- and the reason `oracle` bypasses the detector.
    """
    base = ARMS["duplex-fast"]  # 6 hangover frames = 120 ms
    tiny = metrics_of(run_virtual_session(base.with_(endpoint_silence_ms=10.0), "clean"))
    assert tiny.median("endpoint_ms") == pytest.approx(120.0, abs=25.0)


# -- script integrity ---------------------------------------------------------


def test_trailing_silence_exceeds_every_arms_endpoint_threshold():
    """Otherwise the conservative arm's last turn is unanswerable for a reason
    that has nothing to do with the arm."""
    longest = max(p.endpoint_silence_ms for p in ARMS.values())
    for dialogue in (CLEAN, BARGE_IN):
        for turn in dialogue.turns:
            if turn.kind is Kind.SPEECH:
                assert turn.trail_silence_ms > longest


def test_a_dialogue_with_no_reply_table_entry_still_completes():
    d = Dialogue(
        name="unknown",
        turns=(Turn("something unscripted", Cue(Anchor.SESSION_START, 200)),),
        replies={},
    )
    r = run_virtual_session("duplex-fast", d)
    assert len(r.turns) == 1
    assert r.turns[0].generated  # the fallback reply
