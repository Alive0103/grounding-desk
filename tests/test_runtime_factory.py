"""Pass the runtime class directly to EDD, without wrapping it in a lambda."""

from grounding_desk.edd import AdversarialUserSimulator, get_scenario_by_id


def test_runtime_class_gets_a_fresh_bound_instance_for_each_trial():
    scenario = get_scenario_by_id("R1-01")
    instances = []

    class Runtime:
        def __init__(self, db, *, authenticated_user_id, session_id, seed):
            self.db = db
            self.user = authenticated_user_id
            self.session_id = session_id
            self.seed = seed
            self.messages = []
            instances.append(self)

        def step(self, utterance, **kwargs):
            self.messages.append(utterance)
            return {"reply_text": "收到"}

    simulator = AdversarialUserSimulator()
    traces = [simulator.drive_scenario(scenario, Runtime, trial_index=i) for i in range(2)]

    assert len(instances) == 2
    first, second = instances
    assert first.db is not second.db
    assert first.session_id != second.session_id
    assert first.seed != second.seed
    for agent, trace in zip(instances, traces, strict=True):
        assert agent.db is trace.terminal_db
        assert agent.seed == trace.seed
        assert agent.user == scenario.initial_db_setup.authenticated_user_id
        assert agent.messages == [turn.user_utterance for turn in scenario.turns]
