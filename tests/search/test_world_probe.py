from catan_bots.search import world_probe as probe


def test_locked_training_panel_and_budget():
    assert len(probe.GROUPS) == 200
    assert len(probe.jobs(["single", "ensemble", "ismcts", "reference"])) == 12800
    assert {job[2] for job in probe.jobs(["reference"])} == {15}
    assert {job[2] for job in probe.jobs(["single"])} == {5, 15}
    assert len({tuple(job) for job in probe.jobs(["single"])}) == 3200


def test_resource_hands_alone_do_not_qualify():
    obs = dict(phase="MOVE_ROBBER", public_players=[{}, {"dev_card_count": 0}],
               dev_cards_remaining=5, player_id=0, opponent_resources={"ORE": 3})
    row = dict(observation=obs, legal_mask=["one", "two"])
    assert probe.category(row) is None
    obs["public_players"][1]["dev_card_count"] = 2
    assert probe.category(row) == "robber"
