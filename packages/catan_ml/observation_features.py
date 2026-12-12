"""Ordered, seat-relative inputs for the offline value model."""

from catan_engine.actions import Phase
from catan_engine.observation import BoardObservation, Observation, PublicPlayerObservation
from catan_engine.resources import ALL_RESOURCES

from .checkpoint import FeatureSchema, feature_schema

# Version 1 belongs to the full-state encoder used by the serving model.
FEATURE_SCHEMA_VERSION = 2
_RESOURCES = tuple(resource.name for resource in ALL_RESOURCES)
_PHASE_NAMES = tuple(phase.name for phase in Phase)
_PLAYER_FEATURES = (
    "visible_vp", "settlements", "cities", "roads", "played_knights",
    "old_dev_count", "new_dev_count", "generic_ports", "resource_ports",
    *(f"production_{name.lower()}" for name in _RESOURCES),
)
FEATURE_NAMES = (
    "visible_vp_delta", "own_hidden_vp", "target_vp", "turn_number",
    "is_turn_owner", "is_chooser", "setup_step", "dice_roll", "dev_cards_remaining",
    *(f"phase_{name.lower()}" for name in _PHASE_NAMES),
    *(f"{seat}_{name}" for seat in ("own", "opponent") for name in _PLAYER_FEATURES),
    *(f"own_hand_{name.lower()}" for name in _RESOURCES),
)


def observation_feature_schema() -> FeatureSchema:
    return feature_schema(FEATURE_NAMES, version=FEATURE_SCHEMA_VERSION, source="observation")


def extract_observation_features(observation: Observation) -> list[float]:
    """Encode an observation without accessing the simulator or sampling hidden cards."""
    seat = observation["player_id"]
    own, opponent = observation["public_players"][seat], observation["public_players"][1 - seat]
    board = observation["board"]
    return [
        (own["visible_vp"] - opponent["visible_vp"]) / 10,
        (observation["own_total_vp"] - own["visible_vp"]) / 5,
        observation["config"]["target_vp"] / 15,
        observation["turn_number"] / 100,
        float(observation["turn_owner"] == seat),
        float(observation["chooser"] == seat),
        observation["setup_step"] / 8,
        (observation["dice_roll"] or 0) / 12,
        observation["dev_cards_remaining"] / 25,
        *(float(observation["phase"] == name) for name in _PHASE_NAMES),
        *_player_features(board, own),
        *_player_features(board, opponent),
        *(observation["own_resources"][name] / 10 for name in _RESOURCES),
    ]


def _player_features(board: BoardObservation, player: PublicPlayerObservation) -> list[float]:
    production = dict.fromkeys(_RESOURCES, 0.0)
    generic_ports = resource_ports = 0
    for multiplier, node_ids in ((1, player["settlements"]), (2, player["cities"])):
        for node_id in node_ids:
            node = board["nodes"][str(node_id)]
            port = node["port"]
            if port is not None:
                generic_ports += int(port["kind"] == "generic")
                resource_ports += int(port["kind"] == "resource")
            for hex_id in node["hex_ids"]:
                tile = board["hexes"][str(hex_id)]
                token = tile["number_token"]
                if token is not None and hex_id != board["robber_hex_id"] and tile["hex_type"] in production:
                    production[tile["hex_type"]] += multiplier * (6 - abs(7 - token))
    return [
        player["visible_vp"] / 15,
        len(player["settlements"]) / 5,
        len(player["cities"]) / 4,
        len(player["roads"]) / 15,
        player["played_knights"] / 10,
        player["old_dev_card_count"] / 8,
        player["new_dev_card_count"] / 5,
        generic_ports / 5,
        resource_ports / 5,
        *(production[name] / 20 for name in _RESOURCES),
    ]
