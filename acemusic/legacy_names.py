"""Read songs saved before the public stage and event names changed.

Songs written by earlier versions name the language model's first stage ``think`` and its
music-token stage ``hk``, keep the music tokens in ``state["hk"]`` and the plan text in
``state["think"]``, and call the audio decoder's window event ``bridge``. Everything that
reads saved options, computation state or events passes them through these functions, so
an existing library keeps opening, continuing and showing its timeline. New files are
written with the new names only. The Rust service applies the same table to the files it
reads (``src/crates/acemusic/src/daemon/store.rs``, ``upgrade_legacy_names``).
"""

STAGES = {"think": "plan", "hk": "music"}
EVENTS = {"think": "plan", "bridge": "decoder"}
STATE_KEYS = {"hk": "music_tokens", "think": "plan", "hk_limit": "music_limit"}
EVENT_KEYS = {
    "hk": "music_tokens",
    "hk_count": "music_count",
    "first_hk_elapsed": "first_music_elapsed",
    "last_hk_elapsed": "last_music_elapsed",
}


def _rename_keys(values: dict, names: dict) -> dict:
    """The same mapping with old keys renamed, in the original order."""
    return {names.get(key, key): value for key, value in values.items()}


def upgrade_sampling(values: dict) -> dict:
    """Request or saved options: per-stage sampling, nested or as flat form fields."""
    out = {}
    for key, value in values.items():
        if key == "sampling" and isinstance(value, dict):
            value = _rename_keys(value, STAGES)
        elif key.startswith("sampling."):
            _, stage, *rest = key.split(".")
            key = ".".join(["sampling", STAGES.get(stage, stage), *rest])
        out[key] = value
    return out


def upgrade_options(options):
    """Saved options of one song."""
    return upgrade_sampling(options) if isinstance(options, dict) else options


def upgrade_state(state):
    """A saved language-model cursor (``LMStages.run``'s ``state``)."""
    if not isinstance(state, dict):
        return state
    state = _rename_keys(state, STATE_KEYS)
    if state.get("stage") in STAGES:
        state["stage"] = STAGES[state["stage"]]
    return state


def upgrade_metadata(metadata: dict) -> dict:
    """The JSON header of a checkpoint (``state.npz`` or ``compute-*.npz``)."""
    metadata = dict(metadata)
    if "options" in metadata:
        metadata["options"] = upgrade_options(metadata["options"])
    if "state" in metadata:
        metadata["state"] = upgrade_state(metadata["state"])
    return metadata


def upgrade_event(event: dict) -> dict:
    """One line of a song's events.jsonl."""
    event = _rename_keys(event, EVENT_KEYS)
    if event.get("event") in EVENTS:
        event["event"] = EVENTS[event["event"]]
    if event.get("stage") in STAGES:
        event["stage"] = STAGES[event["stage"]]
    return event
