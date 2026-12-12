"""Match and checkpoint fields protected from per-seat Gumbel overrides."""

# Fields the ARENA sets from its own flags. The sim budget, the move-selection
# temperature and the root-noise policy are properties of the MATCH, not of the
# training config: an arena at production's `mcts_simulations` and
# `add_noise=True` would be measuring selfplay's exploration, not playing strength.
ARENA_OWNED_GUMBEL_FIELDS: frozenset[str] = frozenset(
    {"simulations", "temperature", "add_noise", "gumbel_scale"}
)

# Fields the CHECKPOINT owns. `selfplay/match.pick_moves_for_boards` reads all
# four off the loaded model (`model.input_history_encoding` etc.), because an
# older checkpoint may genuinely need `v1` planes or a different policy encoding.
# Forcing production's value here would mis-encode the very cross-era arenas the
# script exists for, so these are excluded ON PURPOSE and not by omission.
CHECKPOINT_OWNED_GUMBEL_FIELDS: frozenset[str] = frozenset(
    {
        "input_history_encoding",
        "input_extra_features",
        "policy_encoding",
        "compute_relations",
    }
)

RESERVED_GUMBEL_FIELDS = ARENA_OWNED_GUMBEL_FIELDS | CHECKPOINT_OWNED_GUMBEL_FIELDS
