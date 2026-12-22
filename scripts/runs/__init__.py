"""The tables of the runs after VP. One file a run, ``<name in lower case>.py``, with one dict ``TABLE`` of JSON values.

The author of the run's record owns the values. Write the table and the record in the same commit, before the claim.
``python scripts/run_table.py <NAME>`` prints the block that the record must hold. The code is scripts/run_table.py (what a table
may say), scripts/run_checks.py, scripts/run_control.py, scripts/rl_run_phase.py and scripts/run_panel.py. No value has a default, and a
value that nothing reads is refused, at every start of the code and so at the claim. The claim also refuses what a later step
would: a line that does not fit on the GPU, a book that the match cannot read, limits that the base line's last generation fails.

    name                two capitals; the run's directory is <NAME>-<date>, and its name chooses the table
    record              docs/experiments/<file>.md. The block stands in it once, between two blank lines, with no row more.
    smoke_waived        true: the record waives the smoke run before the launch; the claim refuses otherwise
    parent.kind         "VP", or the name of a table: the sealed run that this one continues. One that stopped for good has no
                        end seal and is refused.
    parent.line         the line of it that every line here continues, from its last generation
    parent.chosen_by    "rule": the parent's decision names it as the next main line; "owner": the decision left it to the owner
    base_settings       the seven settings that a table can change, as that line's last generation recorded them
    run_change          what every line changes alike: gumbel_leaf_cache_entries, resign_threshold; {} for nothing
    control             the first line, which changes nothing else
    lines.<X>
      generations       at most the control's; fewer are spread over its rounds. All lines together must fit in the supervisor's
                        96 hours. The claim refuses what cannot fit, and prints the likely time beside it.
      change            one lever: the searches (sims, fast_sims, collect_procs), the value blend (value_search_weight) or hard
                        starts (start_share: the share of a generation's 3,840 games that begin right after Stockfish's better
                        move at a mistake of the line's own play, at most a half). In a line with hard starts and the blend the
                        rows of the listed games learn from the result alone; no table can say otherwise.
      limits
        measured_at     fork and line: the seven settings at which the limits below were measured. They must be what the fork's
                        generation and this line realise.
        calls           least and most of the evaluator's calls a ply against the fork's generation. A line that searches otherwise
                        needs a band without 1 that its searches can reach, any other one a band around 1 (unless the run
                        changes the cache). A band more than twice as wide as the searches explain is refused.
        full_visits_min least share of the full rows whose root has exactly the line's visits; above one half
        value           for a line that realises the value blend, its own or the base line's: search_seen_min, survivor_min, fallback_max,
                        target_apart, target_apart_min (scripts/vp_values.py says what each one is)
        loss_apart      for a line that changes the value blend: the least distance of its first value loss from the control's
        value_drift_max for a line that the drift stop applies to: the most its net's values may move in a generation, at most 1
      min_sealed        arms: the fewest sealed generations at which an arm that ended early is still read
      qualifies         arms: "clear gain", or "point": it may become the main line on the better point estimate too
    value_drift         null when no line realises the value blend, else
      positions, probe  how many of the first positions of the base line's probe file are read, at most all, and the file's sha256
      stops_control     whether the stop applies to the control as well. It ends the whole run there, so the record must
                        say it either way. (An arm with the blend always has the stop, and ends alone.)
    hard_starts         null when no line has a start share, else (scripts/hard_starts.py; what a mistake is, is fixed there)
      games             how many of a generation's book games the first search for a list reads, at least the starts wanted. More
                        are read when too few mistakes pass, on the line's own time, and a list that is still short ends the line.
      processes         on how many processes it runs beside the line's own collect, at most 16
    disk                floor_gib: below it the run pauses; claim_min_gib: the least that is free at the claim
    panel
      book              file (in the bank) and sha256 of the openings; none may end where another one or one of the parent's book does
      ladder            Stockfish's node counts, rising, of those that the panel's match knows (scripts/tied_matches.py, NODES);
                        start_rungs: the first one for the 100 and the 256 searches
      pilot_chunks      the chunks of 100 openings of the pilot, from 16 on
      order             all arms: the first one with a CLEAR GAIN is the next main line, else the first one ahead by its point
"""
