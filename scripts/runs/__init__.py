"""The tables of the runs after VP. One file a run, ``<name in lower case>.py``, with one dict ``TABLE`` of JSON values.

The author of the run's record owns the values. Write the table and the record in the same commit, before the claim.
``python scripts/run_table.py <NAME>`` prints the block that the record must hold. The code is scripts/run_table.py (what a table
may say), scripts/run_checks.py, scripts/run_control.py, scripts/rl_run_phase.py and scripts/run_panel.py; for a chain also
scripts/run_chain.py, scripts/run_close.py and, in place of run_panel, scripts/run_reading.py. No value has a default (a group that may
be left out is off without it), and a value that nothing reads is refused, at every start of the code and so at the claim. The claim also
refuses what a later step would: a line that does not fit on the GPU, a book that the match cannot read, limits that the base line's
last generation fails.

    name                two capitals; the run's directory is <NAME>-<date>, and its name chooses the table. A chain's links are
                        <NAME>-01-<date>, <NAME>-02-<date> and so on
    record              docs/experiments/<file>.md. The block stands in it once, between two blank lines, with no row more.
    smoke_waived        true: the record waives the smoke run before the launch; the claim refuses otherwise
    parent.kind         "VP", or the name of a table: the sealed run that this one continues. One that stopped for good has no
                        end seal and is refused. Or a link of another table's chain, <NAME>-<link>: see "continues"
    parent.line         the line of it that every line here continues, from its last generation
    parent.chosen_by    "rule": the parent's decision names it as the next main line; "owner": the decision left it to the owner;
                        "continues": this chain goes on from a link of another one, by no decision. It takes over the fork, the links, the
                        days and the readings of that one, whose registered readings and panel must be its own too;
                        "anew": this chain begins at the last link of another one, which has ended. That link is its fork, and the
                        days and the readings are its own
    parent.last_reading only for "anew": [least, below], between which the point of the last reading at that link must lie, registered or
                        closing; null for no limit on that side
    base_settings       the six settings that a table can change, as that line's last generation recorded them
    run_change          what every line changes alike: gumbel_leaf_cache_entries, resign_threshold; {} for nothing. A chain may not change
                        the second. It may say how its games are played on the machine, in all its links: collect_procs, the number of
                        players, gumbel_leaf_cache_entries, how many answers of the net each of them keeps, and forward_form, how the
                        network runs. That one is named whenever it, or the base line's, is not
                        "module", also when it stays as it is. forward_helpers: false keeps the helper processes that torch compiles with away
                        from the players of a compiled net, whose programs are on disk: one that is missing there ends the job, and the next
                        try makes them anew. It is named beside forward_form, and also when it stays false. drop_unread: true leaves out
                        the work of play that no game and no row reads (GameConfig.drop_unread); it changes no bit of either, and is
                        named from then on, as forward_form is. packed_input: true sends a compiled net each position as 166 64-bit words in
                        place of 175 planes of floats, which it unpacks itself (the collect's --packed-input); named from then on, too
    block               may be left out, and is for a chain only: its generations are made in blocks (scripts/run_block.py)
      generations       how many at most share one pass of the GPU gate, at least 2
      lanes             1: a generation begins when the one before it is sealed and checked, as without a block. 2 is refused: not built
      players_ahead     may be left out, as false. true: the players of the next generation start and load while the one before it learns, and
                        get their net when it is sealed and checked. The claim refuses players whose memory beside a learn step is not
                        measured, or does not fit
      older_net         may be left out, as false. true: generation g is played by the net of g - 2, and not by that of g - 1; the first two of a
                        link by its parent's. The players that have loaded ahead then play at once, beside the learn step of g - 1. Refused
                        without players_ahead. This changes the recipe, and not only the speed: the run's record must say so
      trainer_first     may be left out, as false. true: those players begin when the learn step beside them has made its first update, and with
                        their job if that is not heard of before its turn; the log and the end record say so then. Refused without older_net.
                        It changes no bit
      trainer_holds     may be left out, as false. true: at that update the trainer takes the memory that the rest of its learn step will ask
                        for, so that it need not ask beside players at work. The claim charges it, and the audit wants to see it in every
                        generation's record. Refused without trainer_first. It changes no bit. How often a trainer asked after that stands
                        in the generation's health line, and it should be 0
      stays             may be left out: every generation is a job of its own. "at_seal" or "after_first_update": one job makes the whole block,
                        with the same players and with a trainer that takes its memory once. It says when the players begin with the next
                        generation; the first learn step of a block has the second order in both cases, because its trainer has no memory
                        yet. Refused without trainer_holds and without seal_beside_ends. It changes no bit. The end
                        record says under cut_short which blocks ended early, and why
      rest_s            may be left out: the card does not rest. 1 to 60: for so many seconds after the last work of each generation nobody gives the
                        card work, neither the trainer nor the players of the next one. Reading the rows goes on. Refused without stays. It changes
                        no bit. The audit wants to see the whole rest in every generation's record
      trainer_later_s   may be left out: the trainer is made when the card has rested. 1 to 60: it is made so many seconds later than the players have been
                        given the next generation, or than the rest where nobody begins then. Refused without rest_s, and with after_first_update, where
                        no player begins before the trainer. It changes no bit. The audit wants to see it in every generation's record
    seal_beside_ends    may be left out, as false. true: a job seals its collect, checks it and reads its rows as soon as each player has written its
                        last record, and waits for their ends only before it makes the trainer. A player that ends with an error stops the
                        generation as without it. With a compiled net it needs run_change.forward_helpers false
    chain               null for one run with a control and arms. Else the table describes one line that goes on over many runs:
                        ``lines`` holds the control alone, which keeps the letter parent.line, run_change has no setting of the
                        recipe and panel.order is []
      links, days       the most links, and the most days from the first link's claim to the last one's. The permit of the
                        line may give less
      readings          a list: "generations" since the fork or the last reading that was held, and "least", the Elo at 256
                        searches below which the line ends
      band              least and most of the newest net's score at which the first reading's pilot takes an opponent
    control             the first line, which changes nothing else
    lines.<X>
      generations       at most the control's; fewer are spread over its rounds. All lines together must fit in the supervisor's
                        96 hours. The claim refuses what cannot fit, and prints the likely time beside it.
      change            one lever: the searches (sims, fast_sims, collect_procs) or the value blend (value_search_weight)
      limits
        measured_at     fork and line: the six settings at which the limits below were measured. They must be what the fork's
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
    disk                floor_gib: below it the run pauses; claim_min_gib: the least that is free at the claim
    panel
      book              file (in the bank) and sha256 of the openings; none may end where another one or one of the parent's book does
      ladder            Stockfish's node counts, rising, of those that the panel's match knows (scripts/tied_matches.py, NODES);
                        start_rungs: the first one for the 100 and the 256 searches
      pilot_chunks      the chunks of 100 openings of the pilot, from 16 on
      order             all arms: the first one with a CLEAR GAIN is the next main line, else the first one ahead by its point
"""
