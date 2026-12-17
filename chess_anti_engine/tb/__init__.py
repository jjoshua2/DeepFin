"""C Syzygy tablebase prober (vendored Fathom) -- see docs/tablebase_prober.md.

Production callers: the UCI engine -- its root DTZ shortcut
(``chess_anti_engine.uci.tb_root``) and its search-leaf / root-eval WDL probe
(``chess_anti_engine.uci.tb_leaf``) -- and selfplay's tablebase labels and
adjudication, through ``chess_anti_engine.tb.label_tables``. Selfplay and arena
search leaves and the strict match route still use python-chess's reader
(``chess_anti_engine.tablebase``), which is also the test oracle for this one.
"""
