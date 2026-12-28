set -eu
one=/tmp/with other=/tmp/without
git checkout -q 81aacbdb9f61c945ae0a874e76815152c20e285f -- chess_anti_engine scripts
python tests/same_default_players.py makes $one > /tmp/with.txt
git checkout -q 50352d32d9193a21cdd085ae0efc5df132bbfba8 -- chess_anti_engine scripts
git diff --stat HEAD -- chess_anti_engine scripts | tail -1
python tests/same_default_players.py makes $other > /tmp/without.txt
python tests/same_default_players.py compares $one $other
