set -eu
one=/tmp/with other=/tmp/without
git checkout -q e748f3e18242b98a2a8ee2fde22c0fd298af055f -- chess_anti_engine scripts
python tests/same_default_players.py makes $one > /tmp/with.txt
git checkout -q d74d4d5b35d0bf50a8eabedbd2d357396e8a1c9b -- chess_anti_engine scripts
git diff --stat HEAD -- chess_anti_engine scripts | tail -1
python tests/same_default_players.py makes $other > /tmp/without.txt
python tests/same_default_players.py compares $one $other
