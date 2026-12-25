"""The readers of the foreign nets: every position, move and number arrives where that net expects it.

The nets themselves are not in the repository. What they say on 164 positions is compared with Lc0's own program and with ONNX
Runtime before each cell (scripts/early_nets.py ``compare``)."""
from __future__ import annotations

import random
import struct

import chess
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.eval import foreign_nets as fn
from chess_anti_engine.moves import index_to_move
from chess_anti_engine.moves.leela_index import leela_index_for_move


@pytest.fixture(autouse=True)
def _repetitions_marked():
    with rep_fix.scoped(True):
        yield


def boards(count: int, seed: int = 5) -> list[chess.Board]:
    """Positions of random games with their history: both colours, all promotions, castling, repetitions, en passant."""
    r, out = random.Random(seed), []
    starts = [chess.STARTING_FEN, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "4k3/PPP3PP/8/8/8/8/ppp3pp/4K3 b - - 0 1", "r3k2r/p6p/8/2pP4/4p3/8/P2P3P/R3K2R w KQkq c6 0 1",
              "r1b1k3/PPP5/8/8/8/8/5ppp/3K1B1R b q - 0 1", "2b1k3/8/8/8/8/8/8/4KB2 w - - 0 1"]
    while len(out) < count:
        b = chess.Board(starts[len(out) % len(starts)])
        quiet = len(out) % 2  # half of the games keep their castling rights as long as they can
        for _ in range(r.randrange(8, 14 if quiet else 60)):
            moves = [m for m in b.legal_moves if not quiet or b.piece_type_at(m.from_square) not in (chess.KING, chess.ROOK)] or list(b.legal_moves)
            if not moves:
                break
            back = [m for m in moves if len(b.move_stack) > 1 and (m.to_square, m.from_square) == (b.move_stack[-2].from_square, b.move_stack[-2].to_square)]
            b.push(r.choice(back) if back and r.random() < 0.6 else r.choice(moves))
        for m in list(b.legal_moves):  # a double step beside an enemy pawn, if there is one
            b.push(m)
            if b.has_legal_en_passant():
                break
            b.pop()
        if len(b.move_stack) >= 8 and any(b.legal_moves):
            out.append(b)
    return out


def test_the_sample_holds_the_hard_cases():
    b = boards(300)
    for wanted in (lambda x: any(x.is_castling(m) for m in x.legal_moves), lambda x: any(m.promotion for m in x.legal_moves),
                   lambda x: x.has_legal_en_passant(), lambda x: x.is_repetition(2), lambda x: x.is_repetition(3), lambda x: x.is_check(),
                   lambda x: any(chess.square_rank(m.to_square) in (0, 7) and x.piece_type_at(m.from_square) == chess.ROOK for m in x.legal_moves)):
        for colour in chess.COLORS:
            assert sum(wanted(x) for x in b if x.turn == colour) >= 2


# ── The early net ──────────────────────────────────────────────────────────


def _field(number: int, data: bytes) -> bytes:
    n, size = len(data), b""
    while n > 127:
        size, n = size + bytes([n & 127 | 128]), n >> 7
    return bytes([number << 3 | 2]) + size + bytes([n]) + data


def _layer(x: np.ndarray) -> bytes:
    lo, hi = float(x.min()), float(x.max())
    q = np.round((x.ravel() - lo) / max(hi - lo, 1e-9) * 65535).astype("<u2")
    return b"\x0d" + struct.pack("<f", lo) + b"\x15" + struct.pack("<f", hi) + _field(3, q.tobytes())


def _made_up_net(tmp_path, channels: int = 3) -> tuple[fn.EarlyLc0Net, dict]:
    r = np.random.default_rng(3)

    def conv(cin: int, cout: int, size: int) -> tuple[bytes, tuple]:
        w, bias = r.normal(0, 0.4, (cout, cin, size, size)), r.normal(0, 0.1, cout)
        mean, var, gain, shift = r.normal(0, 0.2, cout), r.uniform(0.3, 2, cout), r.uniform(0.5, 1.5, cout), r.normal(0, 0.2, cout)
        parts = (w, bias, mean, var, gain, shift)
        return b"".join(_field(i + 1, _layer(x)) for i, x in enumerate(parts)), parts

    def dense(cin: int, cout: int, size: float = 0.3) -> tuple[bytes, bytes, tuple]:
        w, b = r.normal(0, size, (cout, cin)), r.normal(0, 0.2, cout)
        return _layer(w), _layer(b), (w, b)

    first, one, two, policy, value = conv(112, channels, 3), conv(channels, channels, 3), conv(channels, channels, 3), conv(channels, 2, 1), conv(channels, 1, 1)
    squeeze, excite, p, v1, v2 = dense(channels, 2), dense(2, 2 * channels), dense(128, 1858), dense(64, 5), dense(5, 1, 0.03)
    se = b"".join(_field(i + 1, x) for i, x in enumerate((squeeze[0], squeeze[1], excite[0], excite[1])))
    block = _field(1, one[0]) + _field(2, two[0]) + _field(3, se)
    weights = b"".join(_field(i, x) for i, x in ((1, first[0]), (2, block), (3, policy[0]), (4, p[0]), (5, p[1]), (6, value[0]), (7, v1[0]), (8, v1[1]),
                                                 (9, v2[0]), (10, v2[1])))
    path = tmp_path / "made-up.pb"
    path.write_bytes(_field(10, weights))
    return fn.EarlyLc0Net(path), {"first": first[1], "one": one[1], "two": two[1], "policy": policy[1], "value": value[1], "squeeze": squeeze[2],
                                  "excite": excite[2], "p": p[2], "v1": v1[2], "v2": v2[2]}


def test_the_early_net_computes_what_its_layers_say(tmp_path):
    """Against PyTorch's own convolution and batch normalisation layers, with nothing folded together."""
    net, parts = _made_up_net(tmp_path)

    def conv(name: str, x: torch.Tensor) -> torch.Tensor:
        w, bias, mean, var, gain, shift = (torch.from_numpy(p).float() for p in parts[name])
        y = F.conv2d(x, w, bias, padding=w.shape[-1] // 2)
        return F.batch_norm(y, mean, var, gain, shift, training=False, eps=1e-5)

    def dense(name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, *(torch.from_numpy(p).float() for p in parts[name]))

    x = torch.from_numpy(net.planes([fn.Position.from_board(b) for b in boards(12)]))
    t = conv("first", x).relu()
    y = conv("two", conv("one", t).relu())
    z = dense("excite", dense("squeeze", y.mean((2, 3))).relu())[:, :, None, None]
    t = (t + y * z[:, :3].sigmoid() + z[:, 3:]).relu()
    want = dense("p", conv("policy", t).relu().flatten(1)), torch.tanh(dense("v2", dense("v1", conv("value", t).relu().flatten(1)).relu()))[:, 0]
    for mine, theirs in zip(net.forward(x), want, strict=True):
        assert theirs.std() > 0.01
        torch.testing.assert_close(mine, theirs, atol=3e-3, rtol=1e-3)


def test_every_move_of_the_early_net_is_read_from_its_own_number(tmp_path):
    net, sample = _made_up_net(tmp_path)[0], boards(300)
    net.forward = lambda x: (torch.arange(1858.0).expand(len(x), -1), x[:, 108, 0, 0] * 2 - 1)
    positions = [fn.Position.from_board(b) for b in sample]
    legals = [p.board.legal_move_indices() for p in positions]
    scores, values = net(positions, legals)
    for i, b in enumerate(sample):
        moves = [index_to_move(int(j), b) for j in legals[i]]
        assert set(moves) == set(b.legal_moves)
        assert scores[i, : len(moves)].tolist() == [leela_index_for_move(b, m) for m in moves]
        assert np.isneginf(scores[i, len(moves) :]).all()
        assert values[i] == (-1 if b.turn else 1)  # plane 108 tells Black's move, and nothing turns the sign afterwards


def test_other_kinds_of_weight_file_are_refused(tmp_path):
    for fields in ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), (1, 2, 3)):
        path = tmp_path / "other.pb"
        path.write_bytes(_field(10, b"".join(_field(i, b"") for i in fields)))
        with pytest.raises(ValueError, match="not a net with a dense policy"):
            fn.EarlyLc0Net(path)
    path.write_bytes(_field(10, b"")[:-1] + b"\x05\x0a")
    with pytest.raises(ValueError, match="ends inside"):
        fn.EarlyLc0Net(path)


# ── The small attention net ────────────────────────────────────────────────


def _its_planes(b: chess.Board) -> np.ndarray:
    """The 52 planes written down once more, through python-chess."""
    us, flip = b.turn, (lambda x: x) if b.turn else chess.flip_vertical
    kinds = [b.pieces_mask(t, c) for c in (us, not us) for t in chess.PIECE_TYPES]
    full = chess.BB_ALL
    rights = [full * r for r in (b.has_kingside_castling_rights(us), b.has_queenside_castling_rights(us),
                                 b.has_kingside_castling_rights(not us), b.has_queenside_castling_rights(not us))]
    rows = [flip(k) for k in kinds] + rights + [flip(b.occupied_co[us]), flip(b.occupied_co[not us]), flip(b.checkers_mask())]
    rows += [flip(chess.BB_SQUARES[b.ep_square]) if b.ep_square is not None and b.has_legal_en_passant() else 0, full * b.is_repetition(2), full * b.is_repetition(3)]
    for m in list(b.move_stack)[:-9:-1]:
        rows += [flip(chess.BB_SQUARES[m.from_square]), flip(chess.BB_SQUARES[m.to_square])]
    dark = [not chess.square_file(s) + chess.square_rank(s) & 1 for s in range(64)]  # a1 is dark
    lone = all(len(b.pieces(chess.BISHOP, c)) == 1 for c in chess.COLORS)
    rows += [sum(1 << s for s in range(64) if dark[s]), full * (lone and sum(dark[s] for s in chess.scan_forward(b.bishops)) == 1)]
    out = np.array([[r >> s & 1 for s in range(64)] for r in rows], np.float32)
    own = [k.bit_count() for k in kinds[:6]]
    numbers = [*(a - k.bit_count() for a, k in zip(own, kinds[6:], strict=True)), min(b.halfmove_clock, 100), *own[:5]]
    return np.concatenate([out, np.repeat(np.array(numbers, np.float32)[:, None], 64, axis=1)]).reshape(52, 8, 8)


def test_the_attention_nets_planes():
    sample = boards(300)
    seen = fn.SmallAttentionNet.planes([fn.Position.from_board(b) for b in sample])
    for b, planes in zip(sample, seen, strict=True):
        wrong = np.flatnonzero((planes != _its_planes(b)).any((1, 2)))
        assert not wrong.size, (wrong, b.fen())


def test_the_attention_nets_moves():
    """Its numbers run from-square by from-square; the test rebuilds them move by move."""
    order: dict[str, int] = {}
    rays = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
    jumps = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
    for s in range(64):
        f, r = chess.square_file(s), chess.square_rank(s)
        steps = [(f + x * d, r + y * d, "") for x, y in rays for d in range(1, 8)] + [(f + x, r + y, "") for x, y in jumps]
        steps += [(f + x, 7, q) for x in (-1, 0, 1) for q in "qrbn"] if r == 6 else []
        for x, y, q in steps:
            if 0 <= x < 8 and 0 <= y < 8:
                order[chess.square_name(s) + chess.square_name(chess.square(x, y)) + q] = len(order)
    assert len(order) == 1880
    sample = boards(300)
    positions = [fn.Position.from_board(b) for b in sample]
    legals = [p.board.legal_move_indices() for p in positions]
    legal = fn.Legal(legals)
    table = legal.pad(fn.SmallAttentionNet.slots(positions, legal))
    for i, b in enumerate(sample):
        for j, index in enumerate(legals[i]):
            m = index_to_move(int(index), b)
            to = chess.square(7 if chess.square_file(m.to_square) == 6 else 0, chess.square_rank(m.to_square)) if b.is_castling(m) else m.to_square
            a, z = (s if b.turn else chess.square_mirror(s) for s in (m.from_square, to))
            name = chess.square_name(a) + chess.square_name(z) + (chess.piece_symbol(m.promotion) if m.promotion else "")
            assert table[i, j] == order[name], (b.fen(), m)


# ── What both rely on ──────────────────────────────────────────────────────


def test_a_position_without_its_history_is_refused():
    p = fn.Position.from_board(chess.Board())
    for planes in (fn.EarlyLc0Net.planes, fn.SmallAttentionNet.planes):
        with pytest.raises(ValueError, match="invented history"):
            planes([p])
    with rep_fix.scoped(False), pytest.raises(ValueError, match="every repetition"):
        fn.EarlyLc0Net.planes([fn.Position.from_board(boards(1)[0])])


def test_a_pushed_position_is_the_position_built_from_the_game():
    for b in boards(60):
        moves = [index_to_move(int(i), b) for i in fn.Position.from_board(b).board.legal_move_indices()]
        after = b.copy()
        after.push(moves[0])
        pushed, built = fn.Position.from_board(b).push(int(fn.Position.from_board(b).board.legal_move_indices()[0])), fn.Position.from_board(after)
        assert pushed.last == built.last
        assert pushed.board.fen() == built.board.fen()
        assert pushed.result() == built.result()
        assert (fn.SmallAttentionNet.planes([pushed]) == _its_planes(after)).all()
