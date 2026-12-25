/*
 * _lc0_ext.c — C-accelerated LC0 plane encoding + legal move index generation.
 *
 * encode_piece_planes(): converts bitboards -> 96 oriented piece planes (~20x vs Python)
 * legal_move_policy_indices(): generates legal move policy indices from bitboards (~60x vs Python)
 *
 * Both avoid python-chess object overhead by working directly with uint64 bitboards.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

/* Pure-C CBoard implementation (bitboard utilities, attack tables, move gen, CBoard) */
#include "_cboard_impl.h"

/* Shared feature computation (pure C, no Python callbacks) */
#include "_features_impl.h"

/* Read a uint64 attribute from a python-chess object. On error, returns 0
 * and (if err != NULL) sets *err = 1; the Python exception is left in place.
 * Pass err = NULL for silent fallback (history snapshots where missing attrs
 * should zero out) — in that mode any pending Python exception is cleared so
 * it cannot surface later from unrelated code. */
static inline uint64_t py_attr_u64(PyObject *obj, const char *attr, int *err) {
    PyObject *v = PyObject_GetAttrString(obj, attr);
    if (!v) {
        if (err) *err = 1;
        else     PyErr_Clear();
        return 0;
    }
    uint64_t r = PyLong_AsUnsignedLongLong(v);
    Py_DECREF(v);
    if (r == (uint64_t)-1 && PyErr_Occurred()) {
        if (err) *err = 1;
        else   { PyErr_Clear(); r = 0; }
    }
    return r;
}

/* Convert python-chess castling_rights bitmask (A1/H1/A8/H8 bits) to our
 * 4-bit WK/WQ/BK/BQ encoding. Sets *out and returns 0 on success; on error
 * leaves *out unchanged and returns -1 with the Python exception set. */
static inline int py_read_castling_mask(PyObject *state, uint8_t *out) {
    PyObject *cr_obj = PyObject_GetAttrString(state, "castling_rights");
    if (!cr_obj) return -1;
    unsigned long cr = PyLong_AsUnsignedLong(cr_obj);
    Py_DECREF(cr_obj);
    if (cr == (unsigned long)-1 && PyErr_Occurred()) return -1;
    uint8_t c = 0;
    if (cr & (1ULL << 7))  c |= WK_CASTLE;  /* H1 */
    if (cr & (1ULL << 0))  c |= WQ_CASTLE;  /* A1 */
    if (cr & (1ULL << 63)) c |= BK_CASTLE;  /* H8 */
    if (cr & (1ULL << 56)) c |= BQ_CASTLE;  /* A8 */
    *out = c;
    return 0;
}

/* Read a python-chess _BoardState's ep_square as the CBoard invariant
 * (-1 or 0..63). Required by the repetition key: python-chess keeps ep_square
 * in Board._transposition_key() exactly when has_legal_en_passant() is true, so
 * a reconstructed history key that omits it lands on a different ruler from the
 * keys cboard_push records. Silent fallback to -1 on a missing/odd attribute,
 * matching the other readers here. */
static inline int py_read_ep_square(PyObject *state) {
    PyObject *v = PyObject_GetAttrString(state, "ep_square");
    if (!v) { PyErr_Clear(); return -1; }
    if (v == Py_None) { Py_DECREF(v); return -1; }
    long ep = PyLong_AsLong(v);
    Py_DECREF(v);
    if (ep == -1 && PyErr_Occurred()) { PyErr_Clear(); return -1; }
    return (int)cboard_sanitize_ep((int)ep);
}

/* Read the 6 piece bitboards + 2 occupancy bitboards + turn from a
 * python-chess snapshot (Board or _BoardState). Missing attrs silently
 * zero out — these snapshots sometimes lack occupied_w/b on older
 * python-chess versions, and zeroing them is preferable to aborting
 * CBoard construction. */
static inline void py_read_hist_bitboards(PyObject *state,
                                          uint64_t bb[6],
                                          uint64_t occ[2],
                                          int *turn_out) {
    bb[PAWN]   = py_attr_u64(state, "pawns",      NULL);
    bb[KNIGHT] = py_attr_u64(state, "knights",    NULL);
    bb[BISHOP] = py_attr_u64(state, "bishops",    NULL);
    bb[ROOK]   = py_attr_u64(state, "rooks",      NULL);
    bb[QUEEN]  = py_attr_u64(state, "queens",     NULL);
    bb[KING]   = py_attr_u64(state, "kings",      NULL);
    occ[WHITE_C] = py_attr_u64(state, "occupied_w", NULL);
    occ[BLACK_C] = py_attr_u64(state, "occupied_b", NULL);

    PyObject *t_obj = PyObject_GetAttrString(state, "turn");
    *turn_out = (t_obj && PyObject_IsTrue(t_obj)) ? WHITE_C : BLACK_C;
    Py_XDECREF(t_obj);
    if (!t_obj) PyErr_Clear();  /* silent fallback like the attr reads above */
}


/* ================================================================
 * encode_piece_planes: bitboards -> (n_steps*12, 8, 8) float32
 * ================================================================ */

/*
 * encode_piece_planes(bitboards, turns, n_steps)
 *
 * bitboards: uint64 array of shape (n_steps * 12,) -- piece bitboards for each history step
 *   Order per step: us_pawns, us_knights, us_bishops, us_rooks, us_queens, us_kings,
 *                   them_pawns, them_knights, them_bishops, them_rooks, them_queens, them_kings
 * turns: int32 array of shape (n_steps,) -- 1=WHITE, 0=BLACK for each step
 * n_steps: number of history steps (1..8)
 *
 * Returns: float32 array of shape (n_steps*12, 8, 8)
 */
static PyObject* py_encode_piece_planes(PyObject *self, PyObject *args) {
    PyArrayObject *bbs_arr, *turns_arr;
    int n_steps;

    if (!PyArg_ParseTuple(args, "O!O!i",
                          &PyArray_Type, &bbs_arr,
                          &PyArray_Type, &turns_arr,
                          &n_steps))
        return NULL;

    if (n_steps < 0 || n_steps > 8) {
        PyErr_SetString(PyExc_ValueError, "n_steps must be 0..8");
        return NULL;
    }
    if (PyArray_TYPE(bbs_arr) != NPY_UINT64 || PyArray_NDIM(bbs_arr) != 1 ||
        !PyArray_ISCARRAY_RO(bbs_arr) ||
        PyArray_DIM(bbs_arr, 0) < (npy_intp)n_steps * 12) {
        PyErr_SetString(PyExc_ValueError,
            "bitboards must be an aligned native C-contiguous uint64 array with at least n_steps*12 elements");
        return NULL;
    }
    if (PyArray_TYPE(turns_arr) != NPY_INT32 || PyArray_NDIM(turns_arr) != 1 ||
        !PyArray_ISCARRAY_RO(turns_arr) ||
        PyArray_DIM(turns_arr, 0) < n_steps) {
        PyErr_SetString(PyExc_ValueError,
            "turns must be an aligned native C-contiguous int32 array with at least n_steps elements");
        return NULL;
    }

    uint64_t *bbs = (uint64_t*)PyArray_DATA(bbs_arr);
    int32_t *turns = (int32_t*)PyArray_DATA(turns_arr);

    npy_intp dims[3] = {n_steps * 12, 8, 8};
    PyArrayObject *out = (PyArrayObject*)PyArray_ZEROS(3, dims, NPY_FLOAT32, 0);
    if (!out) return NULL;

    float *out_data = (float*)PyArray_DATA(out);

    for (int step = 0; step < n_steps; step++) {
        int is_white = turns[step];
        uint64_t *step_bbs = bbs + step * 12;
        float *step_out = out_data + step * 12 * 64;

        for (int p = 0; p < 12; p++) {
            if (is_white)
                bitboard_to_plane_white(step_bbs[p], step_out + p * 64);
            else
                bitboard_to_plane_black(step_bbs[p], step_out + p * 64);
        }
    }

    return (PyObject*)out;
}


/* ================================================================
 * legal_move_policy_indices: generate legal moves -> policy indices
 * ================================================================ */

/*
 * legal_move_policy_indices(
 *     us_pawns, us_knights, us_bishops, us_rooks, us_queens, us_kings,
 *     them_pawns, them_knights, them_bishops, them_rooks, them_queens, them_kings,
 *     turn, castling_us_k, castling_us_q, castling_them_k, castling_them_q, ep_square
 * )
 * Returns: sorted int32 array of policy indices.
 */
static PyObject* py_legal_move_policy_indices(PyObject *self, PyObject *args) {
    uint64_t us_p, us_n, us_b, us_r, us_q, us_k;
    uint64_t th_p, th_n, th_b, th_r, th_q, th_k;
    int turn, castle_uk, castle_uq, castle_tk, castle_tq, ep_sq;

    if (!PyArg_ParseTuple(args, "KKKKKKKKKKKKiiiiii",
                          &us_p, &us_n, &us_b, &us_r, &us_q, &us_k,
                          &th_p, &th_n, &th_b, &th_r, &th_q, &th_k,
                          &turn, &castle_uk, &castle_uq, &castle_tk, &castle_tq, &ep_sq))
        return NULL;
    if (turn != BLACK_C && turn != WHITE_C) {
        PyErr_SetString(PyExc_ValueError, "turn must be 0 (black) or 1 (white)");
        return NULL;
    }
    if (ep_sq < -1 || ep_sq >= 64) {
        PyErr_SetString(PyExc_ValueError, "ep_square must be -1 or 0..63");
        return NULL;
    }

    BoardState bs;
    bs.us_pawns = us_p; bs.us_knights = us_n; bs.us_bishops = us_b;
    bs.us_rooks = us_r; bs.us_queens = us_q; bs.us_kings = us_k;
    bs.them_pawns = th_p; bs.them_knights = th_n; bs.them_bishops = th_b;
    bs.them_rooks = th_r; bs.them_queens = th_q; bs.them_kings = th_k;
    bs.us_occ = us_p | us_n | us_b | us_r | us_q | us_k;
    bs.them_occ = th_p | th_n | th_b | th_r | th_q | th_k;
    bs.all_occ = bs.us_occ | bs.them_occ;
    bs.turn = turn;
    bs.us_castle_k = castle_uk;
    bs.us_castle_q = castle_uq;
    bs.them_castle_k = castle_tk;
    bs.them_castle_q = castle_tq;
    bs.ep_square = ep_sq;

    /* Find king square */
    if (bs.us_kings == 0) {
        PyErr_SetString(PyExc_ValueError, "No king found");
        return NULL;
    }
    bs.king_sq = lsb64(bs.us_kings);

    /* Max possible legal moves in chess is ~218 */
    int indices[256];
    int count = generate_legal_move_indices_sorted(&bs, indices);

    /* Build numpy array */
    npy_intp dims[1] = {count};
    PyArrayObject *arr = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!arr) return NULL;
    memcpy(PyArray_DATA(arr), indices, count * sizeof(int));

    return (PyObject*)arr;
}


/* ================================================================
 * CBoard Python encoding wrappers (require NumPy)
 * ================================================================ */

/* hist_mode: 0 = full history, 1 = lc0_root, 2 = lc0_root_legacy_meta
 * (same convention as input_history_lc0_root in _mcts_tree.c).
 * n_extra: one of the registered extra-feature widths: 34 (v1), 63
 * (v2_threats), 67 (v3_checks), 69 (v3_xray), 65 (v3_see), or 71
 * (v3_passers).
 *
 * Write into a caller-owned buffer of (112+n_extra)*64 floats. Every fill
 * helper writes every element of its planes, so the buffer needs no zeroing
 * (the same full-write encoders the C search uses). */
static void cboard_encode_full_into(const CBoard *b, float *out, int hist_mode, int n_extra) {
    if (hist_mode == 2)
        cboard_fill_lc0_112_root_legacy_meta(b, out);
    else if (hist_mode == 1)
        cboard_fill_lc0_112_root(b, out);
    else
        cboard_fill_lc0_112(b, out);
    cboard_compute_features_ext(b, out + 112 * 64, n_extra);
}

static PyObject* cboard_encode_full(const CBoard *b, int hist_mode, int n_extra) {
    npy_intp dims[3] = {112 + n_extra, 8, 8};
    PyArrayObject *arr = (PyArrayObject*)PyArray_SimpleNew(3, dims, NPY_FLOAT32);
    if (!arr) return NULL;
    cboard_encode_full_into(b, (float*)PyArray_DATA(arr), hist_mode, n_extra);
    return (PyObject*)arr;
}

static PyObject* cboard_encode_146(const CBoard *b) {
    return cboard_encode_full(b, 0, FEAT_EXTRA_V1);
}

static PyObject* cboard_encode_146_lc0_root(const CBoard *b) {
    return cboard_encode_full(b, 1, FEAT_EXTRA_V1);
}

static PyObject* cboard_encode_146_lc0_root_legacy_meta(const CBoard *b) {
    return cboard_encode_full(b, 2, FEAT_EXTRA_V1);
}

/* Full LC0 112-plane encoding for MCTS boards (no history).
 * Planes 0-11: piece planes, 12-95: zeros (no history),
 * 96-99: castling, 100: EP, 101: turn, 102: rule50,
 * 103-110: repetitions (all 0), 111: ones. */
static PyObject* cboard_encode_112(const CBoard *b) {
    npy_intp dims[3] = {112, 8, 8};
    PyArrayObject *arr = (PyArrayObject*)PyArray_ZEROS(3, dims, NPY_FLOAT32, 0);
    if (!arr) return NULL;
    float *out = (float*)PyArray_DATA(arr);

    cboard_fill_lc0_112(b, out);

    return (PyObject*)arr;
}

static PyObject* cboard_encode_112_lc0_root(const CBoard *b) {
    npy_intp dims[3] = {112, 8, 8};
    PyArrayObject *arr = (PyArrayObject*)PyArray_ZEROS(3, dims, NPY_FLOAT32, 0);
    if (!arr) return NULL;
    float *out = (float*)PyArray_DATA(arr);

    cboard_fill_lc0_112_root(b, out);

    return (PyObject*)arr;
}


/* ================================================================
 * PyCBoard: Python type wrapping CBoard
 * ================================================================ */

typedef struct {
    PyObject_HEAD
    CBoard board;
} PyCBoard;

static PyTypeObject PyCBoardType;  /* forward declaration */

/* Constructor: CBoard.from_board(chess_board) */
static PyObject* PyCBoard_from_board(PyTypeObject *type, PyObject *args) {
    PyObject *py_board;
    if (!PyArg_ParseTuple(args, "O", &py_board)) return NULL;

    PyCBoard *self = (PyCBoard*)type->tp_alloc(type, 0);
    if (!self) return NULL;

    CBoard *b = &self->board;
    memset(b, 0, sizeof(CBoard));
    cboard_reset_hist_ep(b);  /* int8_t 0 would read as ep on a1, not "no ep" */

    /* Read bitboards from python-chess board. On any attr-miss or conversion
     * failure, DECREF self and propagate the Python exception. */
    PyObject *val;  /* reused by the per-attr blocks further below */
    #define READ_UINT64(attr) ({ \
        int _err = 0; \
        uint64_t _v = py_attr_u64(py_board, attr, &_err); \
        if (_err) { Py_DECREF(self); return NULL; } \
        _v; })

    b->bb[PAWN]   = READ_UINT64("pawns");
    b->bb[KNIGHT] = READ_UINT64("knights");
    b->bb[BISHOP] = READ_UINT64("bishops");
    b->bb[ROOK]   = READ_UINT64("rooks");
    b->bb[QUEEN]  = READ_UINT64("queens");
    b->bb[KING]   = READ_UINT64("kings");

    /* occupied_co is a list-like indexed by color bool */
    PyObject *occ_co = PyObject_GetAttrString(py_board, "occupied_co");
    if (!occ_co) { Py_DECREF(self); return NULL; }
    PyObject *white_key = PyBool_FromLong(1);
    PyObject *black_key = PyBool_FromLong(0);
    if (!white_key || !black_key) {
        Py_XDECREF(white_key); Py_XDECREF(black_key);
        Py_DECREF(occ_co); Py_DECREF(self); return NULL;
    }
    PyObject *occ_w = PyObject_GetItem(occ_co, white_key);  /* WHITE=True */
    PyObject *occ_b = PyObject_GetItem(occ_co, black_key);  /* BLACK=False */
    Py_DECREF(white_key); Py_DECREF(black_key);
    Py_DECREF(occ_co);
    if (!occ_w || !occ_b) {
        Py_XDECREF(occ_w); Py_XDECREF(occ_b);
        Py_DECREF(self); return NULL;
    }
    b->occ[WHITE_C] = (uint64_t)PyLong_AsUnsignedLongLong(occ_w);
    b->occ[BLACK_C] = (uint64_t)PyLong_AsUnsignedLongLong(occ_b);
    Py_DECREF(occ_w); Py_DECREF(occ_b);
    if (PyErr_Occurred()) { Py_DECREF(self); return NULL; }

    /* Turn: True=WHITE, False=BLACK */
    val = PyObject_GetAttrString(py_board, "turn");
    if (!val) { Py_DECREF(self); return NULL; }
    b->turn = PyObject_IsTrue(val) ? WHITE_C : BLACK_C;
    Py_DECREF(val);

    /* Castling rights */
    if (py_read_castling_mask(py_board, &b->castling) < 0) {
        Py_DECREF(self); return NULL;
    }

    /* EP square */
    val = PyObject_GetAttrString(py_board, "ep_square");
    if (!val) { Py_DECREF(self); return NULL; }
    if (val == Py_None) {
        b->ep_square = -1;
    } else {
        long ep = PyLong_AsLong(val);
        if (ep == -1 && PyErr_Occurred()) { Py_DECREF(val); Py_DECREF(self); return NULL; }
        /* python-chess does not validate ep_square; enforce the -1/0..63
         * invariant here like from_raw, or downstream shifts are UB. */
        b->ep_square = cboard_sanitize_ep((int)ep);
    }
    Py_DECREF(val);

    /* Halfmove clock */
    val = PyObject_GetAttrString(py_board, "halfmove_clock");
    if (!val) { Py_DECREF(self); return NULL; }
    long hmc = PyLong_AsLong(val);
    Py_DECREF(val);
    if (hmc == -1 && PyErr_Occurred()) { Py_DECREF(self); return NULL; }
    b->halfmove_clock = (uint8_t)(hmc > 255 ? 255 : (hmc < 0 ? 0 : hmc));

    /* Fullmove number -> ply (matches python-chess Board.ply()) */
    val = PyObject_GetAttrString(py_board, "fullmove_number");
    if (!val) { Py_DECREF(self); return NULL; }
    long fmn = PyLong_AsLong(val);
    Py_DECREF(val);
    if (fmn == -1 && PyErr_Occurred()) { Py_DECREF(self); return NULL; }
    b->ply = (uint16_t)((fmn - 1) * 2 + (b->turn == BLACK_C ? 1 : 0));

    /* --- Compute Zobrist hash --- */
    b->hash = cboard_compute_hash(b);

    /* --- Extract history from python-chess board._stack --- */
    b->hist_len = 0;
    b->hist_head = 0;
    b->hash_stack_len = 0;
    PyObject *stack = PyObject_GetAttrString(py_board, "_stack");
    if (stack && PyList_Check(stack)) {
        Py_ssize_t stack_len = PyList_Size(stack);

        /* History: last 7 entries of _stack are the 7 previous positions.
         * Populate the circular buffer oldest-first so that hist_head ends
         * up pointing past the most-recent entry. */
        int n_hist = (int)stack_len < CBOARD_HISTORY_MAX ? (int)stack_len : CBOARD_HISTORY_MAX;
        for (int i = 0; i < n_hist; i++) {
            /* i=0 -> oldest of the kept entries, i=n_hist-1 -> most recent */
            int hi = n_hist - 1 - i;  /* hi into _stack (hi=0 = most recent) */
            PyObject *s = PyList_GetItem(stack, stack_len - 1 - hi); /* borrowed */
            if (!s) break;

            int slot = i;  /* oldest at slot 0, newest at slot n_hist-1 */
            int s_turn;
            py_read_hist_bitboards(s, b->hist_bb[slot], b->hist_occ[slot], &s_turn);
            b->hist_turn[slot] = (int8_t)s_turn;
            uint8_t s_castling = 0;
            if (py_read_castling_mask(s, &s_castling) < 0) PyErr_Clear();
            b->hist_castling[slot] = s_castling;
            int s_ep = py_read_ep_square(s);
            b->hist_ep[slot] = (int8_t)s_ep;
            b->hist_hash[slot] = cboard_hist_hash(
                b->hist_bb[slot], b->hist_occ[slot], s_turn, s_castling, s_ep);
            b->hist_len++;
        }
        b->hist_head = n_hist % CBOARD_HISTORY_MAX;

        /* Hash stack: compute hashes for all positions since last irreversible
         * move. Walk _stack backwards from most recent. */
        for (Py_ssize_t si = stack_len - 1; si >= 0; si--) {
            PyObject *s = PyList_GetItem(stack, si); /* borrowed */
            if (!s) break;

            uint64_t h_bb[6], h_occ[2];
            int h_turn;
            py_read_hist_bitboards(s, h_bb, h_occ, &h_turn);

            uint8_t h_castling = 0;
            if (py_read_castling_mask(s, &h_castling) < 0) PyErr_Clear();

            uint64_t h_hash = cboard_hist_hash(h_bb, h_occ, h_turn, h_castling,
                                               py_read_ep_square(s));

            if (b->hash_stack_len < CBOARD_HASH_STACK_MAX)
                b->hash_stack[b->hash_stack_len++] = h_hash;

            /* Stop at irreversible boundary: if this state's halfmove was 0,
             * no repetition can cross it */
            /* We approximate: stop after reading halfmove_clock entries
             * (b->halfmove_clock tells us how many reversible plies back) */
            if ((int)(stack_len - 1 - si) >= (int)b->halfmove_clock) break;
        }
        for (int i = 0, j = b->hash_stack_len - 1; i < j; i++, j--) {
            uint64_t tmp = b->hash_stack[i];
            b->hash_stack[i] = b->hash_stack[j];
            b->hash_stack[j] = tmp;
        }

        /* Per-slot repetition flags for the candidate encoder path
         * (g_history_rep_fix). A kept slot repeats iff an earlier _stack entry
         * has the same reversible-state hash; irreversible moves change the
         * piece bitboards permanently, so equal hist-hashes always lie within
         * one reversible run and no halfmove-boundary check is needed. Slots
         * filled later by cboard_push get their flag recorded there instead.
         * Gated like the push-time recording: the flags are only read with
         * the fix enabled, and the flag is applied before construction, so
         * with it off this Python-attribute walk is pure waste. Each stack
         * entry is hashed once (a slot's hash is its own entry's hash) rather
         * than re-walking the stack per slot. hist_was_rep is already zeroed
         * by tp_alloc, so the off path leaves valid (all-clear) flags. */
        if (g_history_rep_fix && n_hist > 0) {
            uint64_t *stack_hashes =
                (uint64_t *)malloc((size_t)stack_len * sizeof(uint64_t));
            if (stack_hashes) {
                for (Py_ssize_t j = 0; j < stack_len; j++) {
                    PyObject *e = PyList_GetItem(stack, j); /* borrowed */
                    uint64_t e_bb[6], e_occ[2];
                    int e_turn;
                    uint8_t e_cast = 0;
                    if (!e) { stack_hashes[j] = 0; continue; }
                    py_read_hist_bitboards(e, e_bb, e_occ, &e_turn);
                    if (py_read_castling_mask(e, &e_cast) < 0) PyErr_Clear();
                    stack_hashes[j] = cboard_hist_hash(e_bb, e_occ, e_turn, e_cast,
                                                       py_read_ep_square(e));
                }
                for (int i = 0; i < n_hist; i++) {
                    Py_ssize_t si = stack_len - n_hist + i;  /* slot's _stack index */
                    int repeated = 0;
                    for (Py_ssize_t j = si - 1; j >= 0; j--) {
                        if (stack_hashes[j] == stack_hashes[si]) { repeated = 1; break; }
                    }
                    b->hist_was_rep[i] = (int8_t)repeated;
                }
                free(stack_hashes);
            }
        }
    }
    Py_XDECREF(stack);

    return (PyObject*)self;
}

/* Constructor: CBoard.from_raw(pawns, knights, bishops, rooks, queens, kings,
 *                               occ_white, occ_black, turn, castling,
 *                               ep_square, halfmove_clock)
 * Accepts pre-extracted integers -- no Python attribute access needed. */
static PyObject* PyCBoard_from_raw(PyTypeObject *type, PyObject *args) {
    uint64_t pawns, knights, bishops, rooks, queens, kings;
    uint64_t occ_w, occ_b;
    int turn_int, castling_int, ep_sq, hmc;
    /* Optional 13th argument (default 0, which is what every 12-argument caller
     * got from the memset below): the board's ply, i.e. half-moves since the
     * game start. from_board derives it from python-chess's fullmove number;
     * this lets a caller holding only a FEN (chess_anti_engine/position.py)
     * build the same board. */
    int ply = 0;

    if (!PyArg_ParseTuple(args, "KKKKKKKKiiii|i",
        &pawns, &knights, &bishops, &rooks, &queens, &kings,
        &occ_w, &occ_b, &turn_int, &castling_int, &ep_sq, &hmc, &ply))
        return NULL;
    if (ply < 0 || ply > 0xFFFF) {
        PyErr_Format(PyExc_ValueError, "ply must be 0..65535, got %d", ply);
        return NULL;
    }

    PyCBoard *self = (PyCBoard*)type->tp_alloc(type, 0);
    if (!self) return NULL;
    CBoard *b = &self->board;
    memset(b, 0, sizeof(CBoard));
    cboard_reset_hist_ep(b);  /* int8_t 0 would read as ep on a1, not "no ep" */

    b->bb[PAWN]   = pawns;
    b->bb[KNIGHT] = knights;
    b->bb[BISHOP] = bishops;
    b->bb[ROOK]   = rooks;
    b->bb[QUEEN]  = queens;
    b->bb[KING]   = kings;
    b->occ[WHITE_C] = occ_w;
    b->occ[BLACK_C] = occ_b;
    b->turn = turn_int ? WHITE_C : BLACK_C;
    b->castling = (uint8_t)castling_int;
    b->ep_square = cboard_sanitize_ep(ep_sq);
    b->halfmove_clock = (uint8_t)(hmc > 255 ? 255 : (hmc < 0 ? 0 : hmc));
    b->ply = (uint16_t)ply;

    b->hash = cboard_compute_hash(b);

    b->hist_len = 0;
    b->hist_head = 0;
    b->hash_stack_len = 0;

    return (PyObject*)self;
}

/* copy() -> new CBoard */
static PyObject* PyCBoard_copy(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    PyCBoard *cp = (PyCBoard*)PyCBoardType.tp_alloc(&PyCBoardType, 0);
    if (!cp) return NULL;
    memcpy(&cp->board, &self->board, sizeof(CBoard));
    return (PyObject*)cp;
}

/* push_index(policy_index) -- in place */
static PyObject* PyCBoard_push_index(PyCBoard *self, PyObject *args) {
    int policy_index;
    if (!PyArg_ParseTuple(args, "i", &policy_index)) return NULL;
    if (policy_index < 0 || policy_index >= 4672) {
        PyErr_SetString(PyExc_ValueError, "policy_index out of range");
        return NULL;
    }
    PolicyMove pm = POLICY_LUT[self->board.turn][policy_index];
    if (pm.from_sq < 0 || pm.from_sq > 63 || pm.to_sq < 0 || pm.to_sq > 63) {
        /* Unused LUT slot (memset to -1): the move points off-board, so
         * probing occupancy with it would shift by a negative square. */
        PyErr_Format(
            PyExc_ValueError,
            "policy_index %d does not decode to an on-board move for side %d",
            policy_index, self->board.turn);
        return NULL;
    }
    if (piece_type_at(&self->board, pm.from_sq) < 0) {
        PyErr_Format(
            PyExc_ValueError,
            "policy_index %d decodes to %d->%d for side %d, but the source "
            "square is empty (move illegal for this position)",
            policy_index, pm.from_sq, pm.to_sq, self->board.turn);
        return NULL;
    }
    cboard_push_index(&self->board, policy_index);
    Py_RETURN_NONE;
}

/* is_game_over() -> bool */
static PyObject* PyCBoard_is_game_over(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_is_game_over(&self->board));
}

/* terminal_value() -> float */
static PyObject* PyCBoard_terminal_value(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyFloat_FromDouble((double)cboard_terminal_value(&self->board));
}

/* fen() -> str */
static PyObject* PyCBoard_fen(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    char buf[128];
    cboard_to_fen(&self->board, buf, sizeof(buf));
    return PyUnicode_FromString(buf);
}

/* result() -> str */
static PyObject* PyCBoard_result(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    char buf[16];
    cboard_result(&self->board, buf);
    return PyUnicode_FromString(buf);
}

/* is_checkmate() -> bool */
static PyObject* PyCBoard_is_checkmate(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_is_checkmate(&self->board));
}

/* is_stalemate() -> bool */
static PyObject* PyCBoard_is_stalemate(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_is_stalemate(&self->board));
}

/* is_repetition() -> bool. Exposed so the repetition predicate can be asserted
 * DIRECTLY. is_game_over() ORs it with the fifty-move, insufficient-material and
 * no-legal-move axes, so a test reading that cannot tell which axis fired, and
 * an encoded plane only reports it through the encoder. */
static PyObject* PyCBoard_is_repetition(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_is_repetition(&self->board));
}

/* is_threefold_repetition() -> bool */
static PyObject* PyCBoard_is_threefold_repetition(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_is_threefold_repetition(&self->board));
}

/* has_legal_en_passant() -> bool. The legality-EXACT ep predicate behind the
 * repetition key; python-chess's method of the same name is its oracle. */
static PyObject* PyCBoard_has_legal_en_passant(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_has_legal_ep(&self->board));
}

static int cboard_can_claim_fifty_moves(const CBoard *b) {
    if (b->halfmove_clock >= 100) return 1;
    if (b->halfmove_clock != 99) return 0;

    /* Claimable at clock 99 iff some legal move is reversible (not a pawn move
     * or capture): that move would push the clock to 100. Read the move's
     * from/to from POLICY_LUT and test reversibility directly, instead of
     * copying + pushing every reply onto a scratch board. */
    int replies[256];
    int n = cboard_legal_move_indices(b, replies, /*sorted=*/0);
    for (int i = 0; i < n; i++) {
        PolicyMove pm = POLICY_LUT[b->turn][replies[i]];
        if (!cboard_move_is_zeroing(b, pm.from_sq, pm.to_sq)) return 1;
    }
    return 0;
}

static int cboard_has_repeated_history_hash(const CBoard *b) {
    for (int i = 0; i < b->hash_stack_len; i++) {
        uint64_t h = b->hash_stack[i];
        for (int j = i + 1; j < b->hash_stack_len; j++) {
            if (b->hash_stack[j] == h) return 1;
        }
    }
    return 0;
}

static int cboard_can_claim_threefold_repetition(const CBoard *b) {
    if (cboard_is_threefold_repetition(b)) return 1;
    if (!cboard_has_repeated_history_hash(b)) return 0;

    int replies[256];
    int n = cboard_legal_move_indices(b, replies, /*sorted=*/0);
    for (int i = 0; i < n; i++) {
        CBoard child;
        memcpy(&child, b, sizeof(CBoard));
        cboard_push_index(&child, replies[i]);
        if (cboard_is_threefold_repetition(&child)) return 1;
    }
    return 0;
}

/* Does this board know every position since the last zeroing move (pawn move
 * or capture), and does none of them -- the current one included -- occur
 * twice?
 *
 * "Know": hash_stack holds the repetition keys of the positions since the
 * zeroing move (cboard_push clears it on a zeroing move; from_board fills it
 * from python-chess's move stack), so it covers the whole reversible run only
 * when it holds at least halfmove_clock entries. A board built from a FEN with
 * a positive clock and a shorter move stack does not, so the answer is 0; so
 * it is for a saturated stack, which stopped recording.
 *
 * Why (tb_leaf.CLeafProbe, #1619): a tablebase win/loss at a positive clock is
 * decided by its DTZ only when no threefold can interfere. With no repeat in
 * the run, every position since the zeroing move has occurred once. Along
 * play that is optimal by the EXACT DTZ, the exact |DTZ| strictly decreases
 * every ply whatever the defender plays, so the future positions differ from
 * each other and from the current one, and each can match at most one earlier
 * position: a position may recur once, none reaches a third occurrence. (The
 * STORED DTZ can stay the same across a ply -- 8/8/8/5K2/1nR4k/8/8/8 b stores
 * -1 and every reply leaves +1 -- so the argument is over the exact value.)
 * The test is sufficient, not necessary: a failing board only loses the
 * decisive answer.
 *
 * Precondition: positions are compared by cboard_repetition_key, which uses
 * the board's raw castling bits. python-chess and FIDE compare the rights
 * that can still be exercised (clean_castling_rights), so the two agree only
 * on boards whose rights are clean. The UCI position handler normalises
 * bogus rights before building the board (uci/engine.py); a board built from
 * uncleaned rights (e.g. "4k3/8/8/8/8/8/8/R3K3 w K -") can read
 * repetition-free where python-chess sees a repeat. */
static int cboard_repetition_free_since_zeroing(const CBoard *b) {
    if (b->hash_stack_len >= CBOARD_HASH_STACK_MAX) return 0;
    if ((int)b->hash_stack_len < (int)b->halfmove_clock) return 0;
    if (cboard_is_repetition(b)) return 0;
    return !cboard_has_repeated_history_hash(b);
}

/* repetition_free_since_zeroing() -> bool */
static PyObject* PyCBoard_repetition_free_since_zeroing(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return PyBool_FromLong(cboard_repetition_free_since_zeroing(&self->board));
}

/* root_terminal_actions(legal_indices, detect_draws=True)
 *   -> (mate_action, draw_actions)
 * Scans root children in one C pass. mate_action is -1 when absent.
 * Draw actions include immediate stalemate / 50-move / 3-fold / insufficient
 * material terminals. Mate has priority over draw adjudication, matching the
 * prior Python helper's is_checkmate() before is_game_over() order.
 *
 * When detect_draws is false only the mate is computed (draw_actions is empty).
 * Callers that won't use the draws — e.g. a root that isn't winning, where
 * draw terminals are never pruned — pass detect_draws=False to skip the
 * (potentially reply-claim) draw work entirely. */
static PyObject* PyCBoard_root_terminal_actions(PyCBoard *self, PyObject *args) {
    PyObject *legal_obj;
    int detect_draws = 1;
    if (!PyArg_ParseTuple(args, "O|p", &legal_obj, &detect_draws)) return NULL;

    PyArrayObject *legal_arr = (PyArrayObject*)PyArray_FROM_OTF(
        legal_obj, NPY_INT32, NPY_ARRAY_IN_ARRAY
    );
    if (!legal_arr) return NULL;
    if (PyArray_NDIM(legal_arr) != 1) {
        Py_DECREF(legal_arr);
        PyErr_SetString(PyExc_ValueError, "legal_indices must be a 1-D int32 array");
        return NULL;
    }

    npy_intp n = PyArray_SIZE(legal_arr);
    int32_t *legal = (int32_t*)PyArray_DATA(legal_arr);
    int32_t draws[256];
    int draw_n = 0;
    int mate_action = -1;

    for (npy_intp i = 0; i < n; i++) {
        int action = (int)legal[i];
        if (action < 0 || action >= 4672) {
            Py_DECREF(legal_arr);
            PyErr_SetString(PyExc_ValueError, "policy index out of range");
            return NULL;
        }

        CBoard child;
        memcpy(&child, &self->board, sizeof(CBoard));
        cboard_push_index(&child, action);

        int in_check = cboard_in_check(&child);
        if (in_check && !cboard_has_legal_moves(&child)) {
            mate_action = action;
            draw_n = 0;
            break;
        }

        if (!detect_draws) continue;

        if (
            cboard_can_claim_fifty_moves(&child)
            || cboard_can_claim_threefold_repetition(&child)
            || cboard_insufficient_material(&child)
        ) {
            if (draw_n < 256) draws[draw_n++] = (int32_t)action;
            continue;
        }

        if (!in_check && !cboard_has_legal_moves(&child)) {
            if (draw_n < 256) draws[draw_n++] = (int32_t)action;
        }
    }
    Py_DECREF(legal_arr);

    npy_intp dims[1] = {draw_n};
    PyArrayObject *draw_arr = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!draw_arr) return NULL;
    if (draw_n > 0) memcpy(PyArray_DATA(draw_arr), draws, (size_t)draw_n * sizeof(int32_t));

    PyObject *out = PyTuple_New(2);
    if (!out) {
        Py_DECREF(draw_arr);
        return NULL;
    }
    PyTuple_SET_ITEM(out, 0, PyLong_FromLong(mate_action));
    PyTuple_SET_ITEM(out, 1, (PyObject*)draw_arr);
    return out;
}

/* legal_move_indices() -> numpy int32 array */
static PyObject* PyCBoard_legal_move_indices(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    int indices[256];
    int count = cboard_legal_move_indices(&self->board, indices, /*sorted=*/1);
    npy_intp dims[1] = {count};
    PyArrayObject *arr = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!arr) return NULL;
    if (count > 0) memcpy(PyArray_DATA(arr), indices, count * sizeof(int));
    return (PyObject*)arr;
}

/* encode_planes() -> numpy (112, 8, 8) float32 */
static PyObject* PyCBoard_encode_planes(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return cboard_encode_112(&self->board);
}

static PyObject* PyCBoard_encode_planes_lc0_root(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return cboard_encode_112_lc0_root(&self->board);
}

/* encode_146() -> numpy (146, 8, 8) float32 */
static PyObject* PyCBoard_encode_146(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return cboard_encode_146(&self->board);
}

static PyObject* PyCBoard_encode_146_lc0_root(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return cboard_encode_146_lc0_root(&self->board);
}

static PyObject* PyCBoard_encode_146_lc0_root_legacy_meta(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    return cboard_encode_146_lc0_root_legacy_meta(&self->board);
}

/* Shared validation for the parameterized encode entry points. */
static int validate_encode_full_params(int hist_mode, int n_extra) {
    if (hist_mode < 0 || hist_mode > 2) {
        PyErr_Format(PyExc_ValueError, "hist_mode must be 0..2, got %d", hist_mode);
        return 0;
    }
    if (n_extra != FEAT_EXTRA_V1 && n_extra != FEAT_EXTRA_V2
            && n_extra != FEAT_EXTRA_V3_CHECKS
            && n_extra != FEAT_EXTRA_V3_XRAY
            && n_extra != FEAT_EXTRA_V3_SEE
            && n_extra != FEAT_EXTRA_V3_PASSERS) {
        PyErr_Format(PyExc_ValueError,
                     "n_extra must be %d (v1), %d (v2_threats), %d (v3_checks), "
                     "%d (v3_xray), %d (v3_see), or %d (v3_passers), got %d",
                     FEAT_EXTRA_V1, FEAT_EXTRA_V2, FEAT_EXTRA_V3_CHECKS,
                     FEAT_EXTRA_V3_XRAY, FEAT_EXTRA_V3_SEE, FEAT_EXTRA_V3_PASSERS,
                     n_extra);
        return 0;
    }
    return 1;
}

static int parse_encode_full_args(PyObject *args, int *hist_mode, int *n_extra) {
    *hist_mode = 0;
    *n_extra = FEAT_EXTRA_V1;
    if (!PyArg_ParseTuple(args, "|ii", hist_mode, n_extra))
        return 0;
    return validate_encode_full_params(*hist_mode, *n_extra);
}

/* compute_relations() -> numpy (5, 64, 64) uint8 dynamic relation matrices */
static PyObject* PyCBoard_compute_relations(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    npy_intp dims[3] = {FEAT_RELATION_COUNT, 64, 64};
    PyArrayObject *arr = (PyArrayObject*)PyArray_SimpleNew(3, dims, NPY_UINT8);
    if (!arr) return NULL;
    cboard_compute_relations(&self->board, (uint8_t*)PyArray_DATA(arr));
    return (PyObject*)arr;
}

/* encode_full(hist_mode=0, n_extra=34) -> numpy (112+n_extra, 8, 8) float32 */
static PyObject* PyCBoard_encode_full(PyCBoard *self, PyObject *args) {
    int hist_mode, n_extra;
    if (!parse_encode_full_args(args, &hist_mode, &n_extra)) return NULL;
    return cboard_encode_full(&self->board, hist_mode, n_extra);
}

/* encode_146_and_legal() -> (numpy(146,8,8), numpy(N,) int32)
 * Fused encode + legal move generation: one Python->C call instead of two,
 * avoids redundant cboard_to_boardstate construction. */
static PyObject* PyCBoard_encode_146_and_legal(PyCBoard *self, PyObject *Py_UNUSED(args)) {
    PyObject *enc = cboard_encode_146(&self->board);
    if (!enc) return NULL;
    int indices[256];
    int count = cboard_legal_move_indices(&self->board, indices, /*sorted=*/1);
    npy_intp dims[1] = {count};
    PyArrayObject *legal = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!legal) { Py_DECREF(enc); return NULL; }
    if (count > 0)
        memcpy(PyArray_DATA(legal), indices, count * sizeof(int));
    PyObject *result = PyTuple_Pack(2, enc, (PyObject*)legal);
    Py_DECREF(enc);
    Py_DECREF(legal);
    return result;
}

/* encode_full_and_legal(hist_mode=0, n_extra=34)
 * -> (numpy(112+n_extra,8,8), numpy(N,) int32) */
static PyObject* PyCBoard_encode_full_and_legal(PyCBoard *self, PyObject *args) {
    int hist_mode, n_extra;
    if (!parse_encode_full_args(args, &hist_mode, &n_extra)) return NULL;
    PyObject *enc = cboard_encode_full(&self->board, hist_mode, n_extra);
    if (!enc) return NULL;
    int indices[256];
    int count = cboard_legal_move_indices(&self->board, indices, /*sorted=*/1);
    npy_intp dims[1] = {count};
    PyArrayObject *legal = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!legal) { Py_DECREF(enc); return NULL; }
    if (count > 0)
        memcpy(PyArray_DATA(legal), indices, count * sizeof(int));
    PyObject *result = PyTuple_Pack(2, enc, (PyObject*)legal);
    Py_DECREF(enc);
    Py_DECREF(legal);
    return result;
}

/* Properties: turn, ep_square, halfmove_clock, castling, and bitboards */
static PyObject* PyCBoard_get_turn(PyCBoard *self, void *closure) {
    return PyBool_FromLong(self->board.turn == WHITE_C);
}
static PyObject* PyCBoard_get_ep_square(PyCBoard *self, void *closure) {
    if (self->board.ep_square < 0) Py_RETURN_NONE;
    return PyLong_FromLong(self->board.ep_square);
}
static PyObject* PyCBoard_get_halfmove_clock(PyCBoard *self, void *closure) {
    return PyLong_FromLong(self->board.halfmove_clock);
}
static PyObject* PyCBoard_get_castling(PyCBoard *self, void *closure) {
    return PyLong_FromLong(self->board.castling);
}
static PyObject* PyCBoard_get_pawns(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.bb[PAWN]);
}
static PyObject* PyCBoard_get_knights(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.bb[KNIGHT]);
}
static PyObject* PyCBoard_get_bishops(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.bb[BISHOP]);
}
static PyObject* PyCBoard_get_rooks(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.bb[ROOK]);
}
static PyObject* PyCBoard_get_queens(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.bb[QUEEN]);
}
static PyObject* PyCBoard_get_kings(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.bb[KING]);
}
static PyObject* PyCBoard_get_occ_white(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.occ[WHITE_C]);
}
static PyObject* PyCBoard_get_occ_black(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.occ[BLACK_C]);
}
static PyObject* PyCBoard_get_zobrist_hash(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(self->board.hash);
}
static PyObject* PyCBoard_get_transposition_key(PyCBoard *self, void *closure) {
    return PyLong_FromUnsignedLongLong(cboard_transposition_key(&self->board));
}
static PyObject* PyCBoard_get_hist_len(PyCBoard *self, void *closure) {
    return PyLong_FromLong(self->board.hist_len);
}
static PyObject* PyCBoard_get_hash_stack_len(PyCBoard *self, void *closure) {
    return PyLong_FromLong(self->board.hash_stack_len);
}
static PyObject* PyCBoard_get_ply(PyCBoard *self, void *closure) {
    return PyLong_FromLong(self->board.ply);
}
static PyObject* PyCBoard_get_history_fill(PyCBoard *self, void *closure) {
    return PyBool_FromLong(self->board.hist_fill);
}

/* set_history_fill(enabled) -> None; see CBoard.hist_fill */
static PyObject* PyCBoard_set_history_fill(PyCBoard *self, PyObject *arg) {
    int v = PyObject_IsTrue(arg);
    if (v < 0) return NULL;
    self->board.hist_fill = (int8_t)v;
    Py_RETURN_NONE;
}

static PyMethodDef PyCBoard_methods[] = {
    {"from_board", (PyCFunction)PyCBoard_from_board, METH_VARARGS | METH_CLASS,
     "Create CBoard from a python-chess Board"},
    {"from_raw", (PyCFunction)PyCBoard_from_raw, METH_VARARGS | METH_CLASS,
     "Create CBoard from raw integer arguments (no Python attribute access)"},
    {"copy", (PyCFunction)PyCBoard_copy, METH_NOARGS, "Copy board"},
    {"push_index", (PyCFunction)PyCBoard_push_index, METH_VARARGS,
     "Apply move by policy index (in-place)"},
    {"is_game_over", (PyCFunction)PyCBoard_is_game_over, METH_NOARGS,
     "Check if game is over"},
    {"terminal_value", (PyCFunction)PyCBoard_terminal_value, METH_NOARGS,
     "Get terminal value (-1, 0)"},
    {"legal_move_indices", (PyCFunction)PyCBoard_legal_move_indices, METH_NOARGS,
     "Get sorted legal move policy indices"},
    {"fen", (PyCFunction)PyCBoard_fen, METH_NOARGS, "FEN string"},
    {"result", (PyCFunction)PyCBoard_result, METH_NOARGS, "Game result string"},
    {"is_checkmate", (PyCFunction)PyCBoard_is_checkmate, METH_NOARGS, "Check if checkmate"},
    {"is_stalemate", (PyCFunction)PyCBoard_is_stalemate, METH_NOARGS, "Check if stalemate"},
    {"is_repetition", (PyCFunction)PyCBoard_is_repetition, METH_NOARGS,
     "2-fold repetition of the current position (python-chess is_repetition(2))"},
    {"is_threefold_repetition", (PyCFunction)PyCBoard_is_threefold_repetition, METH_NOARGS,
     "3-fold repetition of the current position (python-chess is_repetition(3))"},
    {"repetition_free_since_zeroing", (PyCFunction)PyCBoard_repetition_free_since_zeroing, METH_NOARGS,
     "Every position since the last zeroing move is known (the hash stack covers the "
     "halfmove clock) and none of them, the current one included, occurs twice"},
    {"has_legal_en_passant", (PyCFunction)PyCBoard_has_legal_en_passant, METH_NOARGS,
     "Is an en-passant capture available AND legal (python-chess has_legal_en_passant)"},
    {"root_terminal_actions", (PyCFunction)PyCBoard_root_terminal_actions, METH_VARARGS,
     "Return (mate_action, draw_actions) for legal root policy indices"},
    {"encode_planes", (PyCFunction)PyCBoard_encode_planes, METH_NOARGS,
     "Encode as (112, 8, 8) float32 LC0 planes"},
    {"encode_planes_lc0_root", (PyCFunction)PyCBoard_encode_planes_lc0_root, METH_NOARGS,
     "Encode as (112, 8, 8) float32 LC0 root-history planes"},
    {"encode_146", (PyCFunction)PyCBoard_encode_146, METH_NOARGS,
     "Encode as (146, 8, 8) float32 LC0+feature planes"},
    {"encode_146_lc0_root", (PyCFunction)PyCBoard_encode_146_lc0_root, METH_NOARGS,
     "Encode as (146, 8, 8) float32 LC0 root-history + feature planes"},
    {"encode_146_lc0_root_legacy_meta", (PyCFunction)PyCBoard_encode_146_lc0_root_legacy_meta, METH_NOARGS,
     "Encode as (146, 8, 8) LC0 root-history with legacy EP/rule50 metadata + feature planes"},
    {"encode_146_and_legal", (PyCFunction)PyCBoard_encode_146_and_legal, METH_NOARGS,
     "Encode (146,8,8) and return legal move indices in one call"},
    {"encode_full", (PyCFunction)PyCBoard_encode_full, METH_VARARGS,
     "encode_full(hist_mode=0, n_extra=34) -> (112+n_extra, 8, 8) float32. "
     "hist_mode: 0=full history, 1=lc0_root, 2=lc0_root_legacy_meta; "
     "n_extra: 34 (v1) or 63 (v2_threats)"},
    {"encode_full_and_legal", (PyCFunction)PyCBoard_encode_full_and_legal, METH_VARARGS,
     "encode_full_and_legal(hist_mode=0, n_extra=34) -> (planes, legal_indices)"},
    {"compute_relations", (PyCFunction)PyCBoard_compute_relations, METH_NOARGS,
     "Dynamic board-relation matrices as (5, 64, 64) uint8"},
    {"set_history_fill", (PyCFunction)PyCBoard_set_history_fill, METH_O,
     "set_history_fill(enabled) -> None. The lc0-root encoders write the oldest known "
     "position into history slots that do not exist, instead of zeros. Encoder only: "
     "repetitions and the halfmove clock are untouched. Kept by copy() and pushes."},
    {NULL}
};

static PyGetSetDef PyCBoard_getset[] = {
    {"turn", (getter)PyCBoard_get_turn, NULL, "Side to move (True=WHITE)", NULL},
    {"ep_square", (getter)PyCBoard_get_ep_square, NULL, "En passant square or None", NULL},
    {"halfmove_clock", (getter)PyCBoard_get_halfmove_clock, NULL, "Halfmove clock", NULL},
    {"castling", (getter)PyCBoard_get_castling, NULL, "Castling rights (4-bit)", NULL},
    {"pawns", (getter)PyCBoard_get_pawns, NULL, "Pawns bitboard", NULL},
    {"knights", (getter)PyCBoard_get_knights, NULL, "Knights bitboard", NULL},
    {"bishops", (getter)PyCBoard_get_bishops, NULL, "Bishops bitboard", NULL},
    {"rooks", (getter)PyCBoard_get_rooks, NULL, "Rooks bitboard", NULL},
    {"queens", (getter)PyCBoard_get_queens, NULL, "Queens bitboard", NULL},
    {"kings", (getter)PyCBoard_get_kings, NULL, "Kings bitboard", NULL},
    {"occ_white", (getter)PyCBoard_get_occ_white, NULL, "White occupancy", NULL},
    {"occ_black", (getter)PyCBoard_get_occ_black, NULL, "Black occupancy", NULL},
    {"zobrist_hash", (getter)PyCBoard_get_zobrist_hash, NULL,
     "Zobrist POSITION-IDENTITY hash (pieces, turn, castling; EP-blind). This is "
     "the value persisted as pos_hash/final_pos_hash in selfplay resume records, "
     "so it is deliberately stable. It is NOT the repetition key -- repetition "
     "needs the EP file when an EP capture is legal (see is_repetition()).", NULL},
    {"transposition_key", (getter)PyCBoard_get_transposition_key, NULL,
     "Search transposition key: zobrist_hash plus the EP file when an EP capture "
     "is available. Two boards sharing it have the same legal move set.", NULL},
    {"hist_len", (getter)PyCBoard_get_hist_len, NULL, "Number of history entries", NULL},
    {"hash_stack_len", (getter)PyCBoard_get_hash_stack_len, NULL, "Number of hash stack entries", NULL},
    {"ply", (getter)PyCBoard_get_ply, NULL, "Half-moves from game start", NULL},
    {"history_fill", (getter)PyCBoard_get_history_fill, NULL, "See set_history_fill()", NULL},
    {NULL}
};

/* Reject direct construction. ``PyType_GenericNew`` would otherwise accept
 * and silently ignore any args (e.g. ``CBoard(fen)``), handing back a zeroed
 * board whose squares are all empty — a footgun that looks like a parsed
 * position but isn't. Callers must use the ``from_board`` / ``from_raw``
 * classmethods. */
static int PyCBoard_init(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(args),
                         PyObject *Py_UNUSED(kwds)) {
    PyErr_SetString(
        PyExc_TypeError,
        "CBoard cannot be constructed directly; use CBoard.from_board(board) "
        "or CBoard.from_raw(...)");
    return -1;
}

static PyTypeObject PyCBoardType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_lc0_ext.CBoard",
    .tp_basicsize = sizeof(PyCBoard),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Lightweight C chess board for MCTS",
    .tp_methods = PyCBoard_methods,
    .tp_getset = PyCBoard_getset,
    .tp_new = PyType_GenericNew,
    .tp_init = PyCBoard_init,
};


/* ================================================================
 * Module definition
 * ================================================================ */

/* set_history_rep_fix(enabled: bool) -> None. Gated candidate toggle; see
 * g_history_rep_fix in _cboard_impl.h. Must be set identically in every C
 * module that encodes (also _mcts_tree for the batch path). */
static PyObject* py_set_history_rep_fix(PyObject *Py_UNUSED(self), PyObject *arg) {
    int v = PyObject_IsTrue(arg);
    if (v < 0) return NULL;
    g_history_rep_fix = v;
    Py_RETURN_NONE;
}

static inline int sf_multipv_row_score(const npy_int16 *row, int cp_sentinel,
                                       double *score_out) {
    const int move_idx = (int)row[0];
    const int cp = (int)row[1];
    const int mate = (int)row[2];
    if (move_idx < 0 || (mate == 0 && cp == cp_sentinel)) return 0;
    if (mate != 0) {
        /* EXACT mirror of chess_anti_engine.stockfish.wdl.mate_to_effective_cp,
         * the single mate -> score mapping (base 100000, step 100/ply, plies
         * floored at 500 so a long mate cannot walk down into the +/-32000 cp
         * band and flip sign). Change both or neither.
         *
         * Pinned in two places, because one is not enough: the regret vector
         * this feeds is a DIFFERENCE capped at 1000cp, so it can see the step
         * and the floor (test_native_sf_finalize.py) but NOT the base — a
         * shared offset cancels in every difference, and moving 100000 to
         * 90000 here leaves every regret bit-identical. The base is pinned
         * against the Python constant at source level by
         * test_mate_score_single_home.py::
         * test_c_mirror_literals_match_the_python_constants. */
        double plies = (double)(mate > 0 ? mate : -mate);
        if (plies > 500.0) plies = 500.0;
        *score_out = (mate > 0 ? 1.0 : -1.0) * (100000.0 - plies * 100.0);
    }
    else *score_out = (double)cp;
    return 1;
}

/* prepare_sf_multipv(rows, full_to_compact, encoded_size, raw_max,
 *                    cp_sentinel, regret_cap, want_regret)
 *
 * Fuses the two finalize-side passes over Stockfish's raw MultiPV rows:
 * padding/remapping the sparse stored rows and constructing the dense P0
 * regret vector. All Python/NumPy objects are validated and allocated before
 * the compute loops release the GIL, so completed games from independent
 * selfplay threads can finalize concurrently. */
static PyObject* py_prepare_sf_multipv(PyObject *Py_UNUSED(self), PyObject *args) {
    PyArrayObject *rows_arr;
    PyArrayObject *map_arr;
    int encoded_size;
    int raw_max;
    int cp_sentinel;
    double regret_cap;
    int want_regret;

    if (!PyArg_ParseTuple(args, "O!O!iiidp",
                          &PyArray_Type, &rows_arr,
                          &PyArray_Type, &map_arr,
                          &encoded_size, &raw_max, &cp_sentinel,
                          &regret_cap, &want_regret))
        return NULL;

    if (PyArray_TYPE(rows_arr) != NPY_INT16 || PyArray_NDIM(rows_arr) != 2 ||
        PyArray_DIM(rows_arr, 1) != 5 || !PyArray_ISCARRAY_RO(rows_arr)) {
        PyErr_SetString(PyExc_ValueError,
            "rows must be an aligned native C-contiguous int16 array with shape (K, 5)");
        return NULL;
    }
    if (PyArray_TYPE(map_arr) != NPY_INT32 || PyArray_NDIM(map_arr) != 1 ||
        !PyArray_ISCARRAY_RO(map_arr) || PyArray_DIM(map_arr, 0) < 4672) {
        PyErr_SetString(PyExc_ValueError,
            "full_to_compact must be an aligned native C-contiguous int32 array with at least 4672 entries");
        return NULL;
    }
    if ((encoded_size != 1858 && encoded_size != 4672) || raw_max <= 0 || regret_cap <= 0.0) {
        PyErr_SetString(PyExc_ValueError,
            "encoded_size must be 1858 or 4672, raw_max must be positive, and regret_cap must be > 0");
        return NULL;
    }

    const npy_intp n_rows = PyArray_DIM(rows_arr, 0);
    const npy_int16 *rows = (const npy_int16*)PyArray_DATA(rows_arr);
    const npy_int32 *full_to_compact = (const npy_int32*)PyArray_DATA(map_arr);
    for (npy_intp i = 0; i < n_rows; ++i) {
        const int move_idx = (int)rows[i * 5];
        if (move_idx >= 4672) {
            PyErr_SetString(PyExc_ValueError, "rows contains a move index outside the 4672 policy space");
            return NULL;
        }
        if (encoded_size == 1858 && move_idx >= 0) {
            const int encoded_idx = (int)full_to_compact[move_idx];
            if (encoded_idx < -1 || encoded_idx >= encoded_size) {
                PyErr_SetString(PyExc_ValueError, "full_to_compact contains an out-of-range entry");
                return NULL;
            }
        }
    }

    npy_intp padded_dims[2] = {(npy_intp)raw_max, 5};
    PyArrayObject *padded = (PyArrayObject*)PyArray_EMPTY(2, padded_dims, NPY_INT16, 0);
    if (!padded) return NULL;
    npy_int16 *padded_data = (npy_int16*)PyArray_DATA(padded);

    const npy_intp copied_rows = n_rows < (npy_intp)raw_max ? n_rows : (npy_intp)raw_max;
    npy_intp scored_count = 0;
    double best_score = -1.0e300;
    double worst_regret = 0.0;

    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < raw_max; ++i) {
        npy_int16 *dst = padded_data + (npy_intp)i * 5;
        dst[0] = -1;
        dst[1] = (npy_int16)cp_sentinel;
        dst[2] = 0;
        dst[3] = -1;
        dst[4] = -1;
    }
    for (npy_intp i = 0; i < copied_rows; ++i) {
        const npy_int16 *src = rows + i * 5;
        npy_int16 *dst = padded_data + i * 5;
        for (int col = 0; col < 5; ++col) dst[col] = src[col];
        const int move_idx = (int)src[0];
        if (encoded_size == 1858)
            dst[0] = move_idx < 0 ? -1 : (npy_int16)full_to_compact[move_idx];
    }
    if (want_regret) {
        for (npy_intp i = 0; i < n_rows; ++i) {
            const npy_int16 *row = rows + i * 5;
            double score;
            if (!sf_multipv_row_score(row, cp_sentinel, &score)) continue;
            if (score > best_score) best_score = score;
            ++scored_count;
        }
        if (scored_count > 0) {
            for (npy_intp i = 0; i < n_rows; ++i) {
                const npy_int16 *row = rows + i * 5;
                double score;
                if (!sf_multipv_row_score(row, cp_sentinel, &score)) continue;
                double regret = (best_score - score) / regret_cap;
                if (regret < 0.0) regret = 0.0;
                if (regret > 1.0) regret = 1.0;
                if (regret > worst_regret) worst_regret = regret;
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *regret_obj = Py_None;
    Py_INCREF(Py_None);
    if (want_regret && scored_count > 0) {
        npy_intp regret_dims[1] = {(npy_intp)encoded_size};
        PyArrayObject *regret = (PyArrayObject*)PyArray_EMPTY(1, regret_dims, NPY_FLOAT32, 0);
        if (!regret) {
            Py_DECREF(padded);
            Py_DECREF(regret_obj);
            return NULL;
        }
        npy_float32 *regret_data = (npy_float32*)PyArray_DATA(regret);
        const npy_float32 default_regret = (npy_float32)((worst_regret + 1.0) / 2.0);
        Py_BEGIN_ALLOW_THREADS
        for (int i = 0; i < encoded_size; ++i) regret_data[i] = default_regret;
        for (npy_intp i = 0; i < n_rows; ++i) {
            const npy_int16 *row = rows + i * 5;
            const int move_idx = (int)row[0];
            double score;
            if (!sf_multipv_row_score(row, cp_sentinel, &score)) continue;
            double value = (best_score - score) / regret_cap;
            if (value < 0.0) value = 0.0;
            if (value > 1.0) value = 1.0;
            const int encoded_idx = encoded_size == 4672
                ? move_idx : (int)full_to_compact[move_idx];
            if (encoded_idx >= 0 && encoded_idx < encoded_size)
                regret_data[encoded_idx] = (npy_float32)value;
        }
        Py_END_ALLOW_THREADS
        Py_DECREF(regret_obj);
        regret_obj = (PyObject*)regret;
    }

    PyObject *result = PyTuple_New(2);
    if (!result) {
        Py_DECREF(padded);
        Py_DECREF(regret_obj);
        return NULL;
    }
    PyTuple_SET_ITEM(result, 0, (PyObject*)padded);
    PyTuple_SET_ITEM(result, 1, regret_obj);
    return result;
}

/* encode_full_batch(boards_seq, out_ndarray, hist_mode=0, n_extra=34) -> None
 * Encode N CBoards into the first N rows of a pre-allocated, aligned,
 * C-contiguous (>=N, 112+n_extra, 8, 8) float32 array (rows past N are left
 * untouched, so a larger reusable buffer is fine). hist_mode matches
 * CBoard.encode_full: 0=full history, 1=lc0_root, 2=lc0_root_legacy_meta.
 * Writes in-place; does not allocate per board; releases the GIL for the
 * encode loop. */
static PyObject* py_encode_full_batch(PyObject *self, PyObject *args) {
    PyObject *boards_seq;
    PyObject *out_obj;
    int hist_mode = 0;
    int n_extra = FEAT_EXTRA_V1;

    if (!PyArg_ParseTuple(args, "OO|ii", &boards_seq, &out_obj, &hist_mode, &n_extra))
        return NULL;
    if (!validate_encode_full_params(hist_mode, n_extra))
        return NULL;

    PyObject *seq = PySequence_Fast(boards_seq, "boards_seq must be a sequence of CBoard");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);

    if (!PyArray_Check(out_obj)) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_TypeError, "out_ndarray must be a NumPy array");
        return NULL;
    }
    PyArrayObject *out_arr = (PyArrayObject*)out_obj;
    if (PyArray_TYPE(out_arr) != NPY_FLOAT32) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "out_ndarray must have dtype float32");
        return NULL;
    }
    if (PyArray_NDIM(out_arr) != 4) {
        Py_DECREF(seq);
        PyErr_Format(PyExc_ValueError,
                     "out_ndarray must have ndim 4, got %d", PyArray_NDIM(out_arr));
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(out_arr)) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "out_ndarray must be writable");
        return NULL;
    }
    if (!PyArray_IS_C_CONTIGUOUS(out_arr)) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "out_ndarray must be C-contiguous");
        return NULL;
    }
    if (!PyArray_ISALIGNED(out_arr)) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "out_ndarray must be aligned");
        return NULL;
    }
    /* >= n (not ==): allows encoding into the head of a larger reusable
     * buffer, matching the _mcts_tree.c batch-encode output contract. */
    if (PyArray_DIM(out_arr, 0) < n) {
        Py_DECREF(seq);
        PyErr_Format(PyExc_ValueError,
                     "out_ndarray shape[0] must be >= len(boards_seq) (%zd), got %zd",
                     n, (Py_ssize_t)PyArray_DIM(out_arr, 0));
        return NULL;
    }
    if (PyArray_DIM(out_arr, 1) != 112 + n_extra) {
        Py_DECREF(seq);
        PyErr_Format(PyExc_ValueError,
                     "out_ndarray shape[1] must be 112+n_extra (%d), got %zd",
                     112 + n_extra, (Py_ssize_t)PyArray_DIM(out_arr, 1));
        return NULL;
    }
    if (PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(seq);
        PyErr_Format(PyExc_ValueError,
                     "out_ndarray spatial dims must be (8, 8), got (%zd, %zd)",
                     (Py_ssize_t)PyArray_DIM(out_arr, 2),
                     (Py_ssize_t)PyArray_DIM(out_arr, 3));
        return NULL;
    }

    /* Collect the CBoard pointers under the GIL, then release it for the
     * encode loop (pure C reads/writes, no Python API) so encode work can
     * overlap other Python threads — same pattern as _mcts_tree.c's batch
     * encode. `seq` keeps every board alive across the nogil region. */
    const CBoard **board_ptrs = (const CBoard**)PyMem_Malloc(
        (size_t)(n > 0 ? n : 1) * sizeof(CBoard*));
    if (!board_ptrs) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PySequence_Fast_GET_ITEM(seq, i);  /* borrowed */
        if (!PyObject_TypeCheck(item, &PyCBoardType)) {
            PyErr_Format(PyExc_TypeError,
                         "boards_seq[%zd] must be a CBoard, got %s",
                         i, Py_TYPE(item)->tp_name);
            PyMem_Free(board_ptrs);
            Py_DECREF(seq);
            return NULL;
        }
        board_ptrs[i] = &((PyCBoard*)item)->board;
    }

    float *out_data = (float*)PyArray_DATA(out_arr);
    size_t row_floats = (size_t)(112 + n_extra) * 64;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) {
        cboard_encode_full_into(board_ptrs[i], out_data + (size_t)i * row_floats,
                                hist_mode, n_extra);
    }
    Py_END_ALLOW_THREADS

    PyMem_Free(board_ptrs);
    Py_DECREF(seq);
    Py_RETURN_NONE;
}


/* ================================================================
 * Position-API queries (chess_anti_engine/position.py)
 *
 * Module-level functions taking a CBoard, so the python-chess-free position
 * API can reach the board's own move generator, policy map and attack tables
 * without new CBoard methods. They add no rule of their own: each is a thin
 * view of code the search already runs.
 * ================================================================ */

static const CBoard *position_board_arg(PyObject *obj) {
    if (!PyObject_TypeCheck(obj, &PyCBoardType)) {
        PyErr_Format(PyExc_TypeError, "expected a CBoard, got %s", Py_TYPE(obj)->tp_name);
        return NULL;
    }
    return &((PyCBoard*)obj)->board;
}

/* position_legal_moves(cb) -> tuple[(action, from_sq, to_sq, promotion), ...]
 *
 * The legal moves of the side to move in ascending 4672 action-index order
 * (the order CBoard.legal_move_indices returns). Squares are a1=0 .. h8=63 in
 * real (not side-to-move) coordinates, decoded through POLICY_LUT, the same
 * table cboard_push_index reads. promotion: 0 = none, 2/3/4/5 = knight /
 * bishop / rook / queen (piece index + 1, cboard_push's convention). The
 * LUT's tentative queen flag on a queen-like move to the last rank is resolved
 * here exactly as cboard_push resolves it: a queen promotion iff a pawn makes
 * the move. */
static PyObject* py_position_legal_moves(PyObject *Py_UNUSED(self), PyObject *arg) {
    const CBoard *b = position_board_arg(arg);
    if (!b) return NULL;
    int indices[CBOARD_MAX_LEGAL_MOVES];
    int n = cboard_legal_move_indices(b, indices, /*sorted=*/1);
    PyObject *out = PyTuple_New(n);
    if (!out) return NULL;
    for (int i = 0; i < n; i++) {
        PolicyMove pm = POLICY_LUT[b->turn][indices[i]];
        int promo = pm.promotion;
        if (promo == PROMO_MAYBE_QUEEN) {
            int to_rank = sq_rank(pm.to_sq);
            promo = (piece_type_at(b, pm.from_sq) == PAWN && (to_rank == 0 || to_rank == 7))
                ? PROMO_MAYBE_QUEEN : 0;
        }
        PyObject *item = Py_BuildValue("(iiii)", indices[i], (int)pm.from_sq, (int)pm.to_sq, promo);
        if (!item) { Py_DECREF(out); return NULL; }
        PyTuple_SET_ITEM(out, i, item);
    }
    return out;
}

/* position_in_check(cb) -> bool: cboard_in_check, the predicate behind
 * CBoard.is_checkmate / is_stalemate (False when the side to move has no
 * king; the lowest king square when it has several). */
static PyObject* py_position_in_check(PyObject *Py_UNUSED(self), PyObject *arg) {
    const CBoard *b = position_board_arg(arg);
    if (!b) return NULL;
    return PyBool_FromLong(cboard_in_check(b));
}

/* position_attackers(cb, by_white, square) -> int bitboard of the pieces of
 * one colour that attack `square` on the current occupancy -- the sets
 * is_attacked_by tests, returned instead of OR-ed into a bool. */
static PyObject* py_position_attackers(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *board_obj;
    int by_white, sq;
    if (!PyArg_ParseTuple(args, "Opi", &board_obj, &by_white, &sq)) return NULL;
    const CBoard *b = position_board_arg(board_obj);
    if (!b) return NULL;
    if (sq < 0 || sq > 63) {
        PyErr_Format(PyExc_ValueError, "square must be 0..63, got %d", sq);
        return NULL;
    }
    int c = by_white ? WHITE_C : BLACK_C;
    uint64_t mine = b->occ[c];
    uint64_t occ = b->occ[0] | b->occ[1];
    uint64_t m = 0;
    m |= PAWN_ATTACKS[1 - c][sq] & b->bb[PAWN] & mine;
    m |= KNIGHT_ATTACKS[sq] & b->bb[KNIGHT] & mine;
    m |= KING_ATTACKS[sq] & b->bb[KING] & mine;
    m |= bishop_attacks(sq, occ) & (b->bb[BISHOP] | b->bb[QUEEN]) & mine;
    m |= rook_attacks(sq, occ) & (b->bb[ROOK] | b->bb[QUEEN]) & mine;
    return PyLong_FromUnsignedLongLong(m);
}

static PyMethodDef methods[] = {
    {"set_history_rep_fix", py_set_history_rep_fix, METH_O,
     "set_history_rep_fix(enabled) -> None. Toggle the lc0-root per-slot "
     "repetition-plane fix (gated candidate; default off)."},
    {"encode_piece_planes", py_encode_piece_planes, METH_VARARGS,
     "Convert bitboards to oriented piece planes. "
     "encode_piece_planes(bitboards_u64, turns_i32, n_steps) -> float32(n_steps*12, 8, 8)"},
    {"legal_move_policy_indices", py_legal_move_policy_indices, METH_VARARGS,
     "Generate sorted legal move policy indices from bitboard state. "
     "legal_move_policy_indices(us_p, us_n, us_b, us_r, us_q, us_k, "
     "th_p, th_n, th_b, th_r, th_q, th_k, turn, ck, cq, tk, tq, ep) -> int32[]"},
    {"prepare_sf_multipv", py_prepare_sf_multipv, METH_VARARGS,
     "prepare_sf_multipv(rows, full_to_compact, encoded_size, raw_max, "
     "cp_sentinel, regret_cap, want_regret) -> (padded_rows, regret_or_none). "
     "Fused replay-finalization helper; compute loops release the GIL."},
    {"encode_full_batch", py_encode_full_batch, METH_VARARGS,
     "encode_full_batch(boards_seq, out_ndarray, hist_mode=0, n_extra=34) -> None. "
     "Encode N CBoards into a pre-allocated (N, 112+n_extra, 8, 8) float32 array. "
     "hist_mode: 0=full history, 1=lc0_root, 2=lc0_root_legacy_meta."},
    {"position_legal_moves", py_position_legal_moves, METH_O,
     "position_legal_moves(cb) -> tuple of (action, from_sq, to_sq, promotion), "
     "ascending action order; promotion 0 or 2..5 (N, B, R, Q)."},
    {"position_in_check", py_position_in_check, METH_O,
     "position_in_check(cb) -> bool. Is the side to move in check?"},
    {"position_attackers", py_position_attackers, METH_VARARGS,
     "position_attackers(cb, by_white, square) -> int bitboard of attackers."},
    DEEPFIN_SLIDER_PY_METHODS
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_lc0_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__lc0_ext(void) {
    import_array();
    cboard_init_all();
    init_tables_features();

    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;

    if (PyType_Ready(&PyCBoardType) < 0) return NULL;
    Py_INCREF(&PyCBoardType);
    PyModule_AddObject(m, "CBoard", (PyObject*)&PyCBoardType);

    /* Which slider backend THIS binary compiled: "pext", "magic", or "rays".
     * Read off the shipped .so, not off the build system's intent — see the
     * gate comment in encoding/_slider_attacks_impl.h. */
    if (PyModule_AddStringConstant(m, "SLIDER_BACKEND",
                                   DEEPFIN_SLIDER_BACKEND_NAME) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
