/*
 * _mcts_tree.c — Array-based MCTS tree with C-accelerated select/expand/backprop.
 *
 * Replaces Python Node objects + dict-based children with contiguous arrays.
 * The hot MCTS inner loop (select → expand → backprop) runs entirely in C.
 * Python only handles leaf board creation, encoding, and GPU evaluation.
 *
 * Tree layout:
 *   Per-node arrays: N (int32), W (double), prior (double), expanded (int8),
 *                    parent (int32), action_from_parent (int32),
 *                    num_children (int32), children_offset (int32)
 *   Children pool:   child_action (int32), child_node (int32)
 *                    stored contiguously, indexed by [children_offset + i]
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Pure-C CBoard implementation (bitboard utilities, attack tables, move gen, CBoard) */
#include "../encoding/_cboard_impl.h"
/* Feature planes for fused encode_146 */
#include "../encoding/_features_impl.h"
/* The same input as 166 words; the network makes the planes from them */
#include "../encoding/_packed_row_impl.h"

#define IS_SUPPORTED_EXTRA_FEATURES(n) \
    ((n) == FEAT_EXTRA_V1 || (n) == FEAT_EXTRA_V2 || \
     (n) == FEAT_EXTRA_V3_CHECKS || (n) == FEAT_EXTRA_V3_XRAY || \
     (n) == FEAT_EXTRA_V3_SEE || (n) == FEAT_EXTRA_V3_PASSERS)
/* Eval-plugin seam: the tree holds a POINTER to a value provider, never a
 * hard-wired evaluator call. The NNUE provider is the first one; a leaf qsearch
 * composes by holding an inner {provider, ctx} pair and recursing through
 * cae_value_eval(). See _value_provider.h for the in-check contract.
 *
 * ⚑ This includes the seam's CONTRACT only — types, the dispatch helpers, and
 * the capsule shape. It deliberately does NOT include any provider's
 * implementation header: those are header-only statics, so including one here
 * would compile a SECOND copy of that evaluator into this extension, with its
 * own kernel-selection flag and its own weight cache. The tree would then run
 * an evaluator that nobody had configured and map the same weights twice, and
 * both symptoms are invisible from the outside — the numbers still look like
 * evaluations. Providers arrive at run time through their published capsule. */
#include "_value_provider.h"

/* The solved lattice and the search-time terminal test. Extracted from this
 * file so the check resolver decides "terminal, and worth what" with the SAME
 * code the tree does, rather than a second copy that can drift. */
#include "_search_terminal.h"
/* Diagnostic census uses the SAME structural equality as the canonical graph.
 * No graph or search state is added to MCTSTree. */
#include "_position_dag.h"

/* PyCBoard layout — must match _lc0_ext.c's typedef exactly. */
typedef struct { PyObject_HEAD CBoard board; } PyCBoard;

/* WDL logits → Q value: softmax([w,d,l]) then (p_w - p_l). */
static inline double wdl_logits_to_q(double w, double d, double l) {
    double mx = fmax(fmax(w, d), l);
    double ew = exp(w - mx), ed = exp(d - mx), el = exp(l - mx);
    double ws = ew + ed + el;
    return (ws > 0.0) ? ((ew - el) / ws) : 0.0;
}

/* N/W are read and updated by multiple GIL-released walker threads. Keep the
 * operations relaxed (selection tolerates stale statistics), but make each
 * access atomic so concurrent backprops cannot lose W updates and readers do
 * not participate in a C data race. GCC's generic __atomic builtins support
 * floating-point values through a compare/exchange loop. */
static inline int32_t atomic_load_i32(const int32_t *p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}

static inline double atomic_load_double(const double *p) {
    double value;
    __atomic_load(p, &value, __ATOMIC_RELAXED);
    return value;
}

static inline void atomic_store_double(double *p, double value) {
    __atomic_store(p, &value, __ATOMIC_RELAXED);
}

/* atomic_add_double lives next to tree_backprop (see PR #138): uint64 CAS
 * on the bit pattern. Readers use atomic_load_* above so concurrent select
 * does not race with that writer. */

static inline float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    /* Round to nearest-even before truncating lower 16 mantissa bits. */
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

/* Fast deterministic fingerprint of an already-encoded network row. This is
 * for cache indexing only: callers that need collision-proof identity should
 * still verify against stored encoded bytes on hits. */
static inline void encoded_row_fingerprint128(
    const float *row, int n_planes, uint64_t *out0, uint64_t *out1
) {
    const unsigned char *p = (const unsigned char *)row;
    const size_t n = (size_t)n_planes * 64 * sizeof(float);
    uint64_t h0 = UINT64_C(1469598103934665603);
    uint64_t h1 = UINT64_C(1099511628211) ^ (uint64_t)n;
    for (size_t i = 0; i < n; i++) {
        h0 ^= (uint64_t)p[i];
        h0 *= UINT64_C(1099511628211);
        h1 ^= ((uint64_t)p[i] + UINT64_C(0x9e3779b97f4a7c15) + (h1 << 6) + (h1 >> 2));
        h1 *= UINT64_C(14029467366897019727);
    }
    *out0 = h0;
    *out1 = h1;
}

/* Input wrappers may coerce. Writable outputs must not: a temporary contiguous
 * copy would absorb writes and then be discarded without updating the caller. */
#define FROMANY_1D(obj, dtype) \
    ((PyArrayObject *)PyArray_FROMANY((obj), (dtype), 1, 1, NPY_ARRAY_CARRAY_RO))
#define FROMANY_2D(obj, dtype) \
    ((PyArrayObject *)PyArray_FROMANY((obj), (dtype), 2, 2, NPY_ARRAY_CARRAY_RO))

static PyArrayObject *require_output_array(PyObject *obj, int dtype, int ndim) {
    if (!PyArray_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "output must be a NumPy array");
        return NULL;
    }
    PyArrayObject *arr = (PyArrayObject *)obj;
    if (PyArray_TYPE(arr) != dtype || PyArray_NDIM(arr) != ndim ||
        !PyArray_ISCARRAY(arr)) {
        PyErr_SetString(PyExc_ValueError,
            "output must be a writable C-contiguous native array with the required dtype and rank");
        return NULL;
    }
    Py_INCREF(arr);
    return arr;
}

#define FROMANY_1D_RW(obj, dtype) require_output_array((obj), (dtype), 1)
#define FROMANY_2D_RW(obj, dtype) require_output_array((obj), (dtype), 2)
#define FROMANY_4D_RW(obj, dtype) require_output_array((obj), (dtype), 4)

/* Cached PyCBoard type pointer — resolved lazily on first use so we don't
 * need a compile-time dependency on the _lc0_ext module's type object. */
static PyTypeObject *_cached_cboard_type = NULL;

static int ensure_cboard_type(void) {
    if (_cached_cboard_type) return 0;
    PyObject *mod = PyImport_ImportModule("chess_anti_engine.encoding._lc0_ext");
    if (!mod) return -1;
    PyObject *type_obj = PyObject_GetAttrString(mod, "CBoard");
    Py_DECREF(mod);
    if (!type_obj) return -1;
    if (!PyType_Check(type_obj) ||
        ((PyTypeObject *)type_obj)->tp_basicsize != (Py_ssize_t)sizeof(PyCBoard)) {
        Py_DECREF(type_obj);
        PyErr_SetString(PyExc_ImportError,
            "CBoard extension ABI mismatch; rebuild C extensions");
        return -1;
    }
    /* Retain one module-lifetime reference so the cached type cannot dangle. */
    _cached_cboard_type = (PyTypeObject *)type_obj;
    return 0;
}

/* Validate and extract CBoard pointers from a Python list.
 * Returns 0 on success, -1 on error (Python exception set).
 * mode=0: copy boards into out_boards (caller provides CBoard[n])
 * mode=1: store pointers into out_ptrs (caller provides const CBoard*[n]) */
static int extract_cboards(PyObject *list, int32_t n,
                           CBoard *out_boards, const CBoard **out_ptrs) {
    if (n <= 0) return 0;
    if (ensure_cboard_type() < 0) return -1;
    PyTypeObject *cb_type = _cached_cboard_type;
    for (int32_t i = 0; i < n; i++) {
        PyObject *item = PyList_GET_ITEM(list, i);
        if (Py_TYPE(item) != cb_type) {
            PyErr_SetString(PyExc_TypeError, "all list elements must be CBoard objects");
            return -1;
        }
        PyCBoard *pcb = (PyCBoard *)item;
        if (out_boards) out_boards[i] = pcb->board;
        if (out_ptrs) out_ptrs[i] = &pcb->board;
    }
    return 0;
}

#define MCTS_MAX_PATH      512  /* max tree-traversal depth per query */

/* ================================================================
 * Tree data structure
 * ================================================================ */

#define INITIAL_NODE_CAP   4096
#define INITIAL_CHILD_CAP  65536
/* Node and child ids are int32: no pool may hold more slots than this. The
 * UCI search stops (tree_ids) well before node_count gets near it. */
#define TREE_MAX_SLOTS     ((int64_t)INT32_MAX - 1)

/* Solved-node status, from the node's side-to-move perspective.
 * Stored in TreeData.solved[node_id] as int8_t.
 *   UNKNOWN: not proven (default for any new node).
 *   WIN:     STM is provably winning (some legal move leads to opponent LOSS).
 *   LOSS:    STM is provably losing (every legal move leaves opponent WINning,
 *            or the leaf itself is checkmate against STM).
 *   DRAW:    STM provably draws (no winning child; at least one drawing child;
 *            no losing child — or terminal stalemate / 50-move / repetition /
 *            insufficient material).
 * Backup is min/max-style and respects the side-flip across plies.
 * SOLVED_UNKNOWN/WIN/LOSS/DRAW are defined in _search_terminal.h. */

static double solved_value(int8_t status) {
    return status == SOLVED_DRAW ? 0.0 : (double)status;
}

#define VLOSS_MODE_LEGACY        0
#define VLOSS_MODE_VIRTUAL_MEAN  1

/* How batch_process_ply builds the DRAW axis of the stored `search_wdl`
 * training target. Mirrored on the Python side by
 * stockfish/wdl.py::SEARCH_WDL_DRAW_* and selfplay/config.py's
 * `search_wdl_draw_mode`; the int encoding has one home, in
 * network_turn.py::_SWDL_DRAW_MODE_TO_C.
 *
 *   NET_RAW      (production) D = the net's RAW root draw output, and the
 *                searched q is clamped to +-(1 - D). Self-referential on the D
 *                axis, and the clamp caps target confidence on decisive rows.
 *   PARAMETRIC_Q (Tier-14 arm (a)) the WHOLE triple from the searched q via the
 *                cp-logistic family's own implied draw curve. No net-WDL input.
 */
#define SWDL_DRAW_NET_RAW        0
#define SWDL_DRAW_PARAMETRIC_Q   1

typedef struct {
    /* Per-node arrays */
    int32_t *N;                /* visit count */
    double  *W;                /* total value */
    double  *prior;            /* prior probability */
    int8_t  *expanded;         /* 1 if expanded */
    int32_t *parent;           /* parent node id (-1 for root) */
    int32_t *action_from_parent; /* action index that led here from parent */
    int32_t *num_children;     /* number of children */
    int32_t *children_offset;  /* offset into children pool */
    int32_t *virtual_loss;     /* vloss count per node (walker-pool scaffolding, phase 2+3). */
    int8_t  *solved;           /* SOLVED_UNKNOWN/WIN/LOSS/DRAW from this node's STM perspective.
                                * 0 = unknown (default). Once set non-zero, value is proven and
                                * MCTS selection short-circuits. See SOLVED_* constants below. */
    int8_t  *has_solved_child; /* 1 iff at least one direct child has solved != UNKNOWN.
                                * Lets the selection hot path skip the solved-aware pre-pass
                                * entirely on the common case where no propagation has reached
                                * this node yet. Set inside tree_mark_solved_and_propagate
                                * whenever a child's solved status changes. */

    int32_t node_count;
    int32_t node_cap;

    /* Children pool (contiguous) */
    int32_t *child_action;     /* action index */
    int32_t *child_node;       /* node id */

    int32_t child_count;
    int32_t child_cap;

    /* Optional CBoard cache for prepare_gumbel_leaves (lazily allocated).
     * DENSE: cb_slot maps node_id -> index into cb_pool (-1 = no entry), and
     * cb_pool holds only the boards actually cached (about one per evaluated
     * leaf, i.e. ~1 in 25 nodes). The previous layout stored one CBoard
     * (~1.6 KB) per node id, so it ALLOCATED ~25x the boards it held and made
     * one or two 4 KB pages resident per entry — the capacity-based
     * memory_bytes() then reported ~41 KB per visit against ~7 KB of RSS. */
    int32_t *cb_slot;       /* [cb_slot_cap] pool index per node id, -1 = none */
    int32_t  cb_slot_cap;   /* allocated length of cb_slot (tracks node_cap) */
    CBoard  *cb_pool;       /* [cb_pool_cap] cached boards, insertion order */
    double  *cb_raw;        /* [cb_pool_cap] the network value of the node that owns
                             * the slot, in its side-to-move frame; NAN until the
                             * node is evaluated. Read by tree_raw_value. */
    int32_t  cb_pool_count; /* live entries in cb_pool and cb_raw */
    int32_t  cb_pool_cap;   /* allocated length of cb_pool and cb_raw */

    /* Upper bound on node slots ONE tree_grow_nodes call may add (0 = plain
     * doubling, the selfplay/training default). The UCI engine sets it so a
     * growth step near the Hash cap cannot double a multi-GB node arena in
     * one go (node arrays are zero-filled on growth, so capacity is resident).
     * Configuration, not tree state: survives reset() and reset_compact(). */
    int32_t  grow_step_max;

    /* Per-node Zobrist hash (for DAG transposition detection) */
    uint64_t *node_hash;    /* hash per node_id */

    /* Hash table: zobrist_hash → node_id (direct-mapped, -1 = empty) */
    int32_t  *hash_table;
    int32_t   ht_cap;       /* power of 2 */
    int32_t   ht_mask;      /* ht_cap - 1 */

    /* Lc0-style visit-dependent Cpuct (tree_select_child only):
     *   c(N) = c_puct + factor * log((N + base) / base)   // current Lc0 classic
     * factor <= 0 → fixed c_puct (legacy bit-identical when factor=0).
     * base is clamped to >= 1 at use time. Survives reset()/reset_compact(). */
    double puct_cpuct_factor;
    double puct_cpuct_base;

    /* Structure-mutation lock (phase 4): held during tree_expand (which can
     * trigger tree_grow_nodes/tree_grow_children realloc), tree_ht_insert,
     * and other writes that could race with concurrent walkers.
     *
     * Readers (descent, backprop) do NOT hold this lock on the hot path:
     *   - N[] is atomically incremented in tree_backprop
     *   - expanded[] uses acquire/release atomics so "expanded==1" implies
     *     children[] / children_offset[] / num_children[] are fully visible
     *   - W[] is WRITTEN with an atomic CAS loop in tree_backprop (a plain
     *     += loses updates under concurrent backprop — the multi-GPU pucv
     *     pool runs 8 workers x 512-leaf batches through shared hot nodes,
     *     a far denser collision regime than the ~2 walkers the old racy
     *     write was accepted for). Reads use relaxed atomics: selection can
     *     observe stale Q, matching the lc0 MCTS concurrency model, without
     *     participating in a C data race.
     *
     * Realloc (tree_grow_nodes) is the only scenario where readers can
     * segfault on a stale pointer. Callers that expect multi-walker use
     * MUST call MCTSTree.reserve(max_nodes) upfront so no realloc fires
     * during concurrent descent. */
    pthread_mutex_t tree_lock;
    int tree_lock_initialized;
} TreeData;

/* Cached board of node `nid`, or NULL when it has none. */
static inline const CBoard *tree_cb_lookup(const TreeData *t, int32_t nid) {
    if (nid < 0 || nid >= t->cb_slot_cap) return NULL;
    int32_t slot = t->cb_slot[nid];
    return slot >= 0 ? &t->cb_pool[slot] : NULL;
}

/* Record the network value of `nid`. A node without a cached board has no slot
 * and is skipped: tree_raw_value then derives the value. */
static inline void tree_set_raw_value(TreeData *t, int32_t nid, double value) {
    if (nid >= 0 && nid < t->cb_slot_cap && t->cb_slot[nid] >= 0)
        t->cb_raw[t->cb_slot[nid]] = value;
}

/* The network's own value of node `nid`, before any search below it.
 *
 * Every leaf the Gumbel search evaluates stored it. A node that has none
 * (expanded by a PUCT walker, or its board did not fit the cache) gets the mean
 * of what its OWN visits backed up: W[nid] is those visits minus everything that
 * came up through the children, so adding the children's W back leaves them. That
 * is the network value too, up to rounding. It is not for a transposition
 * recipient, whose own visit backed up the donor's search average; the reuse site
 * therefore stores the donor's raw value. */
static double tree_raw_value(const TreeData *t, int32_t nid) {
    if (nid < t->cb_slot_cap && t->cb_slot[nid] >= 0) {
        double stored = t->cb_raw[t->cb_slot[nid]];
        if (!isnan(stored)) return stored;
    }
    int32_t total_n = atomic_load_i32(&t->N[nid]);
    double total_w = atomic_load_double(&t->W[nid]);
    int32_t own_n = total_n;
    double own_w = total_w;
    const int32_t off = t->children_offset[nid];
    for (int32_t i = 0; i < t->num_children[nid]; i++) {
        int32_t cid = t->child_node[off + i];
        own_n -= atomic_load_i32(&t->N[cid]);
        own_w += atomic_load_double(&t->W[cid]);
    }
    if (own_n > 0) return own_w / (double)own_n;
    return total_n > 0 ? total_w / (double)total_n : 0.0;
}

/* One parent-perspective Q contract for public queries and root halving.
 * A proven parent loss applies to every child, even when a tablebase solved
 * the parent before its children were probed. Otherwise prefer child proofs
 * over earlier estimates, retaining the accumulated visits and W unchanged. */
static double tree_child_q(const TreeData *t, int32_t parent, int32_t child,
                           int32_t visits, double default_q) {
    if (t->solved[parent] == SOLVED_LOSS) return -1.0;
    if (t->solved[child] != SOLVED_UNKNOWN)
        return -solved_value(t->solved[child]);
    return visits > 0 ? -atomic_load_double(&t->W[child]) / (double)visits : default_q;
}

static int validate_node_id(const TreeData *t, int32_t node_id, const char *name) {
    if (node_id < 0 || node_id >= t->node_count) {
        PyErr_Format(PyExc_ValueError, "%s out of range", name);
        return 0;
    }
    return 1;
}

/* Range-check policy indices only. `n` may be a batch size (batch_process_ply)
 * or a per-node legal count — do not cap at CBOARD_MAX_LEGAL_MOVES here. */
static int validate_policy_index_values(const int32_t *actions, int32_t n) {
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "policy index count must be non-negative");
        return 0;
    }
    for (int32_t i = 0; i < n; i++) {
        if (actions[i] < 0 || actions[i] >= 4672) {
            PyErr_SetString(PyExc_ValueError, "policy index out of range");
            return 0;
        }
    }
    return 1;
}

/* Per-node expand/legal lists: also reject absurd lengths that would overflow
 * the fixed 256-slot legal buffers used by those call sites. */
static int validate_policy_indices(const int32_t *actions, int32_t n) {
    if (n < 0 || n > CBOARD_MAX_LEGAL_MOVES) {
        PyErr_Format(PyExc_ValueError, "legal/action count must be 0..%d", CBOARD_MAX_LEGAL_MOVES);
        return 0;
    }
    return validate_policy_index_values(actions, n);
}

static int validate_node_path(const TreeData *t, const int32_t *path, int32_t n) {
    if (n <= 0 || n > MCTS_MAX_PATH) {
        PyErr_Format(PyExc_ValueError, "node path length must be 1..%d", MCTS_MAX_PATH);
        return 0;
    }
    for (int32_t i = 0; i < n; i++) {
        if (!validate_node_id(t, path[i], "path node id")) return 0;
    }
    return 1;
}


static int tree_init(TreeData *t) {
    memset(t, 0, sizeof(*t));
    t->node_cap = INITIAL_NODE_CAP;
    t->child_cap = INITIAL_CHILD_CAP;
    t->node_count = 0;
    t->child_count = 0;

    t->N = (int32_t *)calloc(t->node_cap, sizeof(int32_t));
    t->W = (double *)calloc(t->node_cap, sizeof(double));
    t->prior = (double *)calloc(t->node_cap, sizeof(double));
    t->expanded = (int8_t *)calloc(t->node_cap, sizeof(int8_t));
    t->parent = (int32_t *)malloc(t->node_cap * sizeof(int32_t));
    t->action_from_parent = (int32_t *)malloc(t->node_cap * sizeof(int32_t));
    t->num_children = (int32_t *)calloc(t->node_cap, sizeof(int32_t));
    t->children_offset = (int32_t *)calloc(t->node_cap, sizeof(int32_t));
    t->virtual_loss = (int32_t *)calloc(t->node_cap, sizeof(int32_t));
    t->solved = (int8_t *)calloc(t->node_cap, sizeof(int8_t));
    t->has_solved_child = (int8_t *)calloc(t->node_cap, sizeof(int8_t));

    t->child_action = (int32_t *)malloc(t->child_cap * sizeof(int32_t));
    t->child_node = (int32_t *)malloc(t->child_cap * sizeof(int32_t));

    t->cb_slot = NULL;
    t->cb_slot_cap = 0;
    t->cb_pool = NULL;
    t->cb_raw = NULL;
    t->cb_pool_count = 0;
    t->cb_pool_cap = 0;
    t->grow_step_max = 0;

    /* Per-node hash + hash table for DAG transposition detection */
    t->node_hash = (uint64_t *)calloc(t->node_cap, sizeof(uint64_t));
    t->ht_cap = 1 << 18;  /* 262144 — sized to comfortably exceed typical
                           * tree node counts (10k-100k) so hash collisions
                           * stay rare. ~1 MB; freed cheaply on tree reset. */
    t->ht_mask = t->ht_cap - 1;
    t->hash_table = (int32_t *)malloc(t->ht_cap * sizeof(int32_t));

    if (!t->N || !t->W || !t->prior || !t->expanded || !t->parent ||
        !t->action_from_parent || !t->num_children || !t->children_offset ||
        !t->virtual_loss || !t->solved || !t->has_solved_child ||
        !t->child_action || !t->child_node || !t->node_hash || !t->hash_table) {
        return -1;
    }
    memset(t->parent, -1, t->node_cap * sizeof(int32_t));
    memset(t->action_from_parent, -1, t->node_cap * sizeof(int32_t));
    memset(t->hash_table, -1, t->ht_cap * sizeof(int32_t));
    if (pthread_mutex_init(&t->tree_lock, NULL) != 0) return -1;
    t->tree_lock_initialized = 1;
    t->puct_cpuct_factor = 0.0;
    t->puct_cpuct_base = 38739.0;
    return 0;
}

/* Effective PUCT exploration constant at parent visit count N (Lc0 classic).
 *   c(N) = init + factor * log((N + base) / base)
 * factor <= 0 → return init unchanged (fixed-c_puct legacy). */
static inline double puct_effective_c(const TreeData *t, double c_puct, double parent_N) {
    double factor = t->puct_cpuct_factor;
    if (factor <= 0.0) {
        return c_puct;
    }
    double base = t->puct_cpuct_base;
    if (base < 1.0) {
        base = 38739.0;
    }
    double n = parent_N > 0.0 ? parent_N : 0.0;
    return c_puct + factor * log((n + base) / base);
}



static void tree_free(TreeData *t) {
    if (t->tree_lock_initialized) pthread_mutex_destroy(&t->tree_lock);
    free(t->N);
    free(t->W);
    free(t->prior);
    free(t->expanded);
    free(t->parent);
    free(t->action_from_parent);
    free(t->num_children);
    free(t->children_offset);
    free(t->virtual_loss);
    free(t->solved);
    free(t->has_solved_child);
    free(t->child_action);
    free(t->child_node);
    free(t->cb_slot);
    free(t->cb_pool);
    free(t->cb_raw);
    free(t->node_hash);
    free(t->hash_table);
    memset(t, 0, sizeof(TreeData));
}


static int tree_grow_nodes(TreeData *t) {
    if (t->node_cap >= TREE_MAX_SLOTS) return -1;
    int64_t want = (int64_t)t->node_cap * 2;
    if (t->grow_step_max > 0 && want - t->node_cap > t->grow_step_max)
        want = (int64_t)t->node_cap + t->grow_step_max;
    if (want > TREE_MAX_SLOTS) want = TREE_MAX_SLOTS;
    int32_t new_cap = (int32_t)want;

    /* Each realloc is committed to the struct only on success so that an
     * OOM mid-growth leaves t->* pointing at the still-valid old buffers
     * (realloc keeps the original allocation live when it returns NULL). */
    #define GROW(field, type) do { \
        type *_p = (type *)realloc(t->field, new_cap * sizeof(type)); \
        if (!_p) return -1; \
        t->field = _p; \
    } while (0)

    GROW(N, int32_t);
    GROW(W, double);
    GROW(prior, double);
    GROW(expanded, int8_t);
    GROW(parent, int32_t);
    GROW(action_from_parent, int32_t);
    GROW(num_children, int32_t);
    GROW(children_offset, int32_t);
    GROW(virtual_loss, int32_t);
    GROW(solved, int8_t);
    GROW(has_solved_child, int8_t);
    GROW(node_hash, uint64_t);

    #undef GROW

    /* Zero-init new region */
    int32_t old_cap = t->node_cap;
    memset(t->N + old_cap, 0, (new_cap - old_cap) * sizeof(int32_t));
    memset(t->W + old_cap, 0, (new_cap - old_cap) * sizeof(double));
    memset(t->prior + old_cap, 0, (new_cap - old_cap) * sizeof(double));
    memset(t->expanded + old_cap, 0, (new_cap - old_cap) * sizeof(int8_t));
    memset(t->parent + old_cap, -1, (new_cap - old_cap) * sizeof(int32_t));
    memset(t->action_from_parent + old_cap, -1, (new_cap - old_cap) * sizeof(int32_t));
    memset(t->num_children + old_cap, 0, (new_cap - old_cap) * sizeof(int32_t));
    memset(t->children_offset + old_cap, 0, (new_cap - old_cap) * sizeof(int32_t));
    memset(t->virtual_loss + old_cap, 0, (new_cap - old_cap) * sizeof(int32_t));
    memset(t->solved + old_cap, 0, (new_cap - old_cap) * sizeof(int8_t));
    memset(t->has_solved_child + old_cap, 0, (new_cap - old_cap) * sizeof(int8_t));
    memset(t->node_hash + old_cap, 0, (new_cap - old_cap) * sizeof(uint64_t));

    t->node_cap = new_cap;
    return 0;
}


/* Transposition-table instrumentation. Process-cumulative and deliberately
 * NOT tree state: `reset_compact` swaps the TreeData wholesale, and a counter
 * that vanished on every reset could not answer "did the guard ever fire?".
 * Read from Python via `tt_stats()`. */
static uint64_t g_tt_probe_hits = 0;     /* probe returned an expanded donor */
static uint64_t g_tt_reuse = 0;          /* donor action + eval context verified, reused */
static uint64_t g_tt_reject = 0;         /* donor child set REJECTED (audit W1 alarm) */
static uint64_t g_tt_context_reject = 0; /* structural hit, different eval/search context */

static inline void tt_stat_bump(uint64_t *counter) {
    __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
}

/* Interior-rule instrumentation, process-cumulative like the counters above.
 * Selection steps below a Gumbel root (tree_gumbel_collect_leaf), re-walks after
 * a flush included, counted by the rule that chose the child:
 *   raw_value_selections -- steps of the Gumbel rule with interior_raw_value on
 *                           (whether or not the node had an unvisited child for
 *                           the network value to complete)
 *   puct_selections      -- steps of the PUCT rule (full_tree off)
 * A frontier pick (every child unvisited: the highest prior, no rule) counts in
 * neither, so a root move's second visit adds nothing and only its third and
 * later visits do. Both stay 0 when their option is off. Read from Python via
 * `interior_stats()`. */
static uint64_t g_interior_raw_value_selections = 0;
static uint64_t g_interior_puct_selections = 0;

static int cmp_int32_asc(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

/* Does the donor node's child action list equal `own` (the recipient leaf's own
 * legal move set)? Order-insensitive: a donor expanded from Python's root path
 * carries ascending indices, a donor expanded in C carries generator order.
 *
 * This is the belt-and-braces half of the audit W1 fix. The transposition key
 * (cboard_transposition_key) is now exact for the legal move set, but a key is
 * a claim and this is the check: any future key deficiency degrades to a
 * missed transposition instead of an illegal move injected into the tree. */
static int tt_donor_actions_match(const TreeData *t, int32_t donor,
                                  const int *own, int n_own) {
    int32_t n_ch = t->num_children[donor];
    if (n_ch != n_own) return 0;
    if (n_ch == 0) return 1;
    if (n_ch > 256) return 0;  /* cannot happen in chess (max 218); refuse anyway */

    const int32_t *donor_actions = t->child_action + t->children_offset[donor];
    int in_order = 1;
    for (int32_t c = 0; c < n_ch; c++) {
        if (donor_actions[c] != (int32_t)own[c]) { in_order = 0; break; }
    }
    if (in_order) return 1;

    int32_t a[256], b[256];
    for (int32_t c = 0; c < n_ch; c++) { a[c] = donor_actions[c]; b[c] = (int32_t)own[c]; }
    qsort(a, (size_t)n_ch, sizeof(int32_t), cmp_int32_asc);
    qsort(b, (size_t)n_ch, sizeof(int32_t), cmp_int32_asc);
    return memcmp(a, b, (size_t)n_ch * sizeof(int32_t)) == 0;
}


/* Is an expanded donor safe to reuse as an EVALUATION, not merely as a
 * structural chess position?
 *
 * cboard_transposition_key() deliberately identifies positions by the state
 * that determines their legal move set. That is the right identity for a
 * structural graph, but it is NOT enough for this Gumbel TT: a hit copies the
 * donor's policy priors and backs up its W/N value without evaluating the
 * recipient. Production's lc0_root_legacy_meta input also depends on the
 * halfmove clock, raw EP metadata, the seven-position history window and
 * repetition context. Search terminal semantics depend on the repetition stack
 * too. Two move orders can therefore share a structural key and legal actions
 * while being different network/search states.
 *
 * Evaluated leaves are already cached as full CBoards. Compare the semantic
 * context the encoder/search reads, in logical history order, before allowing
 * Q/prior reuse. A mismatch is a routine missed transposition: fall through to
 * a real evaluation. Missing donor cache is rejected in the same safe
 * direction. We intentionally do NOT compare CBoard.ply: it is bookkeeping,
 * not an encoder or terminal-search input; requiring it would throw away valid
 * reuse without buying correctness.
 */
static int cboard_context_match(const CBoard *d, const CBoard *own,
                                int root_reuse) {
    if (d->hash_stack_len < 0 || d->hash_stack_len > CBOARD_HASH_STACK_MAX ||
        own->hash_stack_len < 0 || own->hash_stack_len > CBOARD_HASH_STACK_MAX ||
        d->hist_len < 0 || d->hist_len > CBOARD_HISTORY_MAX ||
        own->hist_len < 0 || own->hist_len > CBOARD_HISTORY_MAX ||
        d->hist_head < 0 || d->hist_head >= CBOARD_HISTORY_MAX ||
        own->hist_head < 0 || own->hist_head >= CBOARD_HISTORY_MAX)
        return 0;

    if (memcmp(d->bb, own->bb, sizeof(d->bb)) != 0 ||
        memcmp(d->occ, own->occ, sizeof(d->occ)) != 0 ||
        d->turn != own->turn ||
        d->castling != own->castling ||
        d->ep_square != own->ep_square ||
        d->halfmove_clock != own->halfmove_clock ||
        d->hash != own->hash ||
        d->hist_len != own->hist_len ||
        cboard_fills_history(d) != cboard_fills_history(own))
        return 0;

    int dn = d->hash_stack_len, on = own->hash_stack_len;
    if (root_reuse) {
        /* from_board keeps one pre-zeroing key beyond halfmove_clock, while
         * cboard_push discards it. That position cannot recur after the pawn
         * move/capture, so ignore only this unreachable prefix at root carry.
         * Keep the stricter existing TT identity unchanged. */
        if (dn > d->halfmove_clock) dn = d->halfmove_clock;
        if (on > own->halfmove_clock) on = own->halfmove_clock;
    }
    if (dn != on ||
        (dn > 0 &&
         memcmp(d->hash_stack + d->hash_stack_len - dn,
                own->hash_stack + own->hash_stack_len - on,
                (size_t)dn * sizeof(uint64_t)) != 0))
        return 0;

    /* Ring-buffer storage layout is not semantic. Compare the same recency
     * slots each encoder would read, so equivalent histories may reuse even
     * when their hist_head indices differ. */
    for (int hi = 0; hi < d->hist_len; hi++) {
        int di = (d->hist_head - 1 - hi + CBOARD_HISTORY_MAX) % CBOARD_HISTORY_MAX;
        int oi = (own->hist_head - 1 - hi + CBOARD_HISTORY_MAX) % CBOARD_HISTORY_MAX;
        if (memcmp(d->hist_bb[di], own->hist_bb[oi], sizeof(d->hist_bb[di])) != 0 ||
            memcmp(d->hist_occ[di], own->hist_occ[oi], sizeof(d->hist_occ[di])) != 0 ||
            d->hist_turn[di] != own->hist_turn[oi] ||
            d->hist_castling[di] != own->hist_castling[oi] ||
            d->hist_hash[di] != own->hist_hash[oi] ||
            d->hist_was_rep[di] != own->hist_was_rep[oi])
            return 0;
    }
    return 1;
}

static int tt_donor_context_match(const TreeData *t, int32_t donor,
                                  const CBoard *own) {
    const CBoard *d = tree_cb_lookup(t, donor);
    if (!d) return 0;
    return cboard_context_match(d, own, 0);
}

/* Repetition-root eligibility of a TT donor, read only under
 * REPETITION_DRAW_IN_TREE_TWOFOLD (#1581).
 *
 * Under the in-tree rule a node's W/N are relative to the ROOT it was searched
 * under: a twofold in its subtree is a draw only when the earlier occurrence
 * is at or after that root's ply. cboard_context_match compares board and
 * history, not that boundary. A donor outside this query's root subtree (an
 * old subtree that a fresh root left in place after narrowed support, a
 * renumbered root or a context mismatch, or another board's root) can carry Q
 * counting twofold draws that are pre-root here, which the reuse invalidation
 * never visits. So it may not supply a value.
 *
 * Inside the subtree the boundary already agrees: a carried root only moves
 * down the game, so every search that put visits through the donor had its
 * root at or above `root`, and the reuse invalidation reverted the twofold
 * marks that became pre-root when it moved. (A value a recipient COPIED from a
 * donor before such a move is not reverted; that residual predates this
 * check.) Below one root, equal hash stacks and halfmove clocks also put the
 * root at the same stack offset: a path that crossed an irreversible move
 * cleared the stack, and one that did not keeps the root's material and pawns.
 *
 * Walk the donor's ancestors to `root`. A donor in the subtree lies fewer than
 * MCTS_MAX_PATH plies below it (every path a search builds fits path_buf), so
 * the cap rejects only outsiders. */
static int tt_donor_in_root_subtree(const TreeData *t, int32_t donor,
                                    int32_t root) {
    int32_t nid = donor;
    for (int32_t steps = 0; steps <= MCTS_MAX_PATH; steps++) {
        if (nid == root) return 1;
        if (nid < 0 || nid >= t->node_count) return 0;
        nid = t->parent[nid];
    }
    return 0;
}

/* Newly built/manual roots are unbound until their first Gumbel search.
 * Bound nodes (including an advanced descendant) retain evaluation and solved
 * state, not just replay caches, so replacing their context is unsafe. */
/* strict_ply (#1581, in-tree twofold rule): also require the same absolute
 * ply. cboard_context_match deliberately ignores ply, but the in-tree rule
 * compares each cached descendant's hash-stack plies with the root's ply, so
 * a reused subtree whose numbering moved (e.g. only fullmove_number changed)
 * would suppress real in-tree twofolds or accept pre-root ones. */
static int tree_root_context_match(const TreeData *t, int32_t root,
                                   const CBoard *own, int strict_ply) {
    if (root < 0 || root >= t->node_count) return 0;
    const CBoard *root_cb = tree_cb_lookup(t, root);
    if (root_cb)
        return cboard_context_match(root_cb, own, 1)
            && (!strict_ply || root_cb->ply == own->ply);
    if (t->parent[root] < 0) return 1;  /* new/manual unbound top-level root */

    /* Forced collapse can expand or solve intermediate nodes without caching
     * their board. Such a descendant is still bound to the ancestor's history.
     * Derive that identity instead of treating missing cache as permission to
     * replace evaluated/solved state on an advanced root. */
    int32_t actions[MCTS_MAX_PATH], n = 0, ancestor = root;
    while (ancestor >= 0 && ancestor < t->node_count &&
           !tree_cb_lookup(t, ancestor)) {
        if (n >= MCTS_MAX_PATH || t->action_from_parent[ancestor] < 0) return 0;
        actions[n++] = t->action_from_parent[ancestor];
        ancestor = t->parent[ancestor];
    }
    if (ancestor < 0 || ancestor >= t->node_count) return 0;
    CBoard cb = *tree_cb_lookup(t, ancestor);
    for (int32_t i = n - 1; i >= 0; i--)
        cboard_push_index(&cb, actions[i]);
    return cboard_context_match(&cb, own, 1) && (!strict_ply || cb.ply == own->ply);
}

/* Hash table: probe for existing node with given Zobrist hash. Returns node_id or -1.
 *
 * Thread-safety: acquire-load on hash_table[slot] pairs with release-store
 * in tree_ht_insert so that if we see a nid, node_hash[nid] is also visible. */
static int32_t tree_ht_probe(const TreeData *t, uint64_t hash) {
    int32_t slot = (int32_t)(hash & (uint64_t)t->ht_mask);
    int32_t nid = __atomic_load_n(&t->hash_table[slot], __ATOMIC_ACQUIRE);
    /* Bound by node_count too: a stale slot (e.g. one a compaction failed to
     * remap) must read as a miss, never index past the live arena. */
    if (nid >= 0 && nid < t->node_count && t->node_hash[nid] == hash)
        return nid;
    return -1;
}

/* Hash table: register node_id for given hash. Must be called under
 * tree_lock (guaranteed by tree_ht_insert wrapper below or by direct
 * callers that already hold the lock). Uses release-store on the slot
 * so probers that do an acquire-load see a coherent (slot, node_hash) pair. */
static void tree_ht_insert_locked(TreeData *t, uint64_t hash, int32_t node_id) {
    int32_t slot = (int32_t)(hash & (uint64_t)t->ht_mask);
    int32_t existing = t->hash_table[slot];
    if (existing >= 0 && existing < t->node_count && t->node_hash[existing] == hash)
        return;
    /* Write node_hash BEFORE publishing into the slot — probers that read
     * nid via acquire-load and then check node_hash[nid] must see the
     * correct hash, not a stale one. */
    t->node_hash[node_id] = hash;
    __atomic_store_n(&t->hash_table[slot], node_id, __ATOMIC_RELEASE);
}

static void tree_ht_insert(TreeData *t, uint64_t hash, int32_t node_id) {
    pthread_mutex_lock(&t->tree_lock);
    tree_ht_insert_locked(t, hash, node_id);
    pthread_mutex_unlock(&t->tree_lock);
}


static int tree_grow_children(TreeData *t, int32_t need) {
    /* int64 throughout: an int32 `new_cap *= 2` wrapped to 0 past 2^30 and
     * spun forever holding tree_lock. Child ids are int32, so the pool can
     * never exceed TREE_MAX_SLOTS entries; a request beyond that fails. */
    if (need < 0) return -1;
    int64_t want = (int64_t)t->child_count + (int64_t)need;
    if (want > TREE_MAX_SLOTS) return -1;
    int64_t grown = t->child_cap > 0 ? t->child_cap : INITIAL_CHILD_CAP;
    while (grown < want) grown *= 2;
    if (grown > TREE_MAX_SLOTS) grown = TREE_MAX_SLOTS;
    int32_t new_cap = (int32_t)grown;
    if (new_cap <= t->child_cap) return 0;

    /* Commit each realloc only on success — leaves t->* valid on OOM. */
    int32_t *new_action = (int32_t *)realloc(t->child_action, new_cap * sizeof(int32_t));
    if (!new_action) return -1;
    t->child_action = new_action;
    int32_t *new_node = (int32_t *)realloc(t->child_node, new_cap * sizeof(int32_t));
    if (!new_node) return -1;
    t->child_node = new_node;

    t->child_cap = new_cap;
    return 0;
}


/* Turn the CBoard cache on / make cb_slot cover node ids [0, need). The slot
 * array tracks node_cap (not a doubling of `need`), so its resident size
 * follows the node arena's bounded growth. All-or-nothing: on failure
 * cb_slot/cb_slot_cap remain mutually consistent. */
static int tree_ensure_cb_cache(TreeData *t, int32_t need) {
    if (need <= t->cb_slot_cap) return 0;
    int32_t new_cap = need > t->node_cap ? need : t->node_cap;
    int32_t *new_slot = (int32_t *)realloc(t->cb_slot, (size_t)new_cap * sizeof(int32_t));
    if (!new_slot) return -1;
    memset(new_slot + t->cb_slot_cap, -1,
           (size_t)(new_cap - t->cb_slot_cap) * sizeof(int32_t));
    t->cb_slot = new_slot;
    t->cb_slot_cap = new_cap;
    return 0;
}

/* Store `cb` as node `nid`'s cached board (overwriting any existing entry in
 * place). Returns 0, or -1 on OOM with the cache unchanged — the cache is an
 * optimisation, callers may ignore the failure. */
static int tree_cb_store(TreeData *t, int32_t nid, const CBoard *cb) {
    if (nid < 0) return -1;
    if (nid >= t->cb_slot_cap && tree_ensure_cb_cache(t, nid + 1) < 0) return -1;
    int32_t slot = t->cb_slot[nid];
    if (slot < 0) {
        if (t->cb_pool_count >= t->cb_pool_cap) {
            if (t->cb_pool_cap >= TREE_MAX_SLOTS) return -1;
            int64_t grown = t->cb_pool_cap ? (int64_t)t->cb_pool_cap * 2 : 256;
            if (grown > TREE_MAX_SLOTS) grown = TREE_MAX_SLOTS;
            int32_t new_cap = (int32_t)grown;
            CBoard *np = (CBoard *)realloc(t->cb_pool, (size_t)new_cap * sizeof(CBoard));
            if (!np) return -1;
            t->cb_pool = np;
            double *nr = (double *)realloc(t->cb_raw, (size_t)new_cap * sizeof(double));
            if (!nr) return -1;
            t->cb_raw = nr;
            t->cb_pool_cap = new_cap;
        }
        slot = t->cb_pool_count++;
        t->cb_slot[nid] = slot;
        t->cb_raw[slot] = NAN;
    }
    t->cb_pool[slot] = *cb;
    return 0;
}

/* Add a new node. Returns node id. */
static int32_t tree_add_node(TreeData *t, int32_t parent_id, int32_t action, double prior_val) {
    if (t->node_count >= t->node_cap) {
        if (tree_grow_nodes(t) < 0) return -1;
    }
    int32_t id = t->node_count++;
    __atomic_store_n(&t->N[id], 0, __ATOMIC_RELAXED);
    atomic_store_double(&t->W[id], 0.0);
    /* A reset or failed expansion can reuse an already allocated slot. */
    __atomic_store_n(&t->virtual_loss[id], 0, __ATOMIC_RELAXED);
    t->prior[id] = prior_val;
    t->expanded[id] = 0;
    t->parent[id] = parent_id;
    t->action_from_parent[id] = action;
    t->num_children[id] = 0;
    t->children_offset[id] = 0;
    t->solved[id] = SOLVED_UNKNOWN;
    t->has_solved_child[id] = 0;
    return id;
}


/* Expand a node: add children for each (action, prior) pair.
 * All-or-nothing: if any tree_add_node fails, the node is left unexpanded
 * and any partially-allocated child nodes are rolled back.
 *
 * Thread-safety: holds tree_lock for the critical section (alloc + realloc
 * + children writes). Publishes expanded[node_id] = 1 with release semantics
 * so acquire-loading readers see a fully-populated (children_offset,
 * num_children, child_action, child_node) view. */
static int tree_expand(TreeData *t, int32_t node_id,
                       const int32_t *actions, const double *priors, int32_t n_children) {
    pthread_mutex_lock(&t->tree_lock);
    /* Re-check under the lock: another walker may have already expanded
     * this node between our descent and acquiring the lock. Idempotent. */
    if (__atomic_load_n(&t->expanded[node_id], __ATOMIC_RELAXED)) {
        pthread_mutex_unlock(&t->tree_lock);
        return 0;
    }
    if (n_children <= 0) {
        __atomic_store_n(&t->expanded[node_id], 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&t->tree_lock);
        return 0;
    }

    if (tree_grow_children(t, n_children) < 0) {
        pthread_mutex_unlock(&t->tree_lock);
        return -1;
    }

    int32_t offset = t->child_count;
    int32_t saved_node_count = t->node_count;

    for (int32_t i = 0; i < n_children; i++) {
        int32_t child_id = tree_add_node(t, node_id, actions[i], priors[i]);
        if (child_id < 0) {
            t->node_count = saved_node_count;
            pthread_mutex_unlock(&t->tree_lock);
            return -1;
        }
        t->child_action[offset + i] = actions[i];
        t->child_node[offset + i] = child_id;
    }

    t->children_offset[node_id] = offset;
    t->num_children[node_id] = n_children;
    t->child_count += n_children;
    /* Release publishes the whole children payload to acquire-loaders. */
    __atomic_store_n(&t->expanded[node_id], 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&t->tree_lock);
    return 0;
}


/* ================================================================
 * PUCT select child (hottest path)
 * ================================================================ */

/* Select best child of `node_id` using PUCT formula with FPU.
 * Returns index into children pool (children_offset[node_id] + best_slot).
 *
 * When vloss_weight > 0, in-flight walkers are treated as visits with a
 * losing Q from the child's own side-to-move frame: effective N = N + vl
 * and effective W = W + vl (so -W/N swings toward +loss). This matches
 * what tree_gumbel_select_child does for Gumbel descent. */
static int32_t tree_select_child(const TreeData *t, int32_t node_id,
                                  double c_puct, double fpu_reduction,
                                  int vloss_weight, int vloss_mode) {
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];

    /* Solved-aware fast paths (only entered when at least one child has been
     * proven). The common case — no propagated proofs in this subtree —
     * skips the pre-pass + the per-child solved checks in the main loop.
     *
     *   - any child with solved==SOLVED_LOSS (from child's STM) means parent
     *     has a move to a losing-for-opponent position → take it. Pick the
     *     highest-prior such child so the soft policy target stays sensible.
     *   - children with solved==SOLVED_WIN are losing for parent; exclude
     *     them from candidate set. If *every* child is SOLVED_WIN, parent is
     *     also already LOSS — fall through and pick any (we still need a
     *     visit to keep N stats coherent on the path).
     * SOLVED_DRAW children stay in the candidate pool with their normal
     * scores; the W/N average converges to 0 anyway. */
    int32_t any_unsolved_or_draw = 1;  /* default for the no-solved-child fast path */
    if (t->has_solved_child[node_id]) {
        int32_t winning_slot = -1;
        double  winning_prior = -1.0;
        any_unsolved_or_draw = 0;
        for (int32_t i = 0; i < n_ch; i++) {
            int8_t cs = t->solved[t->child_node[off + i]];
            if (cs == SOLVED_LOSS) {
                double pr = t->prior[t->child_node[off + i]];
                if (pr > winning_prior) { winning_prior = pr; winning_slot = i; }
            } else if (cs != SOLVED_WIN) {
                any_unsolved_or_draw = 1;
            }
        }
        if (winning_slot >= 0) return winning_slot;
    }

    int32_t parent_vl = (vloss_weight > 0) ? t->virtual_loss[node_id] : 0;
    double parent_N;
    double parent_W;
    double parent_Q;
    if (vloss_weight > 0 && vloss_mode == VLOSS_MODE_VIRTUAL_MEAN) {
        int32_t child_pending = 0;
        for (int32_t i = 0; i < n_ch; i++) {
            child_pending += t->virtual_loss[t->child_node[off + i]];
        }
        int32_t parent_visits = atomic_load_i32(&t->N[node_id]);
        /* For an internal node, each pending descent below it is already
         * included in parent_vl and again in exactly one child counter. At
         * the search root, however, apply_vloss_path deliberately skips the
         * root, so only child_pending is visible. Use the maximum as an
         * approximate reconciliation of these independently sampled counts,
         * not an exact union. For example, a removal on [R,P,A] paused after
         * decrementing P interleaved with an addition on [R,P,B] paused after
         * incrementing P can expose P=1 and child sum=1 while two partially
         * installed reservations overlap. */
        int32_t pending = parent_vl > child_pending ? parent_vl : child_pending;
        parent_N = (double)(parent_visits + vloss_weight * pending);
        parent_W = atomic_load_double(&t->W[node_id]);
        parent_Q = (parent_visits > 0) ? (parent_W / (double)parent_visits) : 0.0;
    } else {
        parent_N = (double)(atomic_load_i32(&t->N[node_id]) + vloss_weight * parent_vl);
        parent_W = atomic_load_double(&t->W[node_id]) + (double)(vloss_weight * parent_vl);
        parent_Q = (parent_N > 0) ? (parent_W / parent_N) : 0.0;
    }
    double c_eff = puct_effective_c(t, c_puct, parent_N);
    double c_sqrt_n = c_eff * sqrt(parent_N > 1.0 ? parent_N : 1.0);

    /* Single pass: track best visited score, best unvisited prior, and
     * visited_policy for FPU. All unvisited children share fpu_value, so
     * argmax among them collapses to argmax by prior — compare the two
     * winners after the loop. Child W is in the child's side-to-move frame;
     * negate for the parent-frame score. */
    double visited_policy = 0.0;
    int32_t best_visited_slot = -1;
    double best_visited_score = -1e30;
    int32_t best_unvisited_slot = -1;
    double best_unvisited_prior = -1.0;

    /* Hoist the solved-aware-loop branch so the common case (no solved
     * children) skips both per-child solved[] loads. */
    int32_t check_solved = t->has_solved_child[node_id];
    for (int32_t i = 0; i < n_ch; i++) {
        int32_t cid = t->child_node[off + i];
        int8_t cs = check_solved ? t->solved[cid] : SOLVED_UNKNOWN;
        /* Skip SOLVED_WIN children unless every child is solved-losing for
         * parent (in which case any_unsolved_or_draw is 0 and we let them
         * back in — we still need to visit something). */
        if (any_unsolved_or_draw && cs == SOLVED_WIN) continue;
        int32_t vl = (vloss_weight > 0) ? t->virtual_loss[cid] : 0;
        double n;
        double w;
        if (vloss_weight > 0 && vloss_mode == VLOSS_MODE_VIRTUAL_MEAN) {
            double pending = (double)(vloss_weight * vl);
            int32_t child_visits = atomic_load_i32(&t->N[cid]);
            double child_w = atomic_load_double(&t->W[cid]);
            n = (double)child_visits + pending;
            if (pending > 0.0) {
                double child_ref = (child_visits > 0)
                    ? (child_w / (double)child_visits)
                    : -parent_Q;
                w = child_w + pending * child_ref;
            } else {
                w = child_w;
            }
        } else {
            n = (double)(atomic_load_i32(&t->N[cid]) + vloss_weight * vl);
            w = atomic_load_double(&t->W[cid]) + (double)(vloss_weight * vl);
        }
        double prior = t->prior[cid];
        if (n > 0.0) {
            visited_policy += prior;
            /* For SOLVED_DRAW children, override Q to exact 0 — accumulated
             * W might disagree slightly from one or two NN-eval visits before
             * the leaf was proven, but the proven value is what selection
             * should use. */
            double q_parent = (cs == SOLVED_DRAW) ? 0.0 : (-w / n);
            double score = q_parent + c_sqrt_n * prior / (1.0 + n);
            if (score > best_visited_score) {
                best_visited_score = score;
                best_visited_slot = i;
            }
        } else if (prior > best_unvisited_prior) {
            best_unvisited_prior = prior;
            best_unvisited_slot = i;
        }
    }

    if (best_unvisited_slot < 0) return best_visited_slot >= 0 ? best_visited_slot : 0;
    if (best_visited_slot  < 0) return best_unvisited_slot;

    double fpu_value = parent_Q - fpu_reduction * sqrt(visited_policy);
    double best_unvisited_score = fpu_value + c_sqrt_n * best_unvisited_prior;
    return (best_unvisited_score > best_visited_score) ? best_unvisited_slot : best_visited_slot;
}


/* Select leaf from root, following PUCT. Writes path of node ids into `path`.
 * Returns path length. path[0] = root, path[len-1] = leaf.
 *
 * vloss_weight=0 keeps descent bit-identical to the pre-walker code path. */
static int32_t tree_select_leaf(const TreeData *t, int32_t root_id,
                                 double c_puct, double fpu_at_root, double fpu_reduction,
                                 int vloss_weight, int vloss_mode,
                                 int32_t *path, int32_t max_path) {
    int32_t node = root_id;
    int32_t depth = 0;
    path[depth++] = node;

    double fpu = fpu_at_root;
    /* Acquire-load pairs with release-store in tree_expand: when we see
     * expanded==1, the full children_offset/num_children/child_node view
     * is visible. */
    while (__atomic_load_n(&t->expanded[node], __ATOMIC_ACQUIRE) && t->num_children[node] > 0) {
        if (depth >= max_path) break;
        int32_t slot = tree_select_child(t, node, c_puct, fpu, vloss_weight, vloss_mode);
        int32_t off = t->children_offset[node];
        node = t->child_node[off + slot];
        path[depth++] = node;
        fpu = fpu_reduction;
    }
    return depth;
}


/* solved_flip, cboard_terminal_solved_status and cboard_search_terminal moved
 * to _search_terminal.h — the resolver needs them and one definition beats two.
 */


/* Resolve `node`'s solved status from its expanded children, returning the
 * new status (SOLVED_UNKNOWN if not yet provable). Caller must hold tree_lock
 * — children_offset/num_children/solved[] are read across multiple slots and
 * we don't want concurrent expand/mark to race with this scan. */
static int8_t tree_resolve_from_children(const TreeData *t, int32_t node) {
    if (!__atomic_load_n(&t->expanded[node], __ATOMIC_ACQUIRE)) return SOLVED_UNKNOWN;
    int32_t nc = t->num_children[node];
    if (nc <= 0) return SOLVED_UNKNOWN;
    int32_t off = t->children_offset[node];
    int has_draw = 0;
    int all_solved = 1;
    for (int32_t j = 0; j < nc; j++) {
        int32_t cid = t->child_node[off + j];
        int8_t cs = t->solved[cid];
        int8_t cs_parent = solved_flip(cs);  /* what this child means for parent */
        if (cs_parent == SOLVED_WIN) return SOLVED_WIN;  /* one good move suffices */
        if (cs_parent == SOLVED_DRAW) has_draw = 1;
        else if (cs_parent != SOLVED_LOSS) all_solved = 0;  /* an unknown child blocks resolution */
    }
    if (!all_solved) return SOLVED_UNKNOWN;
    return has_draw ? SOLVED_DRAW : SOLVED_LOSS;
}


/* Forward decl: defined below, after tree_resolve_from_children. */
static void tree_mark_solved_and_propagate(TreeData *t,
                                           const int32_t *path,
                                           int32_t path_len,
                                           int8_t leaf_status);


/* Lock-free lookup of a child by action. Returns child node id, or -1 if
 * not present. Caller must have observed expanded[node_id]==1 with acquire
 * semantics so children_offset/num_children/child_action[] are coherent. */
static int32_t tree_find_child_action(const TreeData *t, int32_t node_id, int32_t action) {
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];
    for (int32_t i = 0; i < n_ch; i++) {
        if (t->child_action[off + i] == action)
            return t->child_node[off + i];
    }
    return -1;
}


/* Forced-move chain collapse. When the current leaf has exactly one legal
 * move, expand it as a single-child node (prior=1.0), descend, and repeat
 * until branching, terminal, or depth_cap. Saves NN evals on perpetual-check
 * sequences, forced recaptures, etc. — positions where the policy would
 * collapse to one-hot anyway.
 *
 * In/out parameters (all updated when chain collapses):
 *   *leaf_id  — current leaf node id, advanced to chain end
 *   *cb       — board state, advanced to chain end (cboard_push_index'd)
 *   path_buf  — descent path, with new node ids appended
 *   *path_len — length of path_buf
 *
 * Returns:
 *    1 — chain ended at a terminal; leaf was marked solved + propagated.
 *        Caller must NOT queue this leaf for NN eval; should treat it like
 *        any other terminal-leaf detection (backprop the terminal value).
 *    0 — chain did not terminate. leaf_id/cb may have advanced 0+ plies;
 *        caller should proceed with NN eval / transposition check at the
 *        possibly-new leaf.
 *
 * Thread-safety: tree_expand internally takes tree_lock for each forced ply.
 * That's the only shared-state mutation. cb is caller-local.
 *
 * legal_out (optional, 256 ints): on a 0 return, *n_legal_out is the count of
 * cboard_legal_move_indices(cb, legal_out, unsorted) for the FINAL *cb -- the
 * list this function already generated -- or -1 when it has none for that
 * board (the depth cap ended the walk right after a push). The caller reuses
 * it instead of generating the same list again for the transposition probe
 * and the leaf's legal moves. */
/* Forced-chain depth cap of the Gumbel leaf walk (gss_prepare_batch).
 * Production is 16 and nothing in production changes it: the only writer is
 * the test hook set_forced_collapse_cap, which lowers it so a test can make
 * the walk stop right after a push (the case where try_forced_collapse has
 * no legal list for the final board). */
static int g_forced_collapse_cap = 16;

static int try_forced_collapse(TreeData *t,
                                int32_t *leaf_id, CBoard *cb,
                                int32_t *path_buf, int32_t *path_len,
                                int depth_cap, int rep_rule, int root_ply,
                                int *legal_out, int *n_legal_out) {
    int legal_local[256];
    int *legal_buf = legal_out ? legal_out : legal_local;
    if (n_legal_out) *n_legal_out = -1;
    for (int d = 0; d < depth_cap; d++) {
        int n = cboard_legal_move_indices(cb, legal_buf, /*sorted=*/0);
        /* Every return below until the push leaves *cb as the board the list
         * was generated for. */
        if (n_legal_out) *n_legal_out = n;
        if (n != 1) return 0;
        if (*path_len >= MCTS_MAX_PATH) return 0;
        int32_t action = (int32_t)legal_buf[0];

        int32_t cur = *leaf_id;
        if (!__atomic_load_n(&t->expanded[cur], __ATOMIC_ACQUIRE)) {
            double prior_one = 1.0;
            if (tree_expand(t, cur, &action, &prior_one, 1) < 0) return 0;
        }
        int32_t child_id = tree_find_child_action(t, cur, action);
        if (child_id < 0) return 0;  /* expand-then-not-found = race; bail */

        if (n_legal_out) *n_legal_out = -1;  /* *cb moves on: the list is stale */
        cboard_push_index(cb, action);
        path_buf[(*path_len)++] = child_id;
        *leaf_id = child_id;

        double tq;
        int8_t ts;
        if (cboard_search_terminal_rule(cb, rep_rule, root_ply, &tq, &ts)) {
            tree_mark_solved_and_propagate(t, path_buf, *path_len, ts);
            return 1;
        }
    }
    return 0;
}


/* Mark a leaf (or freshly evaluated node) with a solved status, then walk
 * upward and resolve as many ancestors as possible. Stops at the first
 * ancestor that doesn't yet resolve.
 *
 * Holds tree_lock for the scan + writes — keeps the child-array view
 * coherent against concurrent expansion (phase 4 walker pool, phase 2
 * brute-force worker). The hot backprop path is short (a few writes per
 * ancestor); contention with NN-eval-driven walkers is bounded by tree
 * branching factor.
 *
 * `path` is the descent path from root → leaf (same array passed to
 * tree_backprop). leaf_status is the status to write at path[path_len-1]. */
static void tree_mark_solved_and_propagate(TreeData *t,
                                           const int32_t *path,
                                           int32_t path_len,
                                           int8_t leaf_status) {
    if (path_len <= 0 || leaf_status == SOLVED_UNKNOWN) return;
    pthread_mutex_lock(&t->tree_lock);

    int32_t leaf = path[path_len - 1];
    /* If already solved, nothing to do — solved status is monotonic
     * (UNKNOWN → terminal once and stays). */
    if (t->solved[leaf] != SOLVED_UNKNOWN) {
        pthread_mutex_unlock(&t->tree_lock);
        return;
    }
    t->solved[leaf] = leaf_status;
    /* Notify the leaf's parent that it now has a solved child — lets the
     * selection hot path skip the solved-aware pre-pass when this flag is 0. */
    if (path_len >= 2) t->has_solved_child[path[path_len - 2]] = 1;

    /* Walk up. At each ancestor, try to resolve from its children. Stop on
     * the first one that's still UNKNOWN — anything above it can't resolve
     * either. */
    for (int32_t i = path_len - 2; i >= 0; i--) {
        int32_t nid = path[i];
        if (t->solved[nid] != SOLVED_UNKNOWN) break;  /* already resolved earlier */
        int8_t resolved = tree_resolve_from_children(t, nid);
        if (resolved == SOLVED_UNKNOWN) break;
        t->solved[nid] = resolved;
        /* Newly-resolved ancestor → its own parent now has a solved child. */
        if (i >= 1) t->has_solved_child[path[i - 1]] = 1;
    }

    pthread_mutex_unlock(&t->tree_lock);
}


/* Atomic W[nid] += v. There is no __atomic_fetch_add for doubles, so CAS
 * the 8-byte bit pattern (weak CAS in a retry loop, RELAXED like the N[]
 * increment — only the eventual sum must be exact, not its ordering).
 * memcpy punning between double and uint64_t keeps the value conversion
 * strict-aliasing clean; compilers lower it to plain register moves. */
static inline void atomic_add_double(double *addr, double v) {
    uint64_t expected = __atomic_load_n((uint64_t *)addr, __ATOMIC_RELAXED);
    for (;;) {
        double cur;
        memcpy(&cur, &expected, sizeof cur);
        double next = cur + v;
        uint64_t desired;
        memcpy(&desired, &next, sizeof desired);
        if (__atomic_compare_exchange_n((uint64_t *)addr, &expected, desired,
                                        /*weak=*/1, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED))
            return;
        /* CAS failure reloads `expected` with the current bits; retry. */
    }
}

/* Backprop value up the path. Value is from leaf's side-to-move perspective.
 * Alternates sign at each level.
 *
 * Thread-safety: N is atomically incremented (RELAXED is fine — we don't
 * need to order backprop against any particular external event). W uses an
 * atomic CAS add: the old plain += silently lost updates when concurrent
 * backprops collided on a hot node, biasing its Q toward 0 — tolerable at
 * ~2 walkers, not at 8 pool workers x 512-leaf batches (multi-GPU pucv).
 * Concurrent READERS of W stay lock-free and can see one-add-stale Q,
 * which the lc0/KataGo concurrency model tolerates. */
static void tree_backprop(TreeData *t, const int32_t *path, int32_t path_len, double value) {
    double v = value;
    for (int32_t i = path_len - 1; i >= 0; i--) {
        int32_t nid = path[i];
        __atomic_fetch_add(&t->N[nid], 1, __ATOMIC_RELAXED);
        atomic_add_double(&t->W[nid], v);
        v = -v;
    }
}


/* Apply one unit of virtual loss to every non-root node on `path`.
 * Walkers call this right after descending to a leaf and before requesting
 * GPU eval; the increment keeps other walkers off the same subtree until
 * the real eval result arrives. Root is skipped — all walkers share it.
 *
 * Uses __atomic_fetch_add so concurrent walkers on different paths don't
 * lose updates when they touch a shared interior node. */
static void tree_apply_vloss_path(TreeData *t, const int32_t *path, int32_t path_len) {
    for (int32_t i = 1; i < path_len; i++) {
        __atomic_fetch_add(&t->virtual_loss[path[i]], 1, __ATOMIC_RELAXED);
    }
}


/* Remove one unit of virtual loss from every non-root node on `path`. Paired
 * with tree_apply_vloss_path — called just before the real backprop, so the
 * net visit count on the path ends at (+1) not (0). Floors at zero so a
 * miscounted decrement can't flip the field negative. */
static void tree_remove_vloss_path(TreeData *t, const int32_t *path, int32_t path_len) {
    for (int32_t i = 1; i < path_len; i++) {
        int32_t prev = __atomic_fetch_sub(&t->virtual_loss[path[i]], 1, __ATOMIC_RELAXED);
        if (prev <= 0) {
            __atomic_store_n(&t->virtual_loss[path[i]], 0, __ATOMIC_RELAXED);
        }
    }
}


/* Get action path from root to node (for replaying moves on a chess.Board).
 * Writes actions into `out` in order from root→node. Returns path length. */
static int32_t tree_action_path(const TreeData *t, int32_t node_id,
                                 int32_t *out, int32_t max_len) {
    /* First, trace back to root to find path length */
    int32_t len = 0;
    int32_t cur = node_id;
    while (t->parent[cur] >= 0) {
        len++;
        cur = t->parent[cur];
    }
    if (len > max_len) return -1;

    /* Write in reverse */
    cur = node_id;
    for (int32_t i = len - 1; i >= 0; i--) {
        out[i] = t->action_from_parent[cur];
        cur = t->parent[cur];
    }
    return len;
}


/* ================================================================
 * Python wrapper: MCTSTree
 * ================================================================ */

/* Stored state for prepare_and_store / finish_stored workflow.
 * Keeps intermediate data in C memory to avoid expensive Python object creation. */
typedef struct {
    int32_t n_leaves;
    int32_t n_terminals;
    int32_t cap;          /* allocated capacity for per-leaf arrays */

    int32_t *leaf_ids;
    uint64_t *hashes;
    CBoard  *leaf_cboards;   /* saved CBoards for deferred parallel encoding */

    /* Legal moves per leaf: flat buffer + per-leaf offset/count */
    int32_t *legal_flat;
    int32_t *legal_offset;
    int32_t *legal_count;
    int32_t  legal_flat_used;
    int32_t  legal_flat_cap;

    /* Node paths per leaf: flat buffer + per-leaf offset/count */
    int32_t *path_flat;
    int32_t *path_offset;
    int32_t *path_count;
    int32_t  path_flat_used;
    int32_t  path_flat_cap;

    /* Terminal backprop info */
    int32_t *term_path_flat;
    int32_t *term_path_offset;
    int32_t *term_path_count;
    double  *term_values;
    int8_t  *term_solved;        /* SOLVED_* status for each terminal; SOLVED_UNKNOWN
                                  * means "no proven status, just a fallback value (e.g.
                                  * root-Q for buffer-full / depth-1 root cases)". */
    int32_t  term_path_flat_used;
    int32_t  term_path_flat_cap;
    int32_t  term_cap;

    /* Cross-ply leaf cache (GumbelSimState.lec). ROWS are the encode-buffer /
     * evaluator-output rows, LEAVES the search leaves above. With the cache off
     * every leaf is its own row and none of the fields below is read or
     * allocated. With it on, a leaf the cache answers keeps its place in the
     * batch (path, virtual loss, backup order) but gets no row, so only the
     * other leaves are sent to the network. Allocated lazily (lec_stored_ensure). */
    int32_t  n_rows;
    int32_t  row_legal_used;    /* compact legal-policy length over the rows */
    int32_t  lec_cap;           /* allocated length of the per-leaf/row arrays */
    int32_t *row_of;            /* [lec_cap] leaf -> row; -1 = answered by the cache */
    int32_t *leaf_of_row;       /* [lec_cap] row -> leaf */
    int32_t *row_legal_offset;  /* [lec_cap] row -> offset into the compact policy */
    int8_t  *lec_state;         /* [lec_cap] LEC_LEAF_* */
    uint64_t *lec_key;          /* [lec_cap * 4] fingerprint, digest (2), legal hash */
    float   *hit_wdl;           /* [lec_cap * 3] cached WDL logits of a hit */
    float   *hit_logits;        /* [hit_logits_cap] cached legal logits, parallel to legal_flat */
    int32_t  hit_logits_cap;
} StoredPrepState;

/* Scoring / selection tunables shared across the improved-policy descent. */
typedef struct {
    double c_scale;
    double c_visit;
    double c_puct;
    double fpu_reduction;
    /* Exponent on max_visit in the value-transform scale:
     *   q_scale = c_scale * (c_visit + max_visit^q_visit_exp)
     * 1.0 = the standard linear Gumbel form (default, bit-identical). <1 makes
     * the search-Q trust grow SUBLINEARLY with depth, so the optimal c_scale is
     * less sim-count-dependent (the linear form over-trusts Q at high sims). */
    double q_visit_exp;
    /* When 1, the per-node DESCENT value-transform scales by the ROOT's max
     * child-visit (a global/search-size quantity) instead of the local node's
     * max_visit, so q_scale is uniform across the tree (set by search depth, not
     * local visit count). Removes the low-visit-node floor inflation that breaks
     * sim-invariance when c_scale is raised under sublinear q_visit_exp. 0 =
     * legacy per-node-local behavior (default). Root scoring is unaffected. */
    int q_global_scale;
    /* Root-halving c_visit override. The value-transform floor (c_scale*c_visit)
     * at the ROOT sequential-halving site (gss_score_and_halve) only — descent
     * keeps the plain c_visit. The root and descent want DIFFERENT floors: the
     * root needs a large floor so low-sim / early-round candidate selection
     * trusts the value head (one c_visit_root fits every sim count's root
     * q_scale), while descent wants a small floor so deep subtrees aren't
     * over-trusted. >= 0 sets the root floor; < 0 (default) = use c_visit at
     * both sites (legacy, bit-identical). */
    double c_visit_root;
    /* Decoupled (additive) value-transform floor. When >= 0:
     *   q_scale = q_visit_floor + c_scale * max_visit^q_visit_exp
     * instead of the legacy   c_scale * (c_visit + max_visit^q_visit_exp),
     * whose floor (c_scale*c_visit) scales WITH c_scale. Decoupling lets us
     * raise c_scale (to enable sublinear q_visit_exp) without inflating the
     * early-round / low-visit floor that over-trusts noisy Q. < 0 = legacy
     * coupled-floor behavior (default). */
    double q_visit_floor;
    /* Root-halving-ONLY value-transform overrides. The root and descent want
     * DIFFERENT transforms: the high-sim plateau is a ROOT over-trust problem
     * (root q_scale grows linearly with max_visit), but the good mid-sim regret
     * depends on a TINY LINEAR descent q_scale. A single shared exponent can't
     * be log at the root and linear at the descent, so the root reads these:
     *   c_scale_root   — root's c_scale (log needs ~7 vs descent-linear ~0.025)
     *   q_visit_exp_root — root's exponent (<0 = log slow-growth; the descent
     *                      keeps q_visit_exp). Fall back to c_scale/q_visit_exp
     *                      when unset, so legacy callers stay bit-identical. */
    double c_scale_root;
    double q_visit_exp_root;
    /* Floor on the completed-Q spread (max_q - min_q) that the min-max rescale
     * divides by, at BOTH sites (root halving and descent). 1e-8 (default) is
     * the legacy epsilon: any spread, however tiny, is stretched to [0, 1], so
     * in a decided position (every Q within rounding of +-1) a 1e-6 difference
     * gets the full value-transform authority (#1582). A larger floor F leaves
     * spreads below F proportionally compressed instead. */
    double q_spread_floor;
    /* Which value the descent uses as the node's own when it completes the Q of
     * unvisited children. 0 (default, bit-identical) = the running mean W/N,
     * which already contains the visited children's Q. 1 = the network value of
     * the node (tree_raw_value), as in mctx's qtransform_completed_by_mix_value.
     * The root halving always uses the network value (gss_score_candidates). */
    int interior_raw_value;
    int full_tree;
    /* Virtual-loss weight: when >0, in-flight walkers along a node's path
     * are treated as visits with a penalty (N += vl, W += vl per unit). Keeps
     * concurrent walkers from collapsing onto the same PUCT-best leaf. At 0
     * descent is bit-identical to the pre-vloss implementation. */
    int vloss_weight;
    /* How an in-flight walker is VALUED (the count is the same either way):
     * VLOSS_MODE_LEGACY scores it as a loss (parallel-PUCT pessimism),
     * VLOSS_MODE_VIRTUAL_MEAN at the child's existing mean (no value bias).
     * See tree_gumbel_select_child. 0 = LEGACY keeps every caller
     * bit-identical to the pre-mode implementation. */
    int vloss_mode;
} GumbelSelectParams;

/* Forward declarations for functions used by GumbelSimState helpers */
static int stored_ensure_cap(StoredPrepState *s, int32_t leaf_cap, int32_t term_cap);
static int stored_ensure_legal_flat(StoredPrepState *s, int32_t need);
static int stored_ensure_path_flat(StoredPrepState *s, int32_t need);
static int stored_ensure_term_path_flat(StoredPrepState *s, int32_t need);
/* Returns the appended leaf index on success, -1 on OOM (state left unchanged). */
static inline int32_t stored_append_leaf(StoredPrepState *s, TreeData *t,
                                         const CBoard *cb, int32_t leaf_id,
                                         const int32_t *path_buf, int32_t path_len,
                                         int cache_ok,
                                         const int *legal, int n_legal);
static int32_t tree_gumbel_collect_leaf(const TreeData *t, int32_t root_id,
    int32_t forced_action, const GumbelSelectParams *sel,
    int32_t *path_buf, int32_t path_cap, uint64_t *interior_counts);
static void cboard_encode_planes_into(const CBoard *b, float * restrict out, int n_extra);
static void cboard_encode_planes_lc0_root_into(const CBoard *b, float * restrict out, int n_extra);
static void cboard_encode_planes_lc0_root_legacy_meta_into(const CBoard *b, float * restrict out, int n_extra);
/* Shared float32 mode dispatch: PUCT and Gumbel must encode the same leaf. */
static void cboard_encode_history_planes_into(const CBoard *b,
    float * restrict out, int n_extra, int input_history_mode) {
    if (input_history_mode == 2)
        cboard_encode_planes_lc0_root_legacy_meta_into(b, out, n_extra);
    else if (input_history_mode)
        cboard_encode_planes_lc0_root_into(b, out, n_extra);
    else
        cboard_encode_planes_into(b, out, n_extra);
}
static void cboard_encode_planes_bf16_into(const CBoard *b, uint16_t * restrict out, int n_extra);
static void cboard_encode_planes_lc0_root_bf16_into(const CBoard *b, uint16_t * restrict out, int n_extra);
static void cboard_encode_planes_lc0_root_legacy_meta_bf16_into(const CBoard *b, uint16_t * restrict out, int n_extra);

/* The form of a search's leaf rows, read off its encode buffer. */
enum { ENC_ROW_F32 = 0, ENC_ROW_BF16 = 1, ENC_ROW_PACKED = 2 };

static inline size_t enc_row_bytes(int form, int n_extra) {
    if (form == ENC_ROW_PACKED) return PACKED_ROW_WORDS * sizeof(uint64_t);
    return (size_t)(112 + n_extra) * 64 * (form == ENC_ROW_BF16 ? sizeof(uint16_t) : sizeof(float));
}

/* One leaf into its row, every byte of it. The packed form exists for history mode 2 only (start_gumbel_sims refuses
 * the others). */
static inline void enc_row_into(const CBoard *b, void *row, int form, int n_extra, int input_history_mode) {
    if (form == ENC_ROW_PACKED)
        cboard_encode_packed_row(b, (uint64_t *)row);
    else if (form == ENC_ROW_F32)
        cboard_encode_history_planes_into(b, (float *)row, n_extra, input_history_mode);
    else if (input_history_mode == 2)
        cboard_encode_planes_lc0_root_legacy_meta_bf16_into(b, (uint16_t *)row, n_extra);
    else if (input_history_mode)
        cboard_encode_planes_lc0_root_bf16_into(b, (uint16_t *)row, n_extra);
    else
        cboard_encode_planes_bf16_into(b, (uint16_t *)row, n_extra);
}

/* Coerce + validate an optional (>=N, 5, 64, 64) uint8 relations buffer.
 * Returns 1 on success (out_arr/out_data set; NULL when obj is None),
 * 0 on error with a Python exception set. */
static int parse_relations_buffer(
    PyObject *obj, int n_rows,
    PyArrayObject **out_arr, uint8_t **out_data
) {
    *out_arr = NULL;
    *out_data = NULL;
    if (obj == NULL || obj == Py_None) return 1;
    PyArrayObject *arr = require_output_array(obj, NPY_UINT8, 4);
    if (!arr) return 0;
    if (PyArray_DIM(arr, 0) < n_rows ||
        PyArray_DIM(arr, 1) != FEAT_RELATION_COUNT ||
        PyArray_DIM(arr, 2) != 64 || PyArray_DIM(arr, 3) != 64) {
        Py_DECREF(arr);
        PyErr_SetString(PyExc_ValueError,
            "relations buffer must be (>=N, 5, 64, 64) uint8");
        return 0;
    }
    *out_arr = arr;
    *out_data = (uint8_t *)PyArray_DATA(arr);
    return 1;
}

#define REL_ROW_BYTES ((size_t)FEAT_RELATION_COUNT * 4096)

static void softmax_inplace(double *arr, int n);

/* Store a CBoard into the tree's per-node cache slot, growing if needed. */
static inline void tree_cb_cache_put(TreeData *t, int32_t leaf_id, const CBoard *cb) {
    (void)tree_cb_store(t, leaf_id, cb);
}

/* Append a terminal leaf (path + value) to StoredPrepState.
 * Returns 0 on success, -1 on OOM (state left unchanged). The ensure_*
 * fast path (needed <= cap) is branchless and compiles away; the -1
 * branch only fires when realloc actually runs and fails, so this adds
 * no measurable hot-path cost. */
static inline int stored_append_terminal(StoredPrepState *s,
                                         const int32_t *path_buf, int32_t path_len,
                                         double value, int8_t solved_status) {
    if (stored_ensure_term_path_flat(s, s->term_path_flat_used + path_len) < 0) return -1;
    int32_t ti = s->n_terminals;
    s->term_path_offset[ti] = s->term_path_flat_used;
    s->term_path_count[ti] = path_len;
    memcpy(s->term_path_flat + s->term_path_flat_used, path_buf, path_len * sizeof(int32_t));
    s->term_path_flat_used += path_len;
    s->term_values[ti] = value;
    s->term_solved[ti] = solved_status;
    s->n_terminals++;
    return 0;
}

/* ---- Gumbel simulation state machine ------------------------------------ */
#define GSS_POLICY_SIZE 4672
/* Maximum candidates per root per halving round (Gumbel sim). Defined by the
 * score_buf[64] in gss_score_and_halve; raise both if the Gumbel sampler
 * ever needs wider candidate sets. */
#define GSS_MAX_CANDS 64
/* Target leaves per GPU eval batch. Production GPU pipelines run best at
 * 1024-2048 per flush; CPU/TinyNet paths would prefer 256-512. */
#define GSS_GPU_BATCH 1024

/* ---- Cross-ply leaf evaluation cache (LeafEvalCache) ---------------------
 *
 * Some of the leaves a self-play search evaluates have exactly the encoded
 * input of a leaf evaluated one or two plies earlier (the previous search
 * looked at the same continuations); how many depends on the search shape
 * (docs/simple_rl_loop.md). This cache keeps the network's answer for such
 * leaves so the next search does not send them again.
 *
 * WHAT A HIT DOES. Nothing different to the search: the leaf stays in its batch
 * (same path, same virtual loss, backed up in the same order by the same finish
 * code) and only loses its row, so the evaluator is handed the other leaves.
 * A batch whose every leaf hits is backed up without returning to Python
 * (gss_advance). With an evaluator that gives a row the same output in any
 * batch, the search is therefore identical with the cache on or off at every
 * target batch; only the rows (and all-hit forwards) disappear.
 *
 * IDENTITY. An entry is served only when all of these match:
 *   - the token: the caller's 64-bit identity of the network and of every
 *     transform between its output and this code (Python computes it from the
 *     evaluator's model weights, the policy temperature and the transport on
 *     EVERY search). Entries carry it, a search only reads and writes entries
 *     of its own token, and start_gumbel_sims empties the cache when the token
 *     changes. The token is only as good as Python's view of the weights:
 *     mcts/leaf_cache.py states what it follows and the contract for code that
 *     changes weights in place (weights_changed(), and only between searches:
 *     the token is bound when a search starts);
 *   - the fingerprint of the board (position, rule-50 clock, history window),
 *     which picks the set;
 *   - a 128-bit digest of the ENCODED ROW actually written for the network
 *     (the PucvEvalCache rule: confirm on the bytes, not on the board), so any
 *     input feature the fingerprint does not cover still separates entries;
 *   - a hash of the legal move list and its length (the cached logits are
 *     stored in that order).
 *
 * BOUNDS. LEC_WAYS-way set associative, oldest stamp replaced: memory is fixed
 * at construction (capacity x (64 + 4 x LEC_MAX_LEGAL) bytes) and the table
 * keeps roughly the last `capacity` distinct leaves. Leaves with more legal
 * moves than LEC_MAX_LEGAL, and tablebase-eligible leaves (castling == 0 and at
 * most lec_tb_pieces men, the subset get_pending_tb_leaves hands the probe,
 * whose WDL Python overrides), are never cached or served.
 *
 * ENCODING with a cache is sequential (lec_encode_batch: a leaf's row depends
 * on the hits before it), while the cache-off path encodes with OpenMP. The
 * collect runs one OpenMP thread, so it costs nothing there; an engine with
 * several OpenMP threads encodes large batches more slowly with the cache on.
 *
 * COUNTERS are process-wide (leaf_cache_counters()), like tt_stats(). */
#define LEC_WAYS 4
#define LEC_MAX_LEGAL 128
#define LEC_MAX_CAPACITY (1 << 20)
#define LEC_LEAF_ROW  0   /* not cacheable (tablebase-eligible / too wide): a row */
#define LEC_LEAF_MISS 1   /* cacheable, not found: a row, inserted at finish */
#define LEC_LEAF_HIT  2   /* answered by the cache: no row */

typedef struct {
    uint64_t fp;
    uint64_t dig0, dig1;
    uint64_t legal_hash;
    uint64_t token;
    uint64_t stamp;
    float wdl[3];
    int16_t n_legal;      /* 0 = empty way */
} LecEntry;

typedef struct LeafEvalCacheObject {
    PyObject_HEAD
    pthread_mutex_t lock;   /* searches on other threads may share one cache */
    int lock_init;
    int32_t n_sets;         /* power of two */
    LecEntry *entries;      /* [n_sets * LEC_WAYS] */
    float *logits;          /* [n_sets * LEC_WAYS * LEC_MAX_LEGAL] */
    uint64_t token;
    int token_set;
    uint64_t stamp;
    int64_t live;
    uint64_t fp_mask;       /* all ones; fewer bits only to force collisions in tests */
} LeafEvalCacheObject;

static PyTypeObject LeafEvalCacheType;   /* defined with its methods further down */

static uint64_t g_lec_leaves = 0;         /* leaves of searches that had a cache */
static uint64_t g_lec_lookups = 0;        /* cacheable leaves probed */
static uint64_t g_lec_hits = 0;           /* leaves answered without a row */
static uint64_t g_lec_inserts = 0;        /* entries written (new or refreshed) */
static uint64_t g_lec_evictions = 0;      /* live entries replaced by an insert */
static uint64_t g_lec_clears = 0;         /* token changes (net swaps) and clear() calls */
static uint64_t g_lec_digest_rejects = 0; /* fingerprint + token matched, row or moves did not */
static uint64_t g_lec_skipped_tb = 0;     /* tablebase-eligible leaves, never cached */
static uint64_t g_lec_skipped_wide = 0;   /* more legal moves than LEC_MAX_LEGAL */
static uint64_t g_lec_cached_batches = 0; /* batches answered wholly by the cache (no forward) */

static inline void lec_bump(uint64_t *counter, uint64_t n) {
    if (n) __atomic_fetch_add(counter, n, __ATOMIC_RELAXED);
}

static inline uint64_t lec_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= UINT64_C(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x *= UINT64_C(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    return x;
}

static inline uint64_t lec_rotl(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

#define LEC_P1 UINT64_C(0x9E3779B185EBCA87)
#define LEC_P2 UINT64_C(0xC2B2AE3D27D4EB4F)
#define LEC_P3 UINT64_C(0x165667B19E3779F9)
#define LEC_P4 UINT64_C(0x85EBCA77C2B2AE63)
#define LEC_P5 UINT64_C(0x27D4EB2F165667C5)

static inline uint64_t lec_round(uint64_t acc, uint64_t w) {
    acc += w * LEC_P2;
    acc = lec_rotl(acc, 31);
    return acc * LEC_P1;
}

/* 128-bit digest of an encoded row: four independent 64-bit lanes (the xxHash64
 * round, each a bijection of its lane for a fixed word), folded two ways. Word
 * at a time, so a 44.8 KB float32 row costs a couple of microseconds, against
 * the byte-at-a-time encoded_row_fingerprint128 the PUCT path uses. A packed row
 * is 1,328 bytes, and equal exactly where the float rows are (_packed_row_impl.h). */
static void lec_row_digest(const unsigned char *p, size_t n, uint64_t *out0, uint64_t *out1) {
    uint64_t a = LEC_P1 + LEC_P2 + (uint64_t)n;
    uint64_t b = LEC_P2 ^ (uint64_t)n;
    uint64_t c = (uint64_t)n * LEC_P3;
    uint64_t d = (uint64_t)0 - LEC_P1;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, p + i, 8);
        memcpy(&w1, p + i + 8, 8);
        memcpy(&w2, p + i + 16, 8);
        memcpy(&w3, p + i + 24, 8);
        a = lec_round(a, w0);
        b = lec_round(b, w1);
        c = lec_round(c, w2);
        d = lec_round(d, w3);
    }
    uint64_t tail = 0;
    size_t k = 0;
    for (; i < n; i++, k++) {
        tail |= (uint64_t)p[i] << (8 * (k & 7));
        if ((k & 7) == 7) {
            a = lec_round(a, tail);
            tail = 0;
        }
    }
    a = lec_round(a, tail ^ ((uint64_t)k << 56));
    uint64_t h0 = lec_rotl(a, 1) + lec_rotl(b, 7) + lec_rotl(c, 12) + lec_rotl(d, 18);
    uint64_t h1 = (a * LEC_P3) ^ lec_rotl(b * LEC_P4, 23) ^ lec_rotl(c * LEC_P5, 41) ^ (d + (uint64_t)n);
    *out0 = lec_mix64(h0);
    *out1 = lec_mix64(h1 ^ lec_rotl(h0, 29));
}

/* Board fingerprint: the position (transposition key), the rule-50 clock and
 * the repetition keys of the history window the encoder reads. Only an index
 * into the table -- the digest of the encoded row decides a hit. */
static uint64_t lec_board_fp(const CBoard *b) {
    uint64_t h = lec_mix64(cboard_transposition_key(b) ^ UINT64_C(0x9E3779B97F4A7C15));
    int n = b->hist_len;
    if (n < 0) n = 0;
    if (n > CBOARD_HISTORY_MAX) n = CBOARD_HISTORY_MAX;
    int head = b->hist_head;
    if (head < 0 || head >= CBOARD_HISTORY_MAX) head = 0;
    h = lec_mix64(h ^ ((uint64_t)b->halfmove_clock << 8) ^ (uint64_t)n);
    for (int hi = 0; hi < n; hi++) {
        int i = (head - 1 - hi + CBOARD_HISTORY_MAX) % CBOARD_HISTORY_MAX;
        h = lec_mix64(h ^ b->hist_hash[i] ^ ((uint64_t)(uint8_t)b->hist_was_rep[i] << 1));
    }
    return h;
}

static inline uint64_t lec_legal_hash(const int32_t *legal, int32_t n) {
    uint64_t h = lec_mix64(UINT64_C(0x5851F42D4C957F2D) ^ (uint64_t)n);
    for (int32_t j = 0; j < n; j++)
        h = lec_mix64(h ^ (uint64_t)(uint32_t)legal[j] ^ ((uint64_t)j << 32));
    return h;
}

/* The subset get_pending_tb_leaves hands the tablebase probe. */
static inline int lec_tb_eligible(const CBoard *cb, int tb_pieces) {
    if (tb_pieces <= 0 || cb->castling != 0) return 0;
    return popcount64(cb->occ[0] | cb->occ[1]) <= tb_pieces;
}

static inline LecEntry *lec_set(LeafEvalCacheObject *c, uint64_t fp, size_t *slot0) {
    size_t set = (size_t)(lec_mix64(fp) & (uint64_t)(c->n_sets - 1));
    *slot0 = set * LEC_WAYS;
    return c->entries + *slot0;
}

/* key = {fingerprint, digest0, digest1, legal hash}. Caller holds c->lock. */
static int lec_lookup_locked(LeafEvalCacheObject *c, uint64_t token, const uint64_t *key,
                             int32_t n_legal, float *out_logits, float *out_wdl,
                             int *digest_reject) {
    if (!c->token_set || c->token != token) return 0;
    size_t slot0;
    LecEntry *set = lec_set(c, key[0], &slot0);
    for (int w = 0; w < LEC_WAYS; w++) {
        LecEntry *e = &set[w];
        if (e->n_legal == 0 || e->fp != key[0] || e->token != token) continue;
        if (e->dig0 != key[1] || e->dig1 != key[2] ||
            e->legal_hash != key[3] || e->n_legal != n_legal) {
            *digest_reject = 1;
            continue;
        }
        memcpy(out_logits, c->logits + (slot0 + (size_t)w) * LEC_MAX_LEGAL,
               (size_t)n_legal * sizeof(float));
        memcpy(out_wdl, e->wdl, sizeof(e->wdl));
        e->stamp = ++c->stamp;
        return 1;
    }
    return 0;
}

/* Returns 1 when written. A search whose token is no longer the cache's (a
 * newer net took the cache over meanwhile) writes nothing. Caller holds lock. */
static int lec_insert_locked(LeafEvalCacheObject *c, uint64_t token, const uint64_t *key,
                             int32_t n_legal, const float *logits, const float *wdl,
                             int *evicted) {
    if (!c->token_set || c->token != token) return 0;
    size_t slot0;
    LecEntry *set = lec_set(c, key[0], &slot0);
    int victim = -1;
    for (int w = 0; w < LEC_WAYS; w++) {
        const LecEntry *e = &set[w];
        if (e->n_legal == n_legal && e->fp == key[0] && e->token == token &&
            e->dig0 == key[1] && e->dig1 == key[2] && e->legal_hash == key[3]) {
            victim = w;   /* same key: refresh in place */
            break;
        }
    }
    if (victim < 0) {
        uint64_t oldest = UINT64_MAX;
        for (int w = 0; w < LEC_WAYS; w++) {
            if (set[w].n_legal == 0) { victim = w; break; }
            if (set[w].stamp < oldest) { oldest = set[w].stamp; victim = w; }
        }
        if (set[victim].n_legal != 0) *evicted = 1;
        else c->live++;
    }
    LecEntry *e = &set[victim];
    e->fp = key[0];
    e->dig0 = key[1];
    e->dig1 = key[2];
    e->legal_hash = key[3];
    e->token = token;
    e->stamp = ++c->stamp;
    memcpy(e->wdl, wdl, sizeof(e->wdl));
    e->n_legal = (int16_t)n_legal;
    memcpy(c->logits + (slot0 + (size_t)victim) * LEC_MAX_LEGAL, logits,
           (size_t)n_legal * sizeof(float));
    return 1;
}

static void lec_wipe_locked(LeafEvalCacheObject *c) {
    if (c->entries)
        memset(c->entries, 0, (size_t)c->n_sets * LEC_WAYS * sizeof(LecEntry));
    c->live = 0;
}

/* Bind the cache to the search starting now: a different token empties it. */
static void lec_adopt_token(LeafEvalCacheObject *c, uint64_t token) {
    pthread_mutex_lock(&c->lock);
    if (!c->token_set) {
        c->token = token;
        c->token_set = 1;
    } else if (c->token != token) {
        lec_wipe_locked(c);
        c->token = token;
        lec_bump(&g_lec_clears, 1);
    }
    pthread_mutex_unlock(&c->lock);
}

typedef struct {
    /* Configuration */
    int32_t n_boards;
    GumbelSelectParams sel;
    /* Sequential-halving divisor: each round keeps ceil(n_cands / halving_div)
     * candidates and rounds_left counts reductions-to-1 by the same divisor.
     * 2 = standard halving (keep top half; default). 3/4 = more aggressive
     * elimination (keep top 1/3, 1/4) — fewer rounds, visits concentrate on
     * survivors sooner, which also reshapes the root max_visit profile. */
    int32_t halving_div;

    /* Per-board state (owned by this struct) */
    int32_t *root_ids;           /* [n_boards] */
    int32_t *budget_remaining;   /* [n_boards] */
    int32_t *visits_per_action;  /* [n_boards] */
    CBoard  *root_cboards;       /* [n_boards] */
    double  *root_qs;            /* [n_boards] */
    double  *root_priors;        /* [cands_flat_cap], parallel to cands_flat */
    double  *gumbels;            /* [cands_flat_cap], parallel to cands_flat */

    /* Per-board candidate lists: flat array + offset/count */
    int32_t *cands_flat;
    int32_t *cands_offset;       /* [n_boards] */
    int32_t *cands_count;        /* [n_boards] */
    int32_t  cands_flat_cap;

    /* Active board indices */
    int32_t *active;             /* [n_boards] */
    int32_t  n_active;

    /* Iteration state */
    int32_t max_reps;
    int32_t current_rep;

    /* Encoding buffer (borrowed pointer — owned by Python) */
    void *enc_data;
    int enc_form;                /* ENC_ROW_* */
    int input_history_lc0_root;
    int n_extra_planes;          /* registered extra width from enc buffer dim 1 (packed rows: v2_threats) */
    int32_t enc_capacity;
    PyObject *enc_arr_ref;       /* Strong ref to keep enc buffer alive */
    uint8_t *rel_data;           /* Optional (cap,5,64,64) u8 relations buffer */
    PyObject *rel_arr_ref;       /* Strong ref for rel_data */

    /* Query arrays for prepare_and_store (owned) */
    int32_t *q_board_idx;
    int32_t *q_root_ids;
    int32_t *q_forced;
    int32_t  q_cap;

    /* Minibatch-size target: gss_step accumulates up to this many leaves
     * before returning for GPU eval. Large = better GPU util, slightly
     * staler tree state on later leaves + higher stop-latency. Small =
     * the reverse. Set by start_gumbel_sims; falls back to GSS_GPU_BATCH. */
    int32_t target_batch;

    /* Duplicate-leaf flush cursor (C17). When cross-rep accumulation walks a
     * later rep into a leaf that is ALREADY awaiting eval in this batch, the
     * duplicate carries no information — it re-backprops the same value and
     * burns an NN slot. Instead of appending it we stop mid-query-list, flush
     * what we have, and resume at this cursor once the results have landed.
     * q_resume >= 0 means "gss_prepare_batch stopped early at query q_resume of
     * q_pending_n"; -1 means no pending work. It must be -1 and not 0: a
     * collision on the FIRST query of a list is normal (leaves can already be
     * pending from an earlier prepare call in the same accumulation), and a
     * 0-means-idle encoding would drop that whole list on the floor -- worth
     * 20-30% of the sim budget at small batch shapes. Only reachable with
     * virtual loss on, because without it EVERY later rep collides and the
     * flush degenerates to per-rep batching. */
    int32_t q_resume;
    int32_t q_pending_n;

    /* Buffer-full flushes this search (reset by start_gumbel_sims). A leaf
     * that finds the encode buffer full is NOT evaluated in place: the batch
     * is returned for evaluation and the query list resumes at that leaf (the
     * q_resume cursor). Each flush means the evaluator cap re-batched the
     * search, so the result differs from an uncapped run -- legitimately,
     * like a smaller target_batch -- and callers that pin a search shape
     * refuse on > 0. Read via gumbel_buffer_full_flushes(). */
    int64_t buffer_full_flushes;

    /* Leaf batches this search handed to the evaluator: one per gss_advance
     * that returned leaves (reset by start_gumbel_sims). Read via
     * gumbel_eval_batches(); the collect banks it per search call, so the
     * evaluator calls a ply costs can be read off a collect's stats. */
    int64_t eval_batches;

    /* Per-board halving rounds (start_gumbel_sims' per_board_rounds, leaf
     * target batch 1 only). 0: every board waits at each round boundary for
     * the board with the most visits per candidate in that round (one shared
     * rep counter, current_rep / max_reps), so a board with two legal moves
     * and 50 visits each holds every other board's next round back for 50
     * evaluator calls. 1: a board scores, halves and begins its next round as
     * soon as its own visits are back (board_rep), and the boards share
     * batches across rounds. A board's own visits are evaluated in the same
     * order either way, so its search is the same when two more things hold:
     * no board takes a transposition donor from another board's subtree (the
     * in-tree twofold rule guarantees it; under the legacy rule two boards
     * with the same position and history can, and the timing the rounds
     * change then matters), and the evaluator's answer for a row does not
     * depend on the rows that share its batch. Then only which boards share
     * a batch, and how many batches there are, change. */
    int per_board_rounds;
    int32_t *board_rep;          /* [n_boards], per-board mode only: reps sent in the board's current round */

    /* Search-time twofold rule (REPETITION_DRAW_*), copied from the tree
     * object's setting at start_gumbel_sims (#1581). */
    int repetition_rule;

    /* Cross-ply leaf cache for this search (start_gumbel_sims' optional
     * leaf_cache / leaf_cache_token / leaf_cache_tb_pieces). NULL = off, the
     * default: every leaf is its own row, exactly as before the cache existed. */
    LeafEvalCacheObject *lec;
    PyObject *lec_ref;            /* strong ref keeping lec alive */
    uint64_t lec_token;
    int lec_tb_pieces;

    /* State machine phase */
    int phase;    /* 0=not started, 1=needs_eval, 2=done */
    int allocated;
} GumbelSimState;

static void gss_free(GumbelSimState *g) {
    if (!g->allocated) return;
    free(g->root_ids); free(g->budget_remaining); free(g->visits_per_action);
    free(g->root_cboards); free(g->root_qs); free(g->root_priors);
    free(g->gumbels);
    free(g->cands_flat); free(g->cands_offset); free(g->cands_count);
    free(g->active);
    free(g->board_rep);
    free(g->q_board_idx); free(g->q_root_ids); free(g->q_forced);
    Py_XDECREF(g->enc_arr_ref);
    Py_XDECREF(g->rel_arr_ref);
    Py_XDECREF(g->lec_ref);
    memset(g, 0, sizeof(*g));
}

/* Board i's next halving round: returns 1 when it searches on, with its
 * visits per candidate in visits_per_action[i], else 0. Both round modes
 * begin a board's rounds here (gss_begin_round for all boards at once,
 * gss_advance_boards one board at a time). */
static int gss_begin_board(GumbelSimState *g, const TreeData *t, int32_t i) {
        /* A solved win/draw still needs a child witness before we can stop.
         * Tablebase-marked leaves can be expanded with unknown children. */
        int32_t rid = g->root_ids[i];
        int needs_witness = 0;
        if (rid >= 0 && rid < t->node_count && t->solved[rid] != SOLVED_UNKNOWN) {
            /* A fresh prior shortlist (or the last halving) may have dropped
             * the child that proves this result. Recover it from the full
             * root before returning the survivor. Priors only break ties
             * between children preserving the same proven outcome. */
            int8_t proof = t->solved[rid] == SOLVED_WIN ? SOLVED_LOSS
                         : t->solved[rid] == SOLVED_DRAW ? SOLVED_DRAW
                         : SOLVED_UNKNOWN;
            int32_t best_slot = -1;
            double best_prior = -1.0;
            int32_t unknown_slot = -1;
            double unknown_prior = -1.0;
            int32_t off = t->children_offset[rid];
            if (t->solved[rid] == SOLVED_LOSS) g->budget_remaining[i] = 0;
            if (proof != SOLVED_UNKNOWN && g->cands_count[i] > 0) {
                for (int32_t j = 0; j < t->num_children[rid]; j++) {
                    int32_t cid = t->child_node[off + j];
                    if (t->solved[cid] == proof && t->prior[cid] > best_prior) {
                        best_slot = j;
                        best_prior = t->prior[cid];
                    }
                    if (t->solved[cid] == SOLVED_UNKNOWN && t->prior[cid] > unknown_prior) {
                        unknown_slot = j;
                        unknown_prior = t->prior[cid];
                    }
                }
                if (best_slot >= 0) {
                    g->cands_flat[g->cands_offset[i]] = t->child_action[off + best_slot];
                    g->cands_count[i] = 1;
                    g->budget_remaining[i] = 0;
                } else if (unknown_slot >= 0) {
                    /* Probe unknown children one at a time, including those
                     * outside the fresh shortlist. This fits its existing
                     * storage and retains the caller's simulation budget. */
                    g->cands_flat[g->cands_offset[i]] = t->child_action[off + unknown_slot];
                    g->cands_count[i] = 1;
                    needs_witness = 1;
                } else {
                    g->budget_remaining[i] = 0;
                }
            }
        }
        if (g->budget_remaining[i] <= 0 || g->cands_count[i] == 0)
            return 0;
        int32_t rem_count = g->cands_count[i];
        if (needs_witness) {
            g->visits_per_action[i] = 1;
        } else if (rem_count <= 1) {
            g->visits_per_action[i] = g->budget_remaining[i];
        } else {
            int32_t div = g->halving_div;
            int32_t rounds_left = 0;
            int32_t tmp = rem_count;
            while (tmp > 1) { rounds_left++; tmp = (tmp + div - 1) / div; }
            int32_t vpa = g->budget_remaining[i] / (rem_count * rounds_left);
            if (vpa < 1) vpa = 1;
            g->visits_per_action[i] = vpa;
        }
        return 1;
}

/* Compute active boards and visits_per_action for current halving round.
 * Returns max_reps (0 if nothing to do). */
static int32_t gss_begin_round(GumbelSimState *g, const TreeData *t) {
    g->n_active = 0;
    g->max_reps = 0;
    for (int32_t i = 0; i < g->n_boards; i++) {
        if (!gss_begin_board(g, t, i))
            continue;
        g->active[g->n_active++] = i;
        if (g->visits_per_action[i] > g->max_reps)
            g->max_reps = g->visits_per_action[i];
    }
    g->current_rep = 0;
    return g->max_reps;
}

/* Score candidates and halve: keep top half for each active board.
 * Pure C, no Python. */
/* Score each active board's candidates (gumbel + log prior + sigma(Q), the
 * sequential-halving score) and sort them best first. rank_only = 0: one
 * halving round -- the budget is charged and the top 1/halving_div kept.
 * rank_only = 1 (`abandon_gumbel_sims`): the candidates are only re-ranked by
 * the current tree, nothing is charged or eliminated, so cands_flat[0] is the
 * best-scored candidate of an unfinished round. */
/* One board's part of gss_score_candidates. action_to_slot is the caller's
 * all -1 action->child-slot map; the board's entries are cleared again before
 * returning, so one map serves every board. */
static void gss_score_board(GumbelSimState *g, TreeData *t, int32_t bi, int rank_only,
                            int16_t *action_to_slot) {
        int32_t n_cands = g->cands_count[bi];

        /* Always deduct budget, even for 1 candidate */
        if (!rank_only) {
            g->budget_remaining[bi] -= g->visits_per_action[bi] * n_cands;
            if (g->budget_remaining[bi] < 0) g->budget_remaining[bi] = 0;
        }

        if (n_cands <= 1) return;
        /* Clamp here rather than assert — an upstream bug producing >64 cands
         * would otherwise corrupt scores_buf below. The clamp preserves the
         * top GSS_MAX_CANDS without crashing, and is a no-op in practice. */
        if (n_cands > GSS_MAX_CANDS) n_cands = GSS_MAX_CANDS;

        int32_t rid = g->root_ids[bi];
        /* mctx `qtransform_completed_by_mix_value` takes the FRESH network root
         * value as its `value` argument, NOT the running tree average — and so
         * does every other consumer of this transform in this repo: the Python
         * reference passes `root_qs[i]` (gumbel.py `_halve_remaining_for_board`
         * -> `_completed_q_transform(raw_value=...)`), and the C path's OWN
         * final-policy reconstruction passes `root_q_i` (gumbel_c.py
         * `_build_improved_policy_for_board`'s C twin). This site used to read
         * `W[rid]/N[rid]`, the average this search keeps mutating, so the
         * baseline the eliminations were scored against moved every round while
         * the returned policy's baseline stayed put — the same tree scored two
         * different ways. `root_qs[bi]` is fixed for the whole search, which is
         * what "the value at the root before any of this search happened"
         * means. */
        double root_Q = g->root_qs[bi];

        /* Single pass over children: max_visit + mctx mixed-value stats +
         * populate action_to_slot map. */
        int32_t n_ch = t->num_children[rid];
        int32_t off = t->children_offset[rid];
        int32_t max_visit = 0;
        int32_t total_visits = 0;
        double sum_probs = 0.0;
        double weighted_q_num = 0.0;
        for (int32_t j = 0; j < n_ch; j++) {
            int32_t cid = t->child_node[off + j];
            int32_t n = atomic_load_i32(&t->N[cid]);
            if (n > max_visit) max_visit = n;
            total_visits += n;
            if (n > 0) {
                double pr = t->prior[cid] > DBL_MIN ? t->prior[cid] : DBL_MIN;
                double q = tree_child_q(t, rid, cid, n, root_Q);
                sum_probs += pr;
                weighted_q_num += pr * q;
            }
            action_to_slot[t->child_action[off + j]] = (int16_t)j;
        }
        double weighted_q = (sum_probs > 0.0 && isfinite(sum_probs))
            ? (weighted_q_num / sum_probs)
            : root_Q;
        double mixed_value = (root_Q + (double)total_visits * weighted_q)
            / ((double)total_visits + 1.0);
        double min_q = INFINITY;
        double max_q = -INFINITY;
        for (int32_t j = 0; j < n_ch; j++) {
            int32_t cid = t->child_node[off + j];
            int32_t n = atomic_load_i32(&t->N[cid]);
            double q = (n > 0) ? tree_child_q(t, rid, cid, n, mixed_value) : mixed_value;
            if (q < min_q) min_q = q;
            if (q > max_q) max_q = q;
        }
        double q_denom = fmax(max_q - min_q, g->sel.q_spread_floor);
        double cvr = (g->sel.c_visit_root >= 0.0) ? g->sel.c_visit_root : g->sel.c_visit;
        double q_scale;
  /* q_visit_exp < 0 = LOG mode with the floor INSIDE the log:
   *   q_scale = c_scale * log(1 + floor + max_visit).
   * The floor (large at the root via c_visit_root, small at descent) sets the
   * log's BASE while max_visit adds slow growth — so the split AND log coexist
   * (an additive c_scale*(floor + log) would let the big root floor swamp the
   * log). Lc0-cpuct-style slow growth: sim-invariant 256->millions. >=0 keeps the
   * legacy linear (1.0) / constant (0) / sublinear-power (0<exp<1) forms. */
  /* ROOT site: use the root-only c_scale / exponent (see struct comment). */
        if (g->sel.q_visit_exp_root < 0.0) {
            q_scale = g->sel.c_scale_root * log1p(cvr + (double)max_visit);
        } else {
            double mv_term = (g->sel.q_visit_exp_root == 1.0)
                ? (double)max_visit : pow((double)max_visit, g->sel.q_visit_exp_root);
            q_scale = (g->sel.q_visit_floor >= 0.0)
                ? (g->sel.q_visit_floor + g->sel.c_scale_root * mv_term)
                : g->sel.c_scale_root * (cvr + mv_term);
        }

        int32_t coff = g->cands_offset[bi];
        double scores_buf[GSS_MAX_CANDS];
        double *scores = scores_buf;
        for (int32_t ci = 0; ci < n_cands; ci++) {
            int32_t action = g->cands_flat[coff + ci];
            double log_prior = log(g->root_priors[coff + ci] > 1e-12
                                   ? g->root_priors[coff + ci] : 1e-12);
            double q_hat = root_Q;
            int16_t slot = action_to_slot[action];
            if (slot >= 0) {
                int32_t cid = t->child_node[off + slot];
                int32_t child_n = atomic_load_i32(&t->N[cid]);
                if (child_n > 0) q_hat = tree_child_q(t, rid, cid, child_n, mixed_value);
                else q_hat = mixed_value;
            }
            double q_transformed = q_scale * ((q_hat - min_q) / q_denom);
            scores[ci] = g->gumbels[coff + ci] + log_prior + q_transformed;
        }

        /* Selection sort for the top 1/halving_div (n_cands is small, <=12).
         * div=2 => top half (standard sequential halving). */
        int32_t div = g->halving_div;
        int32_t keep = (n_cands + div - 1) / div;
        if (keep < 1) keep = 1;
        if (keep >= n_cands) keep = n_cands - 1;  /* guarantee progress */
        if (rank_only) keep = n_cands - 1;  /* sort them all, eliminate none */
        for (int32_t k = 0; k < keep; k++) {
            int32_t best = k;
            for (int32_t j = k + 1; j < n_cands; j++) {
                if (scores[j] > scores[best]) best = j;
            }
            if (best != k) {
                double tmp_s = scores[k]; scores[k] = scores[best]; scores[best] = tmp_s;
                int32_t tmp_c = g->cands_flat[coff + k];
                g->cands_flat[coff + k] = g->cands_flat[coff + best];
                g->cands_flat[coff + best] = tmp_c;
                double tmp_p = g->root_priors[coff + k];
                g->root_priors[coff + k] = g->root_priors[coff + best];
                g->root_priors[coff + best] = tmp_p;
                double tmp_g = g->gumbels[coff + k];
                g->gumbels[coff + k] = g->gumbels[coff + best];
                g->gumbels[coff + best] = tmp_g;
            }
        }
        if (!rank_only) g->cands_count[bi] = keep;

        /* Clear the dirty slots we wrote so the map stays -1 for next board. */
        for (int32_t j = 0; j < n_ch; j++) {
            action_to_slot[t->child_action[off + j]] = -1;
        }
}

static void gss_score_candidates(GumbelSimState *g, TreeData *t, int rank_only) {
    /* Reusable action->child-slot map (sentinel -1). Allocated once, dirty
     * entries are cleared after each board so subsequent boards start clean. */
    int16_t action_to_slot[GSS_POLICY_SIZE];
    memset(action_to_slot, 0xFF, sizeof(action_to_slot));

    for (int32_t ai = 0; ai < g->n_active; ai++)
        gss_score_board(g, t, g->active[ai], rank_only, action_to_slot);
}

static void gss_score_and_halve(GumbelSimState *g, TreeData *t) {
    gss_score_candidates(g, t, 0);
}

/* Make room for `need` queries. Returns 0, or -1 on OOM. All three buffers
 * are committed together so q_cap and the three pointers never drift. */
static int gss_reserve_queries(GumbelSimState *g, int32_t need) {
    if (need <= g->q_cap) return 0;
    int32_t new_cap = need * 2;
    if (new_cap < 4096) new_cap = 4096;
    int32_t *nb = realloc(g->q_board_idx, new_cap * sizeof(int32_t));
    int32_t *nr = nb ? realloc(g->q_root_ids, new_cap * sizeof(int32_t)) : NULL;
    int32_t *nf = nr ? realloc(g->q_forced,   new_cap * sizeof(int32_t)) : NULL;
    if (!nb || !nr || !nf) {
        /* Retain every successful realloc for gss_free. A partial
         * query list must not be scored as an exhausted round. */
        if (nb) g->q_board_idx = nb;
        if (nr) g->q_root_ids  = nr;
        return -1;
    }
    g->q_board_idx = nb;
    g->q_root_ids  = nr;
    g->q_forced    = nf;
    g->q_cap = new_cap;
    return 0;
}

/* Build query arrays for one batch of reps. Returns number of queries built.
 * Advances current_rep. Fills q_board_idx, q_root_ids, q_forced. Breaks as
 * soon as any queries are built (caller decides when to accumulate more). */
static int32_t gss_build_queries(GumbelSimState *g) {
    int32_t n = 0;
    while (g->current_rep < g->max_reps) {
        int32_t rep_n = 0;
        for (int32_t ai = 0; ai < g->n_active; ai++) {
            int32_t bi = g->active[ai];
            if (g->current_rep >= g->visits_per_action[bi]) continue;
            int32_t rid = g->root_ids[bi];
            if (rid < 0) continue;
            int32_t coff = g->cands_offset[bi];
            int32_t ccount = g->cands_count[bi];
            if (gss_reserve_queries(g, n + rep_n + ccount) < 0) return -1;
            for (int32_t ci = 0; ci < ccount; ci++) {
                /* The last round can have fewer tokens than survivors. Keep
                 * all candidates for scoring, but dispatch only its remaining
                 * budget, including across accumulated reps/duplicate flushes. */
                if ((int64_t)g->current_rep * ccount + ci >= g->budget_remaining[bi])
                    break;
                g->q_board_idx[n + rep_n] = bi;
                g->q_root_ids[n + rep_n] = rid;
                g->q_forced[n + rep_n] = g->cands_flat[coff + ci];
                rep_n++;
            }
        }
        n += rep_n;
        g->current_rep++;
        if (n > 0 || g->current_rep >= g->max_reps)
            break;
    }
    return n;
}

/* Per-board rounds: one rep of every active board whose round still has reps
 * to send, each at its OWN rep (board_rep) rather than the shared
 * current_rep. The budget rule is gss_build_queries' with the board's rep in
 * place of the shared one. That rule is monotone in the rep, so a rep it
 * empties leaves every later rep of the round empty too: the board's round is
 * then complete, exactly as the shared counter skips such a board's
 * remaining reps. Returns the number of queries, or -1 on OOM. */
static int32_t gss_build_queries_per_board(GumbelSimState *g) {
    int32_t n = 0;
    for (int32_t ai = 0; ai < g->n_active; ai++) {
        int32_t bi = g->active[ai];
        int32_t rep = g->board_rep[bi];
        if (rep >= g->visits_per_action[bi]) continue;
        int32_t rid = g->root_ids[bi];
        if (rid < 0) { g->board_rep[bi] = g->visits_per_action[bi]; continue; }
        int32_t coff = g->cands_offset[bi];
        int32_t ccount = g->cands_count[bi];
        if (gss_reserve_queries(g, n + ccount) < 0) return -1;
        int32_t board_n = 0;
        for (int32_t ci = 0; ci < ccount; ci++) {
            if ((int64_t)rep * ccount + ci >= g->budget_remaining[bi])
                break;
            g->q_board_idx[n + board_n] = bi;
            g->q_root_ids[n + board_n] = rid;
            g->q_forced[n + board_n] = g->cands_flat[coff + ci];
            board_n++;
        }
        n += board_n;
        g->board_rep[bi] = board_n > 0 ? rep + 1 : g->visits_per_action[bi];
    }
    return n;
}

/* Per-board rounds: every active board that has sent all of its round's reps
 * -- and, since the caller runs this only with no leaves pending, has had
 * them all evaluated -- is scored and halved, then begins its next round or
 * leaves the active list. Scoring reads only the board's own root, so doing
 * it now instead of when the slowest board finishes changes nothing for the
 * board; gss_score_and_halve + gss_begin_round do the same per board. */
static void gss_advance_boards(GumbelSimState *g, TreeData *t) {
    int16_t action_to_slot[GSS_POLICY_SIZE];
    memset(action_to_slot, 0xFF, sizeof(action_to_slot));
    int32_t kept = 0;
    for (int32_t ai = 0; ai < g->n_active; ai++) {
        int32_t bi = g->active[ai];
        if (g->board_rep[bi] < g->visits_per_action[bi]) {
            g->active[kept++] = bi;
            continue;
        }
        gss_score_board(g, t, bi, 0, action_to_slot);
        if (gss_begin_board(g, t, bi)) {
            g->board_rep[bi] = 0;
            g->active[kept++] = bi;
        }
    }
    g->n_active = kept;
}

/* Grow the leaf-cache arrays of StoredPrepState. Each realloc is committed on
 * success; lec_cap moves only once all of them succeeded. -1 on OOM. */
static int lec_stored_ensure(StoredPrepState *s, int32_t leaf_need, int32_t legal_need) {
    if (leaf_need > s->lec_cap) {
        int32_t nc = s->lec_cap * 2;
        if (nc < leaf_need) nc = leaf_need;
        if (nc < 256) nc = 256;
        #define LGROW(field, type, mult) do { \
            type *_p = (type *)realloc(s->field, (size_t)nc * (mult) * sizeof(type)); \
            if (!_p) return -1; \
            s->field = _p; \
        } while (0)
        LGROW(row_of, int32_t, 1);
        LGROW(leaf_of_row, int32_t, 1);
        LGROW(row_legal_offset, int32_t, 1);
        LGROW(lec_state, int8_t, 1);
        LGROW(lec_key, uint64_t, 4);
        LGROW(hit_wdl, float, 3);
        #undef LGROW
        s->lec_cap = nc;
    }
    if (legal_need > s->hit_logits_cap) {
        int32_t nc = s->hit_logits_cap * 2;
        if (nc < legal_need) nc = legal_need;
        if (nc < 4096) nc = 4096;
        float *p = (float *)realloc(s->hit_logits, (size_t)nc * sizeof(float));
        if (!p) return -1;
        s->hit_logits = p;
        s->hit_logits_cap = nc;
    }
    return 0;
}

/* The leaf-cache arm of gss_prepare_batch's encode step, for leaves
 * [first, n_leaves). Each leaf is encoded into the next free ROW; a cacheable
 * leaf's row is then digested and looked up, and a hit gives the row back (the
 * next leaf overwrites it: every encoder writes the whole row) while the leaf
 * keeps its place in the batch with the cached output beside it. Sequential:
 * a leaf's row depends on the hits before it (the collect runs one OpenMP
 * thread anyway). -1 on OOM. */
static int lec_encode_batch(StoredPrepState *s, GumbelSimState *g, int32_t first,
                            void *enc_data) {
    if (lec_stored_ensure(s, s->n_leaves, s->legal_flat_used) < 0) return -1;
    LeafEvalCacheObject *c = g->lec;
    const size_t row_bytes = enc_row_bytes(g->enc_form, g->n_extra_planes);
    uint64_t n_lookups = 0, n_hits = 0, n_rejects = 0, n_tb = 0, n_wide = 0;
    for (int32_t li = first; li < s->n_leaves; li++) {
        const int32_t r = s->n_rows;
        unsigned char *dst = (unsigned char *)enc_data + (size_t)r * row_bytes;
        const CBoard *cb = &s->leaf_cboards[li];
        enc_row_into(cb, dst, g->enc_form, g->n_extra_planes, g->input_history_lc0_root);
        const int32_t n_legal = s->legal_count[li];
        int8_t state = LEC_LEAF_ROW;
        if (lec_tb_eligible(cb, g->lec_tb_pieces)) {
            n_tb++;
        } else if (n_legal <= 0 || n_legal > LEC_MAX_LEGAL) {
            n_wide++;
        } else {
            uint64_t *key = s->lec_key + (size_t)li * 4;
            key[0] = lec_board_fp(cb) & c->fp_mask;
            lec_row_digest(dst, row_bytes, &key[1], &key[2]);
            key[3] = lec_legal_hash(s->legal_flat + s->legal_offset[li], n_legal);
            int rejected = 0;
            pthread_mutex_lock(&c->lock);
            int hit = lec_lookup_locked(c, g->lec_token, key, n_legal,
                                        s->hit_logits + s->legal_offset[li],
                                        s->hit_wdl + (size_t)li * 3, &rejected);
            pthread_mutex_unlock(&c->lock);
            n_lookups++;
            n_rejects += (uint64_t)rejected;
            if (hit) {
                n_hits++;
                state = LEC_LEAF_HIT;
            } else {
                state = LEC_LEAF_MISS;
            }
        }
        s->lec_state[li] = state;
        if (state == LEC_LEAF_HIT) {
            s->row_of[li] = -1;
            continue;
        }
        s->row_of[li] = r;
        s->leaf_of_row[r] = li;
        s->row_legal_offset[r] = s->row_legal_used;
        s->row_legal_used += n_legal;
        s->n_rows++;
    }
    lec_bump(&g_lec_leaves, (uint64_t)(s->n_leaves - first));
    lec_bump(&g_lec_lookups, n_lookups);
    lec_bump(&g_lec_hits, n_hits);
    lec_bump(&g_lec_digest_rejects, n_rejects);
    lec_bump(&g_lec_skipped_tb, n_tb);
    lec_bump(&g_lec_skipped_wide, n_wide);
    return 0;
}

/* Run one batch of tree queries (tree walk + replay + encode) using the
 * gumbel sim state's query arrays.  Pure C, no GIL needed.
 * Appends to StoredPrepState, writes encoded positions to enc_data.
 * Returns the number of new leaves that need GPU eval, or -1 on OOM
 * (the caller must discard any leaves already appended to this batch). */
static int32_t gss_prepare_batch(
    TreeData *t, StoredPrepState *s, GumbelSimState *g,
    int32_t n_queries, void *enc_data)
{
    int cache_ok = (t->cb_slot != NULL);
    int32_t path_buf[MCTS_MAX_PATH];
    int32_t old_n_leaves = s->n_leaves;
    int vloss_w = g->sel.vloss_weight;

    /* Resume where a duplicate-leaf flush stopped (see GumbelSimState.q_resume). */
    int32_t qi_start = (g->q_resume >= 0) ? g->q_resume : 0;
    g->q_resume = -1;
    /* This batch's interior-rule steps, published once after the walk (an OOM
     * return drops them with the batch). */
    uint64_t interior_counts[2] = {0, 0};

    for (int32_t qi = qi_start; qi < n_queries; qi++) {
        int32_t bi = g->q_board_idx[qi];
        int32_t rid = g->q_root_ids[qi];
        int32_t forced = g->q_forced[qi];

        int32_t path_len = tree_gumbel_collect_leaf(
            t, rid, forced, &g->sel, path_buf, MCTS_MAX_PATH, interior_counts);

        int32_t leaf_id = path_buf[path_len - 1];

        if (path_len <= 1) {
            /* Root-only "descent" — no real leaf was reached, just bias backprop
             * with the root's known Q. Not a proven status. */
            if (stored_append_terminal(s, path_buf, path_len, g->root_qs[bi], SOLVED_UNKNOWN) < 0) return -1;
            continue;
        }

        /* CBoard replay */
        CBoard cb;
        int32_t replay_actions[MCTS_MAX_PATH];
        int32_t n_replay = 0;
        int32_t found_cached = 0;

        if (cache_ok) {
            int32_t nid = leaf_id;
            while (nid >= 0 && nid != rid && n_replay < MCTS_MAX_PATH) {
                const CBoard *hit = tree_cb_lookup(t, nid);
                if (hit) {
                    cb = *hit;
                    found_cached = 1;
                    break;
                }
                int32_t act = t->action_from_parent[nid];
                if (act >= 0) replay_actions[n_replay++] = act;
                nid = t->parent[nid];
            }
            if (!found_cached && nid == rid) {
                const CBoard *hit = tree_cb_lookup(t, nid);
                if (hit) {
                    cb = *hit;
                    found_cached = 1;
                }
            }
        }
        if (!found_cached) {
            cb = g->root_cboards[bi];
        }
        for (int32_t ri = n_replay - 1; ri >= 0; ri--)
            cboard_push_index(&cb, replay_actions[ri]);

        double term_q;
        int8_t term_solved;
        const int root_ply = (int)g->root_cboards[bi].ply;
        if (cboard_search_terminal_rule(&cb, g->repetition_rule, root_ply,
                                        &term_q, &term_solved)) {
            if (stored_append_terminal(s, path_buf, path_len,
                                       term_q, term_solved) < 0) return -1;
            continue;
        }

        /* Forced-move chain collapse: when this leaf has only one legal move
         * (forced recapture, perpetual-check, etc.), expand the chain into the
         * tree at prior=1.0 per ply and advance to the first branching position
         * before NN eval. Saves an NN eval per collapsed ply on every future
         * sim through this subtree. */
        int leaf_legal[256];
        int n_leaf_legal = -1;  /* -1: not generated for this cb yet */
        if (try_forced_collapse(t, &leaf_id, &cb, path_buf, &path_len,
                                __atomic_load_n(&g_forced_collapse_cap, __ATOMIC_RELAXED),
                                g->repetition_rule, root_ply,
                                leaf_legal, &n_leaf_legal)) {
            /* Chain ended at a terminal; collapse already marked solved.
             * Backprop the terminal value the same way regular terminals do. */
            if (stored_append_terminal(s, path_buf, path_len,
                                       (double)cboard_terminal_value(&cb),
                                       SOLVED_UNKNOWN) < 0) return -1;
            continue;
        }

        /* Transposition check.
         *
         * There are TWO identities here and both are load-bearing:
         *   1. STRUCTURAL identity: cboard_transposition_key + an exact donor
         *      child-action-set check. This proves the same legal chess moves
         *      (audit W1) and prevents phantom/missing actions.
         *   2. EVALUATION/SEARCH identity: tt_donor_context_match compares the
         *      donor's cached CBoard history, repetition stack, halfmove clock
         *      and raw EP metadata against this recipient. Production's
         *      lc0_root_legacy_meta network reads that context, and repetition
         *      terminal semantics do too.
         *
         * Only when BOTH match may we copy donor priors and back up donor W/N
         * without evaluating this leaf. A structural hit with different
         * context is routine: count it separately and fall through to a real
         * evaluation rather than laundering one history's network output into
         * another. */
        if (!__atomic_load_n(&t->expanded[leaf_id], __ATOMIC_ACQUIRE)) {
            const uint64_t tt_key = cboard_transposition_key(&cb);
            int32_t existing = tree_ht_probe(t, tt_key);
            if (existing >= 0 && existing != leaf_id &&
                __atomic_load_n(&t->expanded[existing], __ATOMIC_ACQUIRE)) {
                tt_stat_bump(&g_tt_probe_hits);
                if (n_leaf_legal < 0)
                    n_leaf_legal = cboard_legal_move_indices(&cb, leaf_legal, /*sorted=*/0);
                if (!tt_donor_actions_match(t, existing, leaf_legal, n_leaf_legal)) {
                    /* Structural-key failure: this is the W1 ALARM. */
                    tt_stat_bump(&g_tt_reject);
                } else if (!tt_donor_context_match(t, existing, &cb)) {
                    /* Expected for true structural transpositions reached with
                     * a different history/search context. Evaluate this leaf. */
                    tt_stat_bump(&g_tt_context_reject);
                } else if (g->repetition_rule == REPETITION_DRAW_IN_TREE_TWOFOLD &&
                           !tt_donor_in_root_subtree(t, existing, rid)) {
                    /* In-tree twofold rule only: the donor's Q was computed
                     * under another repetition root (see
                     * tt_donor_in_root_subtree). Evaluate this leaf. The
                     * legacy rule never reads the root, so its donors are
                     * unchanged. */
                    tt_stat_bump(&g_tt_context_reject);
                } else {
                    tt_stat_bump(&g_tt_reuse);
                    int32_t n_ch = t->num_children[existing];
                    if (n_ch > 0) {
                        int32_t ex_off = t->children_offset[existing];
                        int32_t legal_buf[256];
                        double prior_buf[256];
                        for (int32_t c = 0; c < n_ch; c++) {
                            legal_buf[c] = t->child_action[ex_off + c];
                            prior_buf[c] = t->prior[t->child_node[ex_off + c]];
                        }
                        tree_expand(t, leaf_id, legal_buf, prior_buf, n_ch);
                    } else {
                        __atomic_store_n(&t->expanded[leaf_id], 1, __ATOMIC_RELEASE);
                    }
                    int32_t existing_n = atomic_load_i32(&t->N[existing]);
                    double q = (existing_n > 0)
                        ? (atomic_load_double(&t->W[existing]) / (double)existing_n)
                        : 0.0;
                    tree_backprop(t, path_buf, path_len, q);
                    tree_ht_insert(t, tt_key, leaf_id);
                    if (cache_ok) tree_cb_cache_put(t, leaf_id, &cb);
                    tree_set_raw_value(t, leaf_id, tree_raw_value(t, existing));
                    continue;
                }
            }
        }

        if (s->n_leaves >= g->enc_capacity) {
            /* Buffer full: flush and resume HERE, exactly like the C17
             * duplicate flush below. No leaf has been appended and no virtual
             * loss applied for this query, so re-walking it after the pending
             * evals land evaluates the leaf it reaches then. (A forced chain
             * try_forced_collapse expanded above stays expanded -- harmless,
             * the re-walk follows it, exactly as after a C17 flush.)
             *
             * This used to back the leaf up as a pseudo-terminal carrying the
             * ROOT's Q. tree_backprop reads `value` from the LEAF's side to
             * move, so every starved leaf at an odd depth got the wrong sign
             * and every one at an even depth a fabricated value (2026-11-20:
             * a 512 cap at 128 boards x 16 candidates absorbed ~31% of leaf
             * visits). n_leaves >= enc_capacity >= 1 here, so the flush
             * always has leaves to return (gss_step's q_resume branch). */
            g->buffer_full_flushes++;
            g->q_resume = qi;
            break;
        }

        /* C17 duplicate guard. A pending leaf is the ONLY unexpanded node that
         * carries virtual loss (it is applied on append, removed at backprop),
         * so vl>0 here means this exact leaf is already in the batch awaiting
         * eval. Re-evaluating it yields the identical value, so instead of
         * spending an NN slot and an extra N on it we flush and resume this
         * query against the updated tree. Virtual loss keeps the collision
         * rare — without it every later rep collides and this degenerates to
         * per-rep flushing. */
        if (vloss_w > 0 && s->n_leaves > 0 && t->virtual_loss[leaf_id] > 0) {
            g->q_resume = qi;
            break;
        }

        /* Save leaf for deferred encoding */
        if (stored_append_leaf(s, t, &cb, leaf_id, path_buf, path_len, cache_ok,
                               n_leaf_legal >= 0 ? leaf_legal : NULL,
                               n_leaf_legal) < 0) return -1;
        /* Keep later descents in this batch off the path we just committed. */
        if (vloss_w > 0) tree_apply_vloss_path(t, path_buf, path_len);
    }
    if (interior_counts[0])
        __atomic_fetch_add(&g_interior_raw_value_selections, interior_counts[0], __ATOMIC_RELAXED);
    if (interior_counts[1])
        __atomic_fetch_add(&g_interior_puct_selections, interior_counts[1], __ATOMIC_RELAXED);

    /* Backprop terminals + propagate proven statuses upward. */
    for (int32_t ti = 0; ti < s->n_terminals; ti++) {
        const int32_t *tpath = s->term_path_flat + s->term_path_offset[ti];
        int32_t tlen = s->term_path_count[ti];
        tree_backprop(t, tpath, tlen, s->term_values[ti]);
        if (s->term_solved[ti] != SOLVED_UNKNOWN) {
            tree_mark_solved_and_propagate(t, tpath, tlen, s->term_solved[ti]);
        }
    }
    /* Reset terminal count since we've backpropped them */
    s->n_terminals = 0;
    s->term_path_flat_used = 0;

    /* Leaf cache on: encode, digest and look up leaf by leaf (rows compacted). */
    if (g->lec) {
        if (lec_encode_batch(s, g, old_n_leaves, enc_data) < 0) return -1;
        return s->n_leaves - old_n_leaves;
    }

    /* Parallel encoding */
    {
        const size_t row_bytes = enc_row_bytes(g->enc_form, g->n_extra_planes);
        int32_t n_to_encode = s->n_leaves - old_n_leaves;
        int32_t base = old_n_leaves;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_to_encode > 64)
#endif
        for (int32_t i = 0; i < n_to_encode; i++) {
            int32_t li = base + i;
            enc_row_into(&s->leaf_cboards[li], (unsigned char *)enc_data + (size_t)li * row_bytes,
                         g->enc_form, g->n_extra_planes, g->input_history_lc0_root);
            if (g->rel_data)
                cboard_compute_relations(&s->leaf_cboards[li],
                                         g->rel_data + (size_t)li * REL_ROW_BYTES);
        }
    }

    return s->n_leaves - old_n_leaves;
}

/* Run expand + backprop for all stored leaves using GPU eval results.
 * Pure C, no GIL needed. */
static void gss_finish_batch(
    TreeData *t, StoredPrepState *s,
    const float *pol_data, const float *wdl_data, int vloss_weight)
{
    for (int32_t li = 0; li < s->n_leaves; li++) {
        int32_t nid = s->leaf_ids[li];
        const int32_t *legal = s->legal_flat + s->legal_offset[li];
        int32_t n_legal = s->legal_count[li];
        const int32_t *path = s->path_flat + s->path_offset[li];
        int32_t path_len = s->path_count[li];
        const float *wdl = wdl_data + li * 3;
        double q = wdl_logits_to_q((double)wdl[0], (double)wdl[1], (double)wdl[2]);

        if (!__atomic_load_n(&t->expanded[nid], __ATOMIC_ACQUIRE) && n_legal > 0) {
            const float *logits = pol_data + li * 4672;
            double priors_stack[256];
            double *priors = (n_legal <= 256) ? priors_stack
                                               : (double *)malloc(n_legal * sizeof(double));
            if (priors) {
                for (int32_t j = 0; j < n_legal; j++)
                    priors[j] = (double)logits[legal[j]];
                softmax_inplace(priors, n_legal);
                tree_expand(t, nid, legal, priors, n_legal);
                if (priors != priors_stack) free(priors);
            }
        }

        /* Drop the in-flight penalty just before the real visit lands, so the
         * net effect of a pending leaf on its path is +1 visit, not +2. */
        if (vloss_weight > 0) tree_remove_vloss_path(t, path, path_len);
        tree_backprop(t, path, path_len, q);
        tree_set_raw_value(t, nid, q);
        tree_ht_insert(t, s->hashes[li], nid);
    }
}

/* Compact legal-policy variant: pol_bf16 is ordered exactly like
 * StoredPrepState.legal_flat, so leaf li starts at legal_offset[li] and has
 * legal_count[li] bfloat16 logits. WDL stays float32 for tablebase overrides.
 */
static void gss_finish_batch_legal_bf16(
    TreeData *t, StoredPrepState *s,
    const uint16_t *pol_bf16, const float *wdl_data, int vloss_weight)
{
    for (int32_t li = 0; li < s->n_leaves; li++) {
        int32_t nid = s->leaf_ids[li];
        const int32_t *legal = s->legal_flat + s->legal_offset[li];
        int32_t n_legal = s->legal_count[li];
        const int32_t *path = s->path_flat + s->path_offset[li];
        int32_t path_len = s->path_count[li];
        const float *wdl = wdl_data + li * 3;
        double q = wdl_logits_to_q((double)wdl[0], (double)wdl[1], (double)wdl[2]);

        if (!__atomic_load_n(&t->expanded[nid], __ATOMIC_ACQUIRE) && n_legal > 0) {
            const uint16_t *logits = pol_bf16 + s->legal_offset[li];
            double priors_stack[256];
            double *priors = (n_legal <= 256) ? priors_stack
                                               : (double *)malloc(n_legal * sizeof(double));
            if (priors) {
                for (int32_t j = 0; j < n_legal; j++)
                    priors[j] = (double)bf16_bits_to_float(logits[j]);
                softmax_inplace(priors, n_legal);
                tree_expand(t, nid, legal, priors, n_legal);
                if (priors != priors_stack) free(priors);
            }
        }

        /* Drop the in-flight penalty just before the real visit lands, so the
         * net effect of a pending leaf on its path is +1 visit, not +2. */
        if (vloss_weight > 0) tree_remove_vloss_path(t, path, path_len);
        tree_backprop(t, path, path_len, q);
        tree_set_raw_value(t, nid, q);
        tree_ht_insert(t, s->hashes[li], nid);
    }
}

/* Stored-state capacity for n_queries more queries, then the root CBoards
 * seeded into the cache. Shared by both round modes. Returns 0, or -1 on OOM
 * (a failed realloc stops the whole step so the caller sees OOM as -1
 * instead of corrupted writes). */
static int gss_ready_queries(TreeData *t, StoredPrepState *s, GumbelSimState *g, int32_t n_queries) {
    if (stored_ensure_cap(s, s->n_leaves + n_queries, s->n_terminals + n_queries) < 0) return -1;
    if (stored_ensure_legal_flat(s, s->legal_flat_used + n_queries * 40) < 0) return -1;
    if (stored_ensure_path_flat(s, s->path_flat_used + n_queries * 8) < 0) return -1;
    if (stored_ensure_term_path_flat(s, s->term_path_flat_used + n_queries * 8) < 0) return -1;

    /* Seed CBoard cache with roots for any new board indices */
    for (int32_t qi = 0; qi < n_queries; qi++) {
        int32_t rid = g->q_root_ids[qi];
        int32_t bi = g->q_board_idx[qi];
        if (rid >= 0 && rid < t->cb_slot_cap && t->cb_slot[rid] < 0)
            (void)tree_cb_store(t, rid, &g->root_cboards[bi]);
    }
    return 0;
}

/* gss_step for per-board rounds (start_gumbel_sims refuses it unless the
 * leaf target batch is 1). Each call sends one rep of every board that is
 * mid-round, after scoring and re-rounding the boards whose round's visits
 * are all back, and returns as soon as the batch holds a leaf -- the target
 * batch 1 rule. Returns as gss_step. */
static int32_t gss_step_per_board(TreeData *t, StoredPrepState *s, GumbelSimState *g, void *enc_data)
{
    for (;;) {
        int32_t n_queries;
        if (g->q_resume >= 0) {
            /* Finish the list a flush stopped before any board advances: its
             * boards' current reps are not all sent yet. */
            n_queries = g->q_pending_n;
        } else {
            gss_advance_boards(g, t);
            if (g->n_active == 0) {
                g->phase = 2;
                return 0;
            }
            n_queries = gss_build_queries_per_board(g);
            if (n_queries < 0) return -1;
            g->q_pending_n = n_queries;
        }
        if (n_queries == 0) {
            /* Every active board's round just ran out of budget: score them
             * on the next pass. */
            g->q_resume = -1;
            continue;
        }
        if (gss_ready_queries(t, s, g, n_queries) < 0) return -1;
        if (gss_prepare_batch(t, s, g, n_queries, enc_data) < 0) return -1;
        if (s->n_leaves > 0) return s->n_leaves;
        /* Only terminals and transposition reuses, which prepare_batch has
         * already backed up: send the next reps. (A flush cursor implies a
         * pending leaf, so it cannot be set here; clear it rather than spin.) */
        g->q_resume = -1;
    }
}

/* Leaf li's logit for its j-th legal move: from the cache for a hit, else from
 * its row of the dense (4672-wide) or compact legal-bf16 policy. */
static inline float lec_leaf_logit(const StoredPrepState *s, int32_t li, int32_t r, int32_t j,
                                   const int32_t *legal, const float *pol_dense,
                                   const uint16_t *pol_bf16) {
    if (r < 0) return s->hit_logits[s->legal_offset[li] + j];
    if (pol_bf16) return bf16_bits_to_float(pol_bf16[s->row_legal_offset[r] + j]);
    return pol_dense[(size_t)r * GSS_POLICY_SIZE + (size_t)legal[j]];
}

/* gss_finish_batch / gss_finish_batch_legal_bf16 with the leaf cache on: the
 * same expand + backup, leaf by leaf in the same order and with the same
 * arithmetic (float logit -> double -> softmax), reading a hit's output from
 * the cache and a row's from the evaluator (pol_dense or pol_bf16, and wdl,
 * indexed by row). Each row of a cacheable leaf is then inserted. With no rows
 * (every leaf a hit) the evaluator arrays are never read and may be NULL. */
static void gss_finish_batch_mapped(TreeData *t, StoredPrepState *s, GumbelSimState *g,
                                    const float *pol_dense, const uint16_t *pol_bf16,
                                    const float *wdl_data) {
    LeafEvalCacheObject *c = g->lec;
    const int vloss_weight = g->sel.vloss_weight;
    uint64_t n_inserts = 0, n_evictions = 0;
    float insert_logits[LEC_MAX_LEGAL];
    for (int32_t li = 0; li < s->n_leaves; li++) {
        int32_t nid = s->leaf_ids[li];
        const int32_t *legal = s->legal_flat + s->legal_offset[li];
        int32_t n_legal = s->legal_count[li];
        const int32_t *path = s->path_flat + s->path_offset[li];
        int32_t path_len = s->path_count[li];
        const int32_t r = s->row_of[li];
        const float *wdl = (r < 0) ? s->hit_wdl + (size_t)li * 3 : wdl_data + (size_t)r * 3;
        double q = wdl_logits_to_q((double)wdl[0], (double)wdl[1], (double)wdl[2]);

        if (!__atomic_load_n(&t->expanded[nid], __ATOMIC_ACQUIRE) && n_legal > 0) {
            double priors_stack[256];
            double *priors = (n_legal <= 256) ? priors_stack
                                               : (double *)malloc(n_legal * sizeof(double));
            if (priors) {
                for (int32_t j = 0; j < n_legal; j++)
                    priors[j] = (double)lec_leaf_logit(s, li, r, j, legal, pol_dense, pol_bf16);
                softmax_inplace(priors, n_legal);
                tree_expand(t, nid, legal, priors, n_legal);
                if (priors != priors_stack) free(priors);
            }
        }

        if (vloss_weight > 0) tree_remove_vloss_path(t, path, path_len);
        tree_backprop(t, path, path_len, q);
        tree_set_raw_value(t, nid, q);
        tree_ht_insert(t, s->hashes[li], nid);

        if (r >= 0 && s->lec_state[li] == LEC_LEAF_MISS) {
            for (int32_t j = 0; j < n_legal; j++)
                insert_logits[j] = lec_leaf_logit(s, li, r, j, legal, pol_dense, pol_bf16);
            int evicted = 0;
            pthread_mutex_lock(&c->lock);
            n_inserts += (uint64_t)lec_insert_locked(c, g->lec_token, s->lec_key + (size_t)li * 4,
                                                     n_legal, insert_logits, wdl, &evicted);
            pthread_mutex_unlock(&c->lock);
            n_evictions += (uint64_t)evicted;
        }
    }
    lec_bump(&g_lec_inserts, n_inserts);
    lec_bump(&g_lec_evictions, n_evictions);
}

/* Empty the pending batch after it was backed up. */
static inline void stored_reset_batch(StoredPrepState *s) {
    s->n_leaves = 0;
    s->n_terminals = 0;
    s->legal_flat_used = 0;
    s->path_flat_used = 0;
    s->term_path_flat_used = 0;
    s->n_rows = 0;
    s->row_legal_used = 0;
}

/* Rows of the pending batch (what the evaluator answers), and a row's leaf.
 * Without the leaf cache the two coincide. */
static inline int32_t stored_rows(const StoredPrepState *s, const GumbelSimState *g) {
    return g->lec ? s->n_rows : s->n_leaves;
}

static inline int32_t stored_row_leaf(const StoredPrepState *s, const GumbelSimState *g,
                                      int32_t row) {
    return g->lec ? s->leaf_of_row[row] : row;
}

/* Core simulation loop: build queries → prepare → return for GPU eval,
 * or do scoring/halving and continue to next round.
 * Returns number of leaves needing eval (>0), or 0 if simulation is done. */
static int32_t gss_step(TreeData *t, StoredPrepState *s, GumbelSimState *g, void *enc_data)
{
    if (g->per_board_rounds) return gss_step_per_board(t, s, g, enc_data);

    /* Accumulate leaves across multiple reps before returning for GPU eval:
     * reduces Python↔C round trips at the cost of slightly staler tree state
     * on later leaves in the batch. Driven by g->target_batch (set by
     * start_gumbel_sims); fall back to GSS_GPU_BATCH when unset. */
    int32_t target_batch = (g->target_batch > 0) ? g->target_batch : GSS_GPU_BATCH;

    for (;;) {
        /* Build queries for one rep at a time. When a duplicate-leaf flush
         * stopped mid-list last time, resume that same list instead of
         * advancing the rep cursor. */
        int32_t n_queries;
        if (g->q_resume >= 0) {
            n_queries = g->q_pending_n;
        } else {
            n_queries = gss_build_queries(g);
            if (n_queries < 0) return -1;
            g->q_pending_n = n_queries;
        }

        if (n_queries > 0) {
            if (gss_ready_queries(t, s, g, n_queries) < 0) return -1;

            if (gss_prepare_batch(t, s, g, n_queries, enc_data) < 0) return -1;

            /* A duplicate-leaf flush stopped mid-list: the remaining queries
             * need the pending evals to have landed before they can produce
             * new information, so return now and resume from q_resume. */
            if (g->q_resume >= 0) {
                if (s->n_leaves > 0) return s->n_leaves;
                /* Unreachable in practice (a collision implies a pending leaf);
                 * clear the cursor rather than spin. */
                g->q_resume = -1;
            }

            /* Accumulate more leaves before returning, unless:
             * - We've hit the target batch size
             * - Buffer is getting full
             * - No more reps to build */
            if (s->n_leaves >= target_batch ||
                s->n_leaves + n_queries * 2 > g->enc_capacity ||
                g->current_rep >= g->max_reps) {
                if (s->n_leaves > 0) {
                    return s->n_leaves;
                }
            }
            continue;
        }

        /* Reps exhausted for this round — flush any accumulated leaves first */
        if (s->n_leaves > 0) {
            return s->n_leaves;
        }

        /* Do scoring and halving */
        gss_score_and_halve(g, t);

        /* Start next halving round */
        if (gss_begin_round(g, t) == 0) {
            g->phase = 2;
            return 0;
        }
    }
}

typedef struct {
    PyObject_HEAD
    TreeData tree;
    StoredPrepState stored;
    GumbelSimState gsim;
    /* The eval seam. NULL until set_value_provider() succeeds; every read of
     * "which provider is live" goes through THESE fields, so the answer comes
     * from the consumer's own state rather than from the argument a caller
     * passed in and might not have had applied. */
    const CaeValueProvider *value_provider;
    void *value_provider_ctx;
    /* The capsule the provider came from, kept for the typed exception it
     * carries. Module-lifetime storage in the publishing extension. */
    const CaeValueProviderExport *value_provider_export;
    /* REPETITION_DRAW_* for Gumbel and PUCT (set_repetition_rule). Object
     * configuration, not tree state: survives reset()/reset_compact(). */
    int repetition_rule;
    /* Root-parallel Gumbel starts PUCT one move below the search root.
     * A line back to the actual root must still count as an in-tree cycle. */
    int puct_root_offset;
    /* The root (node id, and the root board: absolute ply and game history)
     * whose subtree holds no twofold DRAW mark that
     * tree_invalidate_pre_root_twofold would revert; rep_clean_root -1 for
     * none. See rep_clean_forget. Lets invalidate_repetition_draws skip the
     * walk for a root that has not moved (the UCI loop calls it on every
     * chunk). */
    int32_t rep_clean_root;
    CBoard rep_clean_cb;
    /* Subtree walks invalidate_repetition_draws has run (skips not counted).
     * Diagnostic only: the tests read it to see which calls walked. */
    int64_t rep_walks;
} MCTSTreeObject;

/* In-tree twofold rule (#1581): when may a reused root skip the walk?
 *
 * After tree_invalidate_pre_root_twofold(R) the subtree of R holds no visited
 * twofold DRAW leaf that is pre-root relative to R. An in-tree-rule Gumbel
 * search whose only root is R keeps it that way: it terminal-tests every leaf
 * against R's ply, so each mark it adds is an in-tree twofold under R, and a
 * leaf that carried an older mark but is no twofold under R is evaluated and
 * expanded rather than backed up as a draw (the walk never touches an expanded
 * node). So while every visit and mark added since came from such searches, a
 * second walk on R would revert nothing. rep_clean_root records that R.
 *
 * Everything else that can add a visit or a solved mark forgets it: a Gumbel
 * search on another root, on several roots or under the legacy rule; the PUCT
 * descents, which may start at a candidate node; backprop and leaf
 * integration called from Python; mark_solved_path. So does anything that
 * renumbers nodes (reset, reset_compact, compact_to_subtree). (mark_tb_solved
 * does not need to: it marks leaves of the running search, which
 * gss_finish_batch expands, and the walk reverts only unexpanded leaves.) A
 * root that moved, or the same id at another ply or with another game
 * history, never matches, so it is walked. */
static inline void rep_clean_forget(MCTSTreeObject *self) {
    self->rep_clean_root = -1;
}

static inline void rep_clean_set(MCTSTreeObject *self, int32_t rid, const CBoard *cb) {
    self->rep_clean_root = rid;
    self->rep_clean_cb = *cb;
}

/* Whether rid searched from root board cb is the clean root: same node, same
 * absolute ply (the in-tree test reads it) and same history (the walk's
 * repetition test reads it). */
static inline int rep_clean_matches(const MCTSTreeObject *self, int32_t rid,
                                    const CBoard *cb) {
    return rid >= 0 && rid == self->rep_clean_root &&
           self->rep_clean_cb.ply == cb->ply &&
           cboard_context_match(&self->rep_clean_cb, cb, 1);
}

/* start_gumbel_sims: keep or set the clean root for the search starting now. A
 * single in-tree root that is the clean root keeps it. A single in-tree root
 * with no visited child becomes it: the walk visits only children with N > 0,
 * so it would revert nothing there (a fresh root, e.g. after add_root). */
static void rep_clean_note_gumbel_search(MCTSTreeObject *self,
                                         const GumbelSimState *g) {
    const TreeData *t = &self->tree;
    int32_t rid = (g->n_boards == 1) ? g->root_ids[0] : -1;
    if (self->repetition_rule != REPETITION_DRAW_IN_TREE_TWOFOLD ||
        rid < 0 || rid >= t->node_count) {
        rep_clean_forget(self);
        return;
    }
    if (rep_clean_matches(self, rid, &g->root_cboards[0])) return;
    if (t->expanded[rid]) {
        const int32_t off = t->children_offset[rid];
        for (int32_t j = 0; j < t->num_children[rid]; j++) {
            if (t->N[t->child_node[off + j]] > 0) {
                rep_clean_forget(self);
                return;
            }
        }
    }
    rep_clean_set(self, rid, &g->root_cboards[0]);
}


static void stored_free(StoredPrepState *s) {
    free(s->leaf_ids); free(s->hashes); free(s->leaf_cboards);
    free(s->legal_flat); free(s->legal_offset); free(s->legal_count);
    free(s->path_flat); free(s->path_offset); free(s->path_count);
    free(s->term_path_flat); free(s->term_path_offset); free(s->term_path_count);
    free(s->term_values); free(s->term_solved);
    free(s->row_of); free(s->leaf_of_row); free(s->row_legal_offset);
    free(s->lec_state); free(s->lec_key); free(s->hit_wdl); free(s->hit_logits);
    memset(s, 0, sizeof(*s));
}

static int stored_ensure_cap(StoredPrepState *s, int32_t leaf_cap, int32_t term_cap) {
    /* Commit each realloc only on success so OOM mid-growth leaves s->*
     * pointing at the previous (still-valid) buffers. */
    #define SGROW(field, type, cap) do { \
        type *_p = (type *)realloc(s->field, (cap) * sizeof(type)); \
        if (!_p) return -1; \
        s->field = _p; \
    } while (0)

    if (leaf_cap > s->cap) {
        SGROW(leaf_ids,     int32_t,  leaf_cap);
        SGROW(hashes,       uint64_t, leaf_cap);
        SGROW(leaf_cboards, CBoard,   leaf_cap);
        SGROW(legal_offset, int32_t,  leaf_cap);
        SGROW(legal_count,  int32_t,  leaf_cap);
        SGROW(path_offset,  int32_t,  leaf_cap);
        SGROW(path_count,   int32_t,  leaf_cap);
        s->cap = leaf_cap;
    }
    if (term_cap > s->term_cap) {
        SGROW(term_path_offset, int32_t, term_cap);
        SGROW(term_path_count,  int32_t, term_cap);
        SGROW(term_values,      double,  term_cap);
        SGROW(term_solved,      int8_t,  term_cap);
        s->term_cap = term_cap;
    }
    #undef SGROW
    return 0;
}

/* Grow a flat int32 buffer to `needed` with amortized 2x expansion.
 * Returns 0 on success, -1 on OOM. */
static int flat_buffer_grow(int32_t **buf, int32_t *cap, int32_t needed) {
    if (needed <= *cap) return 0;
    int32_t new_cap = (needed > *cap * 2) ? needed : *cap * 2;
    int32_t *p = (int32_t *)realloc(*buf, new_cap * sizeof(int32_t));
    if (!p) return -1;
    *buf = p;
    *cap = new_cap;
    return 0;
}

static int stored_ensure_legal_flat(StoredPrepState *s, int32_t needed) {
    return flat_buffer_grow(&s->legal_flat, &s->legal_flat_cap, needed);
}

static int stored_ensure_path_flat(StoredPrepState *s, int32_t needed) {
    return flat_buffer_grow(&s->path_flat, &s->path_flat_cap, needed);
}

static int stored_ensure_term_path_flat(StoredPrepState *s, int32_t needed) {
    return flat_buffer_grow(&s->term_path_flat, &s->term_path_flat_cap, needed);
}

/* Append one leaf to the stored prep state: record its CBoard, legal moves,
 * and search path into flat buffers, optionally cache the CBoard on the tree,
 * and bump n_leaves. Returns the leaf's slot index (pre-increment).
 *
 * `legal` (n_legal entries), when non-NULL, MUST be
 * cboard_legal_move_indices(cb, ..., unsorted) -- the list the caller already
 * generated for this exact board; NULL generates it here. */
static inline int32_t stored_append_leaf(StoredPrepState *s, TreeData *t,
                                         const CBoard *cb, int32_t leaf_id,
                                         const int32_t *path_buf, int32_t path_len,
                                         int cache_ok,
                                         const int *legal, int n_legal) {
    /* Compute legals into stack buffer first so we can grow capacity before
     * committing anything to s->*. On OOM, return -1 with s unchanged. */
    int local[256];
    const int *indices = legal;
    int count = n_legal;
    if (!indices) {
        count = cboard_legal_move_indices(cb, local, /*sorted=*/0);
        indices = local;
    }

    if (stored_ensure_legal_flat(s, s->legal_flat_used + count) < 0) return -1;
    if (stored_ensure_path_flat(s, s->path_flat_used + path_len) < 0) return -1;

    int32_t li = s->n_leaves;
    s->leaf_cboards[li] = *cb;
    s->leaf_ids[li] = leaf_id;
    /* Transposition key, not the repetition hash — must match what
     * gss_prepare_batch probes with (audit W1). */
    s->hashes[li] = cboard_transposition_key(cb);

    s->legal_offset[li] = s->legal_flat_used;
    s->legal_count[li] = count;
    for (int32_t j = 0; j < count; j++)
        s->legal_flat[s->legal_flat_used + j] = indices[j];
    s->legal_flat_used += count;

    s->path_offset[li] = s->path_flat_used;
    s->path_count[li] = path_len;
    memcpy(s->path_flat + s->path_flat_used, path_buf, path_len * sizeof(int32_t));
    s->path_flat_used += path_len;

    if (cache_ok) tree_cb_cache_put(t, leaf_id, cb);

    s->n_leaves++;
    return li;
}

/* In-tree twofold rule under tree reuse (#1581).
 *
 * A twofold DRAW mark is only valid relative to the root it was computed
 * under: when the game advances and a carried subtree becomes the new root, a
 * leaf whose earlier occurrence now lies BEFORE the new root is no longer a
 * draw under REPETITION_DRAW_IN_TREE_TWOFOLD. LC0 reverts such terminals; so
 * does this. For each unexpanded SOLVED_DRAW leaf that is a twofold by the legacy rule but
 * not by the in-tree rule under this root (tablebase and other draws are left
 * alone):
 *   - subtracts its visits (and its W, alternating sign) from every ancestor up
 *     to and including root, then zeroes its N/W and clears its solved mark,
 *     so the next visit evaluates it like any other new leaf;
 *   - re-resolves each ancestor that carried a solved mark from its children
 *     (post-order, so the propagation is recomputed bottom-up). This can only
 *     drop a proof, never invent one; a tablebase proof on such an ancestor is
 *     dropped with it (safe direction).
 * Twofold leaves are never network-evaluated (terminal on first visit), so
 * their W is exactly 0 and the visit revert leaves every ancestor's W intact.
 *
 * It runs on the clock of the first search after a move, so it does not replay
 * the whole kept tree (0.4 us a visit: 0.2 s after a long think):
 *   - no reversible move leads into the root: nothing before it can come back;
 *   - only lines to a visited, unexpanded DRAW leaf are replayed. A scan of the
 *     solved marks finds those leaves, and `line` marks them and their
 *     ancestors up to root (a parent's id is below its child's). Not where the
 *     subtree is a small part of the tree (many games in one tree): there the
 *     scan would cost more than it saves;
 *   - a line ends where the reversible run of moves starts at or after the
 *     root: below it no position from before the root can come back.
 * Caller holds the GIL with no walker running. Returns leaves cleared, or -1
 * on allocation failure (tree untouched). */
typedef struct { int32_t node; int32_t next_child; int8_t changed; } RepInvFrame;

/* Set line[k] (zeroed by the caller) for the visited, unexpanded DRAW leaves
 * with an id above root's and for their ancestors down to root. A leaf of
 * another subtree marks nodes that a walk from root never meets. */
static void rep_mark_draw_lines(const TreeData *t, int32_t root, uint8_t *line) {
    const int32_t n = t->node_count;
    for (int32_t i = root + 1; i < n; i++) {
        const int8_t *hit = (const int8_t *)memchr(t->solved + i, SOLVED_DRAW, (size_t)(n - i));
        if (!hit) return;
        i = (int32_t)(hit - t->solved);
        if (t->expanded[i] || t->N[i] <= 0) continue;
        for (int32_t k = i; k > root && !line[k]; k = t->parent[k]) line[k] = 1;
    }
}

static int64_t tree_invalidate_pre_root_twofold(TreeData *t, int32_t root,
                                                const CBoard *root_cb) {
    if (root < 0 || root >= t->node_count) return 0;
    if (root_cb->hash_stack_len == 0) return 0;
    const int root_ply = (int)root_cb->ply;
    uint8_t *line = NULL;                       /* NULL: replay every line */
    if (t->node_count / 2048 <= t->N[root])     /* the scan reads 2 KB a kept visit at most */
        line = (uint8_t *)calloc((size_t)t->node_count, 1);
    if (line) rep_mark_draw_lines(t, root, line);
    CBoard *boards = (CBoard *)malloc((size_t)(MCTS_MAX_PATH + 1) * sizeof(CBoard));
    RepInvFrame *st = (RepInvFrame *)malloc((size_t)(MCTS_MAX_PATH + 1) * sizeof(RepInvFrame));
    if (!boards || !st) { free(boards); free(st); free(line); return -1; }
    int64_t cleared = 0;
    int depth = 0;
    boards[0] = *root_cb;
    st[0].node = root; st[0].next_child = 0; st[0].changed = 0;
    while (depth >= 0) {
        RepInvFrame *f = &st[depth];
        int32_t node = f->node;
        if (t->expanded[node] && f->next_child < t->num_children[node] &&
            depth < MCTS_MAX_PATH) {
            int32_t j = f->next_child++;
            int32_t off = t->children_offset[node];
            int32_t cid = t->child_node[off + j];
            int32_t n = t->N[cid];
            if (n <= 0 || (line && !line[cid])) continue;
            boards[depth + 1] = boards[depth];
            cboard_push_index(&boards[depth + 1], t->child_action[off + j]);
            if ((int)boards[depth + 1].ply - boards[depth + 1].hash_stack_len >= root_ply)
                continue;
            if (!t->expanded[cid]) {
                double q;
                int8_t ts;
                if (t->solved[cid] == SOLVED_DRAW &&
                    cboard_is_repetition(&boards[depth + 1]) &&
                    !cboard_search_terminal_rule(&boards[depth + 1],
                                                 REPETITION_DRAW_IN_TREE_TWOFOLD,
                                                 root_ply, &q, &ts)) {
                    double w = t->W[cid];
                    double sign = -1.0;
                    for (int d = depth; d >= 0; d--) {
                        int32_t a = st[d].node;
                        t->N[a] -= n;
                        if (t->N[a] < 0) t->N[a] = 0;
                        t->W[a] -= sign * w;
                        sign = -sign;
                        st[d].changed = 1;
                    }
                    t->N[cid] = 0;
                    t->W[cid] = 0.0;
                    t->solved[cid] = SOLVED_UNKNOWN;
                    cleared++;
                }
                continue;
            }
            depth++;
            st[depth].node = cid; st[depth].next_child = 0; st[depth].changed = 0;
        } else {
            if (f->changed && t->solved[node] != SOLVED_UNKNOWN)
                t->solved[node] = tree_resolve_from_children(t, node);
            depth--;
        }
    }
    free(boards);
    free(st);
    free(line);
    return cleared;
}

static void MCTSTree_drop_value_provider(MCTSTreeObject *self) {
    cae_value_destroy(self->value_provider, self->value_provider_ctx);
    self->value_provider = NULL;
    self->value_provider_ctx = NULL;
    self->value_provider_export = NULL;
}

static void MCTSTree_dealloc(MCTSTreeObject *self) {
    MCTSTree_drop_value_provider(self);
    gss_free(&self->gsim);
    stored_free(&self->stored);
    tree_free(&self->tree);
    Py_TYPE(self)->tp_free((PyObject *)self);
}


static int MCTSTree_init(MCTSTreeObject *self, PyObject *args, PyObject *kwds) {
    (void)args;
    (void)kwds;
    memset(&self->stored, 0, sizeof(self->stored));
    /* ⚑ __init__ can legally be called a second time on a live object, so the
     * provider is RELEASED here rather than simply overwritten — assigning NULL
     * over a live ctx drops the last reference to a 62 MB mapping without
     * unmapping it. */
    MCTSTree_drop_value_provider(self);
    self->repetition_rule = REPETITION_DRAW_ANY_TWOFOLD;
    self->puct_root_offset = 0;
    rep_clean_forget(self);
    self->rep_walks = 0;
    if (tree_init(&self->tree) < 0) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate MCTS tree");
        return -1;
    }
    return 0;
}


/* add_root(N, W[, CBoard]) -> int (root node id) */
static PyObject *MCTSTree_add_root(MCTSTreeObject *self, PyObject *args) {
    int N;
    double W;
    PyObject *board_obj = Py_None;
    if (!PyArg_ParseTuple(args, "id|O", &N, &W, &board_obj))
        return NULL;
    const CBoard *cb = NULL;
    if (board_obj != Py_None) {
        if (ensure_cboard_type() < 0) return NULL;
        if (Py_TYPE(board_obj) != _cached_cboard_type) {
            PyErr_SetString(PyExc_TypeError, "board must be a CBoard");
            return NULL;
        }
        cb = &((PyCBoard *)board_obj)->board;
        if (tree_ensure_cb_cache(&self->tree, self->tree.node_count + 1) < 0)
            return PyErr_NoMemory();
    }

    int32_t id = tree_add_node(&self->tree, -1, -1, 1.0);
    if (id < 0) {
        PyErr_SetString(PyExc_MemoryError, "Failed to add root node");
        return NULL;
    }
    __atomic_store_n(&self->tree.N[id], N, __ATOMIC_RELAXED);
    atomic_store_double(&self->tree.W[id], W);
    if (cb && tree_cb_store(&self->tree, id, cb) < 0) {
        /* Roll the root back out: a bound-less root left behind would leak a
         * node and later bind to whatever context searches it first. */
        self->tree.node_count = id;
        return PyErr_NoMemory();
    }
    return PyLong_FromLong(id);
}


/* expand(node_id, actions_array, priors_array) -> None
 * actions: int32 numpy array, priors: float64 numpy array */
static PyObject *MCTSTree_expand(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    PyObject *actions_obj, *priors_obj;
    if (!PyArg_ParseTuple(args, "iOO", &node_id, &actions_obj, &priors_obj))
        return NULL;

    PyArrayObject *actions_arr = FROMANY_1D(actions_obj, NPY_INT32);
    PyArrayObject *priors_arr = FROMANY_1D(priors_obj, NPY_FLOAT64);

    if (!actions_arr || !priors_arr) {
        Py_XDECREF(actions_arr);
        Py_XDECREF(priors_arr);
        return NULL;
    }

    int32_t n = (int32_t)PyArray_SIZE(actions_arr);
    if (n != (int32_t)PyArray_SIZE(priors_arr)) {
        PyErr_SetString(PyExc_ValueError, "actions and priors must have same length");
        Py_DECREF(actions_arr);
        Py_DECREF(priors_arr);
        return NULL;
    }

    const int32_t *act = (const int32_t *)PyArray_DATA(actions_arr);
    const double *pri = (const double *)PyArray_DATA(priors_arr);
    if (!validate_node_id(&self->tree, node_id, "node_id") ||
        !validate_policy_indices(act, n)) {
        Py_DECREF(actions_arr);
        Py_DECREF(priors_arr);
        return NULL;
    }

    if (tree_expand(&self->tree, (int32_t)node_id, act, pri, n) < 0) {
        PyErr_SetString(PyExc_MemoryError, "Failed to expand node");
        Py_DECREF(actions_arr);
        Py_DECREF(priors_arr);
        return NULL;
    }

    Py_DECREF(actions_arr);
    Py_DECREF(priors_arr);
    Py_RETURN_NONE;
}


/*
 * select_leaves(root_ids, c_puct, fpu_at_root, fpu_reduction)
 *   -> list of (leaf_node_id, [action_path from root to leaf])
 *
 * One leaf per root. Caller uses action_path to build the chess.Board.
 */
static PyObject *MCTSTree_select_leaves(MCTSTreeObject *self, PyObject *args) {
    PyObject *root_ids_obj;
    double c_puct, fpu_at_root, fpu_reduction;
    if (!PyArg_ParseTuple(args, "Oddd", &root_ids_obj, &c_puct, &fpu_at_root, &fpu_reduction))
        return NULL;
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */

    PyArrayObject *root_ids_arr = FROMANY_1D(root_ids_obj, NPY_INT32);
    if (!root_ids_arr) return NULL;

    int32_t n_roots = (int32_t)PyArray_SIZE(root_ids_arr);
    const int32_t *root_ids = (const int32_t *)PyArray_DATA(root_ids_arr);

    int32_t path_buf[MCTS_MAX_PATH];

    PyObject *result = PyList_New(n_roots);
    if (!result) {
        Py_DECREF(root_ids_arr);
        return NULL;
    }

    for (int32_t i = 0; i < n_roots; i++) {
        int32_t root_id = root_ids[i];
        if (!validate_node_id(&self->tree, root_id, "root_id")) {
            Py_DECREF(result);
            Py_DECREF(root_ids_arr);
            return NULL;
        }
        int32_t path_len = tree_select_leaf(&self->tree, root_id,
                                             c_puct, fpu_at_root, fpu_reduction,
                                             0, VLOSS_MODE_LEGACY,
                                             path_buf, MCTS_MAX_PATH);

        int32_t leaf_id = path_buf[path_len - 1];

        /* Build action path from root to leaf */
        int32_t action_buf[MCTS_MAX_PATH];
        int32_t action_len = tree_action_path(&self->tree, leaf_id, action_buf, MCTS_MAX_PATH);
        if (action_len < 0) action_len = 0;

        /* Build Python tuple: (leaf_id, path_as_int32_array, node_path_as_int32_array) */
        npy_intp dims[1] = {action_len};
        PyObject *action_path = PyArray_SimpleNew(1, dims, NPY_INT32);
        if (action_path) {
            memcpy(PyArray_DATA((PyArrayObject *)action_path),
                   action_buf, action_len * sizeof(int32_t));
        }

        npy_intp pdims[1] = {path_len};
        PyObject *node_path = PyArray_SimpleNew(1, pdims, NPY_INT32);
        if (node_path) {
            memcpy(PyArray_DATA((PyArrayObject *)node_path),
                   path_buf, path_len * sizeof(int32_t));
        }

        PyObject *is_exp = self->tree.expanded[leaf_id] ? Py_True : Py_False;
        Py_INCREF(is_exp);
        PyObject *leaf_id_obj = PyLong_FromLong(leaf_id);
        PyObject *tup = PyTuple_Pack(4,
            leaf_id_obj,
            action_path ? action_path : Py_None,
            node_path ? node_path : Py_None,
            is_exp);
        Py_XDECREF(leaf_id_obj);
        Py_XDECREF(action_path);
        Py_XDECREF(node_path);
        Py_DECREF(is_exp);

        PyList_SET_ITEM(result, i, tup);
    }

    Py_DECREF(root_ids_arr);
    return result;
}


/* backprop(node_path, value) -> None
 * node_path: int32 numpy array of node ids from root to leaf.
 * value: float, from leaf's perspective. */
static PyObject *MCTSTree_backprop(MCTSTreeObject *self, PyObject *args) {
    PyObject *path_obj;
    double value;
    if (!PyArg_ParseTuple(args, "Od", &path_obj, &value))
        return NULL;
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */

    PyArrayObject *path_arr = FROMANY_1D(path_obj, NPY_INT32);
    if (!path_arr) return NULL;

    int32_t path_len = (int32_t)PyArray_SIZE(path_arr);
    const int32_t *path = (const int32_t *)PyArray_DATA(path_arr);

    if (!validate_node_path(&self->tree, path, path_len)) {
        Py_DECREF(path_arr);
        return NULL;
    }

    tree_backprop(&self->tree, path, path_len, value);

    Py_DECREF(path_arr);
    Py_RETURN_NONE;
}


/* ================================================================
 * Walker-pool reentrant API (Phase 5) -- TEST-ONLY ORACLES since #1786
 *
 * The Python walker pool that drove these was deleted (#1786); no
 * production path calls them. They are kept deliberately as the
 * one-simulation-at-a-time reference the tests compare the production
 * descents against: `batch_descend_puct(N)` == N x `walker_descend_puct`
 * (tests/test_batch_descend_puct.py), forced collapse, solved propagation,
 * history encoding, the repetition-draw rule, RPG policy temperature and
 * vloss release. Do not delete them without first re-basing those oracles,
 * and do not add a production caller without a new review: they are not in
 * ext_check's required-method list, so a build without them would still
 * pass the startup gate.
 *
 * Each walker thread drove ONE simulation at a time:
 *     leaf, path, legal, terminal_q = tree.walker_descend_puct(...)
 *     if terminal_q is None:
 *         pol, wdl = evaluator.evaluate_encoded(enc_buf)
 *         tree.walker_integrate_leaf(path, legal, pol, wdl, vloss_weight)
 *     else:
 *         tree.backprop(path, terminal_q)
 *
 * Safe for concurrent callers against the same tree provided:
 *   - tree.reserve(cap) called upfront so tree_grow_nodes cannot realloc
 *   - All concurrent callers pass the same vloss_weight (semantic mismatch
 *     between walkers is a design bug, not a crash; checked at your level)
 * ================================================================ */

/* walker_descend_puct(root_id, root_cboard, c_puct, fpu_root, fpu_reduction,
 *                     vloss_weight, enc_out[, rel_out, input_history_mode])
 *   -> (leaf_id, node_path: int32[], legal: int32[], terminal_q: float | None)
 *
 * Descends from root using PUCT with virtual loss, replays moves on a fresh
 * CBoard, and either:
 *   - returns terminal_q set to the leaf's terminal value (no vloss applied,
 *     no encoding performed — caller just backprops) OR
 *   - applies vloss along path[1:], encodes the leaf into enc_out[0], and
 *     returns terminal_q = None plus the legal-move indices at the leaf.
 *
 * enc_out must be writable float32 (>=1, registered_planes, 8, 8). Only
 * enc_out[0] is written. */
static PyObject *walker_descend_puct(MCTSTreeObject *self, PyObject *args, int with_tb) {
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */
    int root_id;
    PyObject *root_cb_obj, *enc_obj;
    PyObject *rel_obj = Py_None;
    double c_puct, fpu_root, fpu_reduction;
    int vloss_weight;
    int input_history_mode = 0;
    int tb_max_pieces = 0;
    if (with_tb) {
        if (!PyArg_ParseTuple(args, "iOdddiOi|Oi",
                              &root_id, &root_cb_obj,
                              &c_puct, &fpu_root, &fpu_reduction,
                              &vloss_weight, &enc_obj, &tb_max_pieces,
                              &rel_obj, &input_history_mode))
            return NULL;
        if (tb_max_pieces < 1 || tb_max_pieces > 7) {
            PyErr_SetString(PyExc_ValueError, "tb_max_pieces must be between 1 and 7");
            return NULL;
        }
    } else if (!PyArg_ParseTuple(args, "iOdddiO|Oi",
                          &root_id, &root_cb_obj,
                          &c_puct, &fpu_root, &fpu_reduction,
                          &vloss_weight, &enc_obj, &rel_obj, &input_history_mode))
        return NULL;
    if (input_history_mode < 0 || input_history_mode > 2) {
        PyErr_SetString(PyExc_ValueError, "input_history_mode must be 0, 1 or 2");
        return NULL;
    }

    TreeData *t = &self->tree;
    if (root_id < 0 || root_id >= t->node_count) {
        PyErr_SetString(PyExc_ValueError, "root_id out of range");
        return NULL;
    }

    /* Type-check the CBoard without adding a reference (we only read). */
    if (ensure_cboard_type() < 0) return NULL;
    PyTypeObject *cb_type = _cached_cboard_type;
    if (Py_TYPE(root_cb_obj) != cb_type) {
        PyErr_SetString(PyExc_TypeError, "root_cboard must be a CBoard");
        return NULL;
    }
    const CBoard *root_cb = &((PyCBoard *)root_cb_obj)->board;
    const int rep_rule = self->repetition_rule;
    const int root_ply = (int)root_cb->ply - self->puct_root_offset;

    PyArrayObject *enc_arr = FROMANY_4D_RW(enc_obj, NPY_FLOAT32);
    if (!enc_arr) return NULL;
    if (PyArray_DIM(enc_arr, 0) < 1 ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(enc_arr, 1) - 112) ||
        PyArray_DIM(enc_arr, 2) != 8 ||
        PyArray_DIM(enc_arr, 3) != 8) {
        Py_DECREF(enc_arr);
        PyErr_SetString(PyExc_ValueError, "enc_out must have a registered plane count (>=1, planes, 8, 8) float32");
        return NULL;
    }
    int enc_n_extra = (int)PyArray_DIM(enc_arr, 1) - 112;
    float *enc_data = (float *)PyArray_DATA(enc_arr);
    PyArrayObject *rel_arr = NULL;
    uint8_t *rel_data = NULL;
    if (!parse_relations_buffer(rel_obj, 1, &rel_arr, &rel_data)) {
        Py_DECREF(enc_arr);
        return NULL;
    }

    /* Descend. */
    int32_t path_buf[MCTS_MAX_PATH];
    int32_t path_len = tree_select_leaf(t, root_id, c_puct, fpu_root, fpu_reduction,
                                        vloss_weight, VLOSS_MODE_LEGACY,
                                        path_buf, MCTS_MAX_PATH);
    int32_t leaf_id = path_buf[path_len - 1];

    /* Replay moves root → leaf by walking parent pointers and reversing. */
    int32_t actions[MCTS_MAX_PATH];
    int32_t n_actions = 0;
    {
        int32_t nid = leaf_id;
        while (nid != root_id && t->parent[nid] >= 0 && n_actions < MCTS_MAX_PATH) {
            int32_t act = t->action_from_parent[nid];
            if (act >= 0) actions[n_actions++] = act;
            nid = t->parent[nid];
        }
    }
    CBoard cb = *root_cb;
    for (int32_t i = n_actions - 1; i >= 0; i--) {
        cboard_push_index(&cb, actions[i]);
    }

    /* Build path output array (shared by terminal + non-terminal branches). */
    npy_intp pdims[1] = {path_len};
    PyObject *node_path = PyArray_SimpleNew(1, pdims, NPY_INT32);
    if (!node_path) { Py_XDECREF(rel_arr); Py_DECREF(enc_arr); return NULL; }
    memcpy(PyArray_DATA((PyArrayObject *)node_path), path_buf,
           path_len * sizeof(int32_t));

    {
        double term_q;
        int8_t term_solved;
        if (cboard_search_terminal_rule(&cb, rep_rule, root_ply, &term_q, &term_solved)) {
            /* Terminal: no vloss (caller backprops immediately), no encoding,
             * empty legal array. Also mark the leaf solved and propagate up.
             * Includes LC0-style 2-fold-as-draw inside the search tree. */
            Py_XDECREF(rel_arr);
            Py_DECREF(enc_arr);
            npy_intp ldims[1] = {0};
            PyObject *legal_arr = PyArray_SimpleNew(1, ldims, NPY_INT32);
            if (!legal_arr) { Py_DECREF(node_path); return NULL; }
            tree_mark_solved_and_propagate(t, path_buf, path_len, term_solved);
            if (with_tb)
                return Py_BuildValue("(iNNdO)", leaf_id, node_path, legal_arr, term_q, Py_None);
            return Py_BuildValue("(iNNd)", leaf_id, node_path, legal_arr, term_q);
        }
    }

    /* Forced-move chain collapse — same idea as in gss_prepare_batch. Try to
     * walk forced replies before paying for an NN eval. May rebuild path_buf
     * + advance leaf_id/cb in place. The path output array was already built
     * above; if we collapse, rebuild it. */
    if (try_forced_collapse(t, &leaf_id, &cb, path_buf, &path_len, 16,
                            rep_rule, root_ply, NULL, NULL)) {
        /* Chain hit terminal: same shape as the cboard_is_game_over branch. */
        Py_XDECREF(rel_arr);
        Py_DECREF(enc_arr);
        Py_DECREF(node_path);
        npy_intp pdims2[1] = {path_len};
        node_path = PyArray_SimpleNew(1, pdims2, NPY_INT32);
        if (!node_path) return NULL;
        memcpy(PyArray_DATA((PyArrayObject *)node_path), path_buf,
               path_len * sizeof(int32_t));
        npy_intp ldims[1] = {0};
        PyObject *legal_arr = PyArray_SimpleNew(1, ldims, NPY_INT32);
        if (!legal_arr) { Py_DECREF(node_path); return NULL; }
        double term_q = (double)cboard_terminal_value(&cb);
        if (with_tb)
            return Py_BuildValue("(iNNdO)", leaf_id, node_path, legal_arr, term_q, Py_None);
        return Py_BuildValue("(iNNd)", leaf_id, node_path, legal_arr, term_q);
    }
    /* Non-terminal collapse may still have advanced the leaf — rebuild the
     * node_path array if so. */
    if (path_len != (int32_t)PyArray_DIM((PyArrayObject *)node_path, 0)) {
        Py_DECREF(node_path);
        npy_intp pdims2[1] = {path_len};
        node_path = PyArray_SimpleNew(1, pdims2, NPY_INT32);
        if (!node_path) { Py_XDECREF(rel_arr); Py_DECREF(enc_arr); return NULL; }
        memcpy(PyArray_DATA((PyArrayObject *)node_path), path_buf,
               path_len * sizeof(int32_t));
    }

    /* Copy the exact POST-collapse board only for an eligible TB leaf. It is
     * caller-owned: the Gumbel pending batch is shared state and cannot serve
     * concurrent walkers. Allocate before applying virtual loss. */
    PyObject *tb_leaf = NULL;
    if (with_tb && cb.castling == 0 &&
        popcount64(cb.occ[0] | cb.occ[1]) <= tb_max_pieces) {
        PyCBoard *cp = (PyCBoard *)cb_type->tp_alloc(cb_type, 0);
        if (!cp) {
            Py_XDECREF(rel_arr);
            Py_DECREF(enc_arr);
            Py_DECREF(node_path);
            return NULL;
        }
        cp->board = cb;
        tb_leaf = (PyObject *)cp;
    }

    /* Non-terminal: apply vloss along path[1:] before exposing the leaf to
     * other walkers — ensures the next walker that races in picks a
     * different child. */
    if (vloss_weight > 0) {
        tree_apply_vloss_path(t, path_buf, path_len);
    }

    /* Encode into enc_out[0]. */
    cboard_encode_history_planes_into(&cb, enc_data, enc_n_extra, input_history_mode);
    if (rel_data)
        cboard_compute_relations(&cb, rel_data);
    Py_XDECREF(rel_arr);
    Py_DECREF(enc_arr);

    /* Legal move indices at the leaf (caller needs them for softmax). */
    int legal_tmp[256];
    int n_legal_i = cboard_legal_move_indices(&cb, legal_tmp, 0);
    if (n_legal_i < 0) n_legal_i = 0;
    npy_intp ldims[1] = {n_legal_i};
    PyObject *legal_arr = PyArray_SimpleNew(1, ldims, NPY_INT32);
    if (!legal_arr) {
        if (vloss_weight > 0) tree_remove_vloss_path(t, path_buf, path_len);
        Py_XDECREF(tb_leaf);
        Py_DECREF(node_path);
        return NULL;
    }
    int32_t *legal_out = (int32_t *)PyArray_DATA((PyArrayObject *)legal_arr);
    for (int i = 0; i < n_legal_i; i++) legal_out[i] = legal_tmp[i];

    PyObject *result = with_tb
        ? Py_BuildValue("(iNNOO)", leaf_id, node_path, legal_arr, Py_None,
                        tb_leaf ? tb_leaf : Py_None)
        : Py_BuildValue("(iNNO)", leaf_id, node_path, legal_arr, Py_None);
    Py_XDECREF(tb_leaf);
    if (!result && vloss_weight > 0)
        tree_remove_vloss_path(t, path_buf, path_len);
    return result;
}

static PyObject *MCTSTree_walker_descend_puct(MCTSTreeObject *self, PyObject *args) {
    return walker_descend_puct(self, args, 0);
}

static PyObject *MCTSTree_walker_descend_puct_tb(MCTSTreeObject *self, PyObject *args) {
    return walker_descend_puct(self, args, 1);
}


/* walker_integrate_leaf(node_path, legal, pol_logits, wdl_logits, vloss_weight)
 *   -> None
 *
 * Expands the leaf (if not already expanded), removes virtual loss along
 * path[1:], and backprops the WDL-derived Q up the path. Pairs with
 * walker_descend_puct. Safe for concurrent callers. */
static PyObject *MCTSTree_walker_integrate_leaf(MCTSTreeObject *self, PyObject *args) {
    PyObject *path_obj, *legal_obj, *pol_obj, *wdl_obj;
    int vloss_weight;
    if (!PyArg_ParseTuple(args, "OOOOi",
                          &path_obj, &legal_obj, &pol_obj, &wdl_obj, &vloss_weight))
        return NULL;
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */

    PyArrayObject *path_arr = FROMANY_1D(path_obj, NPY_INT32);
    PyArrayObject *legal_arr = FROMANY_1D(legal_obj, NPY_INT32);
    PyArrayObject *pol_arr = FROMANY_1D(pol_obj, NPY_FLOAT32);
    PyArrayObject *wdl_arr = FROMANY_1D(wdl_obj, NPY_FLOAT32);
    if (!path_arr || !legal_arr || !pol_arr || !wdl_arr) {
        Py_XDECREF(path_arr); Py_XDECREF(legal_arr);
        Py_XDECREF(pol_arr); Py_XDECREF(wdl_arr);
        return NULL;
    }
    if (PyArray_DIM(pol_arr, 0) < 4672 || PyArray_DIM(wdl_arr, 0) < 3) {
        Py_DECREF(path_arr); Py_DECREF(legal_arr);
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
        PyErr_SetString(PyExc_ValueError, "pol must be >=4672, wdl must be >=3");
        return NULL;
    }

    TreeData *t = &self->tree;
    int32_t path_len = (int32_t)PyArray_DIM(path_arr, 0);
    const int32_t *path = (const int32_t *)PyArray_DATA(path_arr);
    int32_t n_legal = (int32_t)PyArray_DIM(legal_arr, 0);
    const int32_t *legal = (const int32_t *)PyArray_DATA(legal_arr);
    const float *pol = (const float *)PyArray_DATA(pol_arr);
    const float *wdl = (const float *)PyArray_DATA(wdl_arr);
    if (!validate_node_path(t, path, path_len) ||
        !validate_policy_indices(legal, n_legal)) {
        Py_DECREF(path_arr); Py_DECREF(legal_arr);
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
        return NULL;
    }
    int32_t leaf_id = path[path_len - 1];
    double q = wdl_logits_to_q((double)wdl[0], (double)wdl[1], (double)wdl[2]);

    /* Expand if not already. tree_expand is idempotent under the tree_lock
     * so a racing walker's expansion is absorbed here as a no-op. */
    if (n_legal > 0 &&
        !__atomic_load_n(&t->expanded[leaf_id], __ATOMIC_ACQUIRE)) {
        double priors_stack[256];
        double *priors = (n_legal <= 256) ? priors_stack
                                          : (double *)malloc(n_legal * sizeof(double));
        if (!priors) {
            Py_DECREF(path_arr); Py_DECREF(legal_arr);
            Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
            return PyErr_NoMemory();
        }
        for (int32_t j = 0; j < n_legal; j++) priors[j] = (double)pol[legal[j]];
        softmax_inplace(priors, n_legal);
        tree_expand(t, leaf_id, legal, priors, n_legal);
        if (priors != priors_stack) free(priors);
    }

    /* Remove vloss BEFORE backprop so the vloss unwind and the real +1
     * visit can coalesce: every node on path ends at N += 1, vl unchanged. */
    if (vloss_weight > 0) {
        tree_remove_vloss_path(t, path, path_len);
    }
    tree_backprop(t, path, path_len, q);

    Py_DECREF(path_arr); Py_DECREF(legal_arr);
    Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
    Py_RETURN_NONE;
}


/* batch_descend_puct(root_id, root_cb, n_leaves, c_puct, fpu_root, fpu_red,
 *                    vloss_weight,
 *                    enc_buf, leaf_ids, path_buf, path_lens,
 *                    legal_buf, legal_lens, term_qs, is_term,
 *                    vloss_mode=0, cache_keys=None, relations=None,
 *                    input_history_mode=0, stop_at_pending=0)
 *   -> int (number of leaves descended; == n_leaves unless stop_at_pending
 *      ended the batch early)
 *
 * stop_at_pending=1 (PUCT_STOP_AT_PENDING_ARG): the batch ends at the first
 * descent that reaches a leaf this call has already selected and that still
 * waits for its evaluation. That descent leaves no trace: no virtual loss, no
 * encoded row, not counted in the returned number (the Gumbel path's C17
 * duplicate guard, `gss_step`, and lc0's collision rule). Without it the same
 * leaf is evaluated again and each copy is counted as a visit. At least one row
 * is always returned. The pending test reads this call's own rows, not the
 * virtual-loss counters, so it holds at vloss_weight 0 too; it cannot see a
 * leaf that waits in ANOTHER batch, so the caller must have none in flight.
 * A terminal leaf is never pending (its visit is complete inside this call).
 *
 * Single-call batched descent with virtual loss. Mirrors walker_descend_puct
 * but processes N leaves in one C call with the GIL released — eliminates
 * per-leaf PyArray allocations and Python C-API roundtrips that cap the
 * walker pool / pure-Python single-thread loop at ~30k nps on this workload.
 *
 * Caller pre-allocates fixed-stride buffers:
 *   enc_buf    : (>=N, registered_planes, 8, 8) float32, written. Contiguous.
 *   leaf_ids   : (>=N,) int32,            written.
 *   path_buf   : (>=N*MCTS_MAX_PATH,) int32,   written. path[i] occupies
 *                rows [i*MAX, i*MAX + path_lens[i]).
 *   path_lens  : (>=N,) int32,            written.
 *   legal_buf  : (>=N*256,) int32,        written. legal[i] occupies
 *                [i*256, i*256 + legal_lens[i]). Empty for terminals.
 *   legal_lens : (>=N,) int32,            written.
 *   term_qs    : (>=N,) float64,          written. STM-relative Q for
 *                terminals; undefined for non-terminals.
 *   is_term    : (>=N,) int8,             written. 1=terminal (already
 *                backpropped + marked solved by this call), 0=non-terminal
 *                (caller must call batch_integrate_leaves with NN results).
 *
 * Vloss is applied to non-terminals so subsequent within-batch descents
 * pick divergent paths. Terminal leaves are backpropped + mark_solved-ed
 * inline (vloss is NOT applied since there's no eval round-trip to unwind).
 *
 * try_forced_collapse from walker_descend_puct is intentionally omitted —
 * collapsing the leaf advances it to a different node which would invalidate
 * the path layout for sibling iterations; layered back in once the bench
 * confirms the basic primitive is fast.
 */
static PyObject *batch_descend_puct(MCTSTreeObject *self, PyObject *args, int with_tb) {
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */
    int root_id, n_leaves, vloss_weight;
    int vloss_mode = VLOSS_MODE_LEGACY;
    PyObject *root_cb_obj;
    PyObject *enc_obj, *leaf_ids_obj, *path_obj, *path_lens_obj;
    PyObject *legal_obj, *legal_lens_obj, *term_qs_obj, *is_term_obj;
    PyObject *cache_keys_obj = Py_None;
    PyObject *rel_obj = Py_None;
    double c_puct, fpu_root, fpu_reduction;
    int input_history_mode = 0;
    int stop_at_pending = 0;
    int tb_max_pieces = 0;
    if (with_tb) {
        if (!PyArg_ParseTuple(args, "iOiidddiOOOOOOOO|iOOii",
                              &root_id, &root_cb_obj, &n_leaves, &tb_max_pieces,
                              &c_puct, &fpu_root, &fpu_reduction, &vloss_weight,
                              &enc_obj, &leaf_ids_obj, &path_obj, &path_lens_obj,
                              &legal_obj, &legal_lens_obj, &term_qs_obj, &is_term_obj,
                              &vloss_mode, &cache_keys_obj, &rel_obj, &input_history_mode,
                              &stop_at_pending))
            return NULL;
        if (tb_max_pieces < 1 || tb_max_pieces > 7) {
            PyErr_SetString(PyExc_ValueError, "tb_max_pieces must be between 1 and 7");
            return NULL;
        }
    } else if (!PyArg_ParseTuple(args, "iOidddiOOOOOOOO|iOOii",
                          &root_id, &root_cb_obj, &n_leaves,
                          &c_puct, &fpu_root, &fpu_reduction, &vloss_weight,
                          &enc_obj, &leaf_ids_obj, &path_obj, &path_lens_obj,
                          &legal_obj, &legal_lens_obj, &term_qs_obj, &is_term_obj,
                          &vloss_mode, &cache_keys_obj, &rel_obj, &input_history_mode,
                          &stop_at_pending))
        return NULL;
    if (input_history_mode < 0 || input_history_mode > 2) {
        PyErr_SetString(PyExc_ValueError, "input_history_mode must be 0, 1 or 2");
        return NULL;
    }
    if (vloss_mode != VLOSS_MODE_LEGACY && vloss_mode != VLOSS_MODE_VIRTUAL_MEAN) {
        PyErr_SetString(PyExc_ValueError, "vloss_mode must be 0 (legacy) or 1 (virtual_mean)");
        return NULL;
    }
    if (stop_at_pending != 0 && stop_at_pending != 1) {
        PyErr_SetString(PyExc_ValueError, "stop_at_pending must be 0 or 1");
        return NULL;
    }

    TreeData *t = &self->tree;
    if (root_id < 0 || root_id >= t->node_count) {
        PyErr_SetString(PyExc_ValueError, "root_id out of range");
        return NULL;
    }
    if (n_leaves <= 0) {
        if (with_tb) {
            npy_intp empty[1] = {0};
            PyObject *rows = PyArray_SimpleNew(1, empty, NPY_INT32);
            PyObject *boards = PyList_New(0);
            PyObject *result = NULL;
            if (rows && boards) {
                result = stop_at_pending ? Py_BuildValue("(OOi)", rows, boards, 0)
                                         : PyTuple_Pack(2, rows, boards);
            }
            Py_XDECREF(rows); Py_XDECREF(boards);
            return result;
        }
        return PyLong_FromLong(0);
    }

    if (ensure_cboard_type() < 0) return NULL;
    PyTypeObject *cb_type = _cached_cboard_type;
    if (Py_TYPE(root_cb_obj) != cb_type) {
        PyErr_SetString(PyExc_TypeError, "root_cboard must be a CBoard");
        return NULL;
    }
    const CBoard *root_cb = &((PyCBoard *)root_cb_obj)->board;
    const int rep_rule = self->repetition_rule;
    const int root_ply = (int)root_cb->ply - self->puct_root_offset;

    PyArrayObject *enc_arr = FROMANY_4D_RW(enc_obj, NPY_FLOAT32);
    PyArrayObject *leaf_ids_arr = FROMANY_1D_RW(leaf_ids_obj, NPY_INT32);
    PyArrayObject *path_arr = FROMANY_1D_RW(path_obj, NPY_INT32);
    PyArrayObject *path_lens_arr = FROMANY_1D_RW(path_lens_obj, NPY_INT32);
    PyArrayObject *legal_arr = FROMANY_1D_RW(legal_obj, NPY_INT32);
    PyArrayObject *legal_lens_arr = FROMANY_1D_RW(legal_lens_obj, NPY_INT32);
    PyArrayObject *term_qs_arr = FROMANY_1D_RW(term_qs_obj, NPY_FLOAT64);
    PyArrayObject *is_term_arr = FROMANY_1D_RW(is_term_obj, NPY_INT8);
    PyArrayObject *cache_keys_arr = NULL;
    if (cache_keys_obj != Py_None) {
        cache_keys_arr = FROMANY_2D_RW(cache_keys_obj, NPY_UINT64);
    }
    if (!enc_arr || !leaf_ids_arr || !path_arr || !path_lens_arr ||
        !legal_arr || !legal_lens_arr || !term_qs_arr || !is_term_arr ||
        (cache_keys_obj != Py_None && !cache_keys_arr)) {
        Py_XDECREF(enc_arr); Py_XDECREF(leaf_ids_arr);
        Py_XDECREF(path_arr); Py_XDECREF(path_lens_arr);
        Py_XDECREF(legal_arr); Py_XDECREF(legal_lens_arr);
        Py_XDECREF(term_qs_arr); Py_XDECREF(is_term_arr);
        Py_XDECREF(cache_keys_arr);
        return NULL;
    }
    if (PyArray_DIM(enc_arr, 0) < n_leaves ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(enc_arr, 1) - 112) ||
        PyArray_DIM(enc_arr, 2) != 8 ||
        PyArray_DIM(enc_arr, 3) != 8 ||
        PyArray_DIM(leaf_ids_arr, 0) < n_leaves ||
        PyArray_DIM(path_arr, 0) < (npy_intp)n_leaves * MCTS_MAX_PATH ||
        PyArray_DIM(path_lens_arr, 0) < n_leaves ||
        PyArray_DIM(legal_arr, 0) < (npy_intp)n_leaves * 256 ||
        PyArray_DIM(legal_lens_arr, 0) < n_leaves ||
        PyArray_DIM(term_qs_arr, 0) < n_leaves ||
        PyArray_DIM(is_term_arr, 0) < n_leaves ||
        (cache_keys_arr && (
            PyArray_DIM(cache_keys_arr, 0) < n_leaves ||
            PyArray_DIM(cache_keys_arr, 1) < 2))) {
        Py_DECREF(enc_arr); Py_DECREF(leaf_ids_arr);
        Py_DECREF(path_arr); Py_DECREF(path_lens_arr);
        Py_DECREF(legal_arr); Py_DECREF(legal_lens_arr);
        Py_DECREF(term_qs_arr); Py_DECREF(is_term_arr);
        Py_XDECREF(cache_keys_arr);
        PyErr_SetString(PyExc_ValueError,
            "buffer too small for n_leaves (or wrong shape)");
        return NULL;
    }

    int enc_n_extra = (int)PyArray_DIM(enc_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + enc_n_extra) * 64;
    PyArrayObject *rel_arr = NULL;
    uint8_t *rel_data = NULL;
    if (!parse_relations_buffer(rel_obj, n_leaves, &rel_arr, &rel_data)) {
        Py_DECREF(enc_arr); Py_DECREF(leaf_ids_arr);
        Py_DECREF(path_arr); Py_DECREF(path_lens_arr);
        Py_DECREF(legal_arr); Py_DECREF(legal_lens_arr);
        Py_DECREF(term_qs_arr); Py_DECREF(is_term_arr);
        Py_XDECREF(cache_keys_arr);
        return NULL;
    }
    float *enc_data = (float *)PyArray_DATA(enc_arr);
    int32_t *leaf_ids = (int32_t *)PyArray_DATA(leaf_ids_arr);
    int32_t *path_data = (int32_t *)PyArray_DATA(path_arr);
    int32_t *path_lens = (int32_t *)PyArray_DATA(path_lens_arr);
    int32_t *legal_data = (int32_t *)PyArray_DATA(legal_arr);
    int32_t *legal_lens = (int32_t *)PyArray_DATA(legal_lens_arr);
    double *term_qs = (double *)PyArray_DATA(term_qs_arr);
    int8_t *is_term = (int8_t *)PyArray_DATA(is_term_arr);
    uint64_t *cache_keys = cache_keys_arr ? (uint64_t *)PyArray_DATA(cache_keys_arr) : NULL;

    /* Sparse, call-owned POST-descent snapshots. No global Gumbel pending
     * state, no CBoard allocation at all for off/ineligible batches. Grow only
     * after an eligible reset-clock row exists; Python objects wait for GIL. */
    CBoard *tb_boards = NULL;
    int32_t *tb_rows = NULL;
    int tb_count = 0, tb_capacity = 0, completed = 0, snapshot_oom = 0;
    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < n_leaves; i++) {
        int32_t *path_i = path_data + (size_t)i * MCTS_MAX_PATH;
        int32_t path_len = tree_select_leaf(
            t, root_id, c_puct, fpu_root, fpu_reduction, vloss_weight, vloss_mode,
            path_i, MCTS_MAX_PATH);
        int32_t leaf_id = path_i[path_len - 1];
        if (stop_at_pending) {
            /* Newest rows first: a repeat is usually the previous leaf. */
            int j = i - 1;
            while (j >= 0 && (leaf_ids[j] != leaf_id || is_term[j])) j--;
            if (j >= 0) break;   /* nothing of this descent was applied */
        }
        leaf_ids[i] = leaf_id;
        path_lens[i] = path_len;

        /* Replay moves root → leaf via parent-pointer walk. */
        int32_t actions[MCTS_MAX_PATH];
        int32_t n_actions = 0;
        int32_t nid = leaf_id;
        while (nid != root_id && t->parent[nid] >= 0 && n_actions < MCTS_MAX_PATH) {
            int32_t act = t->action_from_parent[nid];
            if (act >= 0) actions[n_actions++] = act;
            nid = t->parent[nid];
        }
        CBoard cb = *root_cb;
        for (int32_t k = n_actions - 1; k >= 0; k--) {
            cboard_push_index(&cb, actions[k]);
        }

        double term_q;
        int8_t term_solved;
        if (cboard_search_terminal_rule(&cb, rep_rule, root_ply, &term_q, &term_solved)) {
            is_term[i] = 1;
            term_qs[i] = term_q;
            legal_lens[i] = 0;
            /* Zero out enc slot so a buggy caller that submits this row
             * to GPU anyway gets a benign forward instead of UB. */
            memset(enc_data + (size_t)i * enc_row, 0, enc_row * sizeof(float));
            if (rel_data)
                memset(rel_data + (size_t)i * REL_ROW_BYTES, 0, REL_ROW_BYTES);
            if (cache_keys) {
                cache_keys[(size_t)i * 2] = 0;
                cache_keys[(size_t)i * 2 + 1] = 0;
            }
            tree_mark_solved_and_propagate(t, path_i, path_len, term_solved);
            tree_backprop(t, path_i, path_len, term_q);
            completed = i + 1;
            continue;
        }

        is_term[i] = 0;
        if (with_tb && cb.castling == 0 && cb.halfmove_clock == 0 &&
            popcount64(cb.occ[0] | cb.occ[1]) <= tb_max_pieces) {
            if (tb_count == tb_capacity) {
                int capacity = tb_capacity ? (tb_capacity <= n_leaves / 2 ? tb_capacity * 2 : n_leaves)
                                           : (n_leaves < 8 ? n_leaves : 8);
                CBoard *boards = (CBoard *)realloc(tb_boards, (size_t)capacity * sizeof(CBoard));
                if (!boards) { snapshot_oom = 1; break; }
                tb_boards = boards;
                int32_t *rows = (int32_t *)realloc(tb_rows, (size_t)capacity * sizeof(int32_t));
                if (!rows) { snapshot_oom = 1; break; }
                tb_rows = rows;
                tb_capacity = capacity;
            }
            tb_rows[tb_count] = i;
            tb_boards[tb_count++] = cb;
        }
        if (vloss_weight > 0) {
            tree_apply_vloss_path(t, path_i, path_len);
        }
        cboard_encode_history_planes_into(&cb, enc_data + (size_t)i * enc_row, enc_n_extra, input_history_mode);
        if (rel_data)
            cboard_compute_relations(&cb, rel_data + (size_t)i * REL_ROW_BYTES);
        if (cache_keys) {
            encoded_row_fingerprint128(
                enc_data + (size_t)i * enc_row,
                112 + enc_n_extra,
                &cache_keys[(size_t)i * 2],
                &cache_keys[(size_t)i * 2 + 1]);
        }

        int legal_tmp[256];
        int n_legal_i = cboard_legal_move_indices(&cb, legal_tmp, /*sorted=*/0);
        if (n_legal_i < 0) n_legal_i = 0;
        if (n_legal_i > 256) n_legal_i = 256;
        int32_t *legal_dst = legal_data + (size_t)i * 256;
        for (int k = 0; k < n_legal_i; k++) legal_dst[k] = (int32_t)legal_tmp[k];
        legal_lens[i] = n_legal_i;
        completed = i + 1;
    }
    Py_END_ALLOW_THREADS

    PyObject *result = NULL;
    if (snapshot_oom) {
        PyErr_NoMemory();
    } else if (with_tb) {
        npy_intp dims[1] = {tb_count};
        PyObject *rows = PyArray_SimpleNew(1, dims, NPY_INT32);
        PyObject *boards = PyList_New(tb_count);
        if (rows && boards) {
            if (tb_count) memcpy(PyArray_DATA((PyArrayObject *)rows), tb_rows,
                                 (size_t)tb_count * sizeof(int32_t));
            int good = 1;
            for (int i = 0; i < tb_count; i++) {
                PyCBoard *cp = (PyCBoard *)cb_type->tp_alloc(cb_type, 0);
                if (!cp) { good = 0; break; }
                cp->board = tb_boards[i];
                PyList_SET_ITEM(boards, i, (PyObject *)cp);
            }
            if (good && stop_at_pending) result = Py_BuildValue("(OOi)", rows, boards, completed);
            else if (good) result = PyTuple_Pack(2, rows, boards);
        }
        Py_XDECREF(rows);
        Py_XDECREF(boards);
    } else {
        /* completed == n_leaves here unless stop_at_pending broke the loop. */
        result = PyLong_FromLong(completed);
    }
    free(tb_boards);
    free(tb_rows);
    /* The caller cannot register outstanding rows until this call returns.
     * Allocation failure must unwind exactly the already applied paths. */
    if (!result && vloss_weight > 0) {
        for (int i = 0; i < completed; i++) {
            if (!is_term[i]) tree_remove_vloss_path(t,
                path_data + (size_t)i * MCTS_MAX_PATH, path_lens[i]);
        }
    }

    Py_XDECREF(rel_arr);
    Py_DECREF(enc_arr); Py_DECREF(leaf_ids_arr);
    Py_DECREF(path_arr); Py_DECREF(path_lens_arr);
    Py_DECREF(legal_arr); Py_DECREF(legal_lens_arr);
    Py_DECREF(term_qs_arr); Py_DECREF(is_term_arr);
    Py_XDECREF(cache_keys_arr);
    return result;
}


static PyObject *MCTSTree_batch_descend_puct(MCTSTreeObject *self, PyObject *args) {
    return batch_descend_puct(self, args, 0);
}

static PyObject *MCTSTree_batch_descend_puct_tb(MCTSTreeObject *self, PyObject *args) {
    return batch_descend_puct(self, args, 1);
}

/* batch_integrate_leaves(n, path_buf, path_lens, legal_buf, legal_lens,
 *                        is_term, pol_logits_NxP, wdl_logits_Nx3,
 *                        vloss_weight)
 *   -> None
 *
 * Companion to batch_descend_puct: integrates GPU eval results for the
 * non-terminal leaves of a batch, removing virtual loss + backpropping in
 * one GIL-released C call. Skips rows where is_term[i]==1 (already handled
 * inline by batch_descend_puct).
 *
 * pol expected shape (>=n, >=4672). wdl expected shape (>=n, >=3).
 */
static PyObject *MCTSTree_batch_integrate_leaves(MCTSTreeObject *self, PyObject *args) {
    int n, vloss_weight;
    PyObject *path_obj, *path_lens_obj, *legal_obj, *legal_lens_obj;
    PyObject *is_term_obj, *pol_obj, *wdl_obj;
    if (!PyArg_ParseTuple(args, "iOOOOOOOi",
                          &n, &path_obj, &path_lens_obj,
                          &legal_obj, &legal_lens_obj, &is_term_obj,
                          &pol_obj, &wdl_obj, &vloss_weight))
        return NULL;
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */
    if (n <= 0) Py_RETURN_NONE;

    PyArrayObject *path_arr = FROMANY_1D(path_obj, NPY_INT32);
    PyArrayObject *path_lens_arr = FROMANY_1D(path_lens_obj, NPY_INT32);
    PyArrayObject *legal_arr = FROMANY_1D(legal_obj, NPY_INT32);
    PyArrayObject *legal_lens_arr = FROMANY_1D(legal_lens_obj, NPY_INT32);
    PyArrayObject *is_term_arr = FROMANY_1D(is_term_obj, NPY_INT8);
    /* pol/wdl come back from torch as 2D (N, K); accept both 2D and 1D. */
    PyArrayObject *pol_arr = (PyArrayObject *)PyArray_FROMANY(
        pol_obj, NPY_FLOAT32, 1, 2, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *wdl_arr = (PyArrayObject *)PyArray_FROMANY(
        wdl_obj, NPY_FLOAT32, 1, 2, NPY_ARRAY_C_CONTIGUOUS);
    if (!path_arr || !path_lens_arr || !legal_arr || !legal_lens_arr ||
        !is_term_arr || !pol_arr || !wdl_arr) {
        Py_XDECREF(path_arr); Py_XDECREF(path_lens_arr);
        Py_XDECREF(legal_arr); Py_XDECREF(legal_lens_arr);
        Py_XDECREF(is_term_arr); Py_XDECREF(pol_arr); Py_XDECREF(wdl_arr);
        return NULL;
    }

    int pol_ndim = PyArray_NDIM(pol_arr);
    int wdl_ndim = PyArray_NDIM(wdl_arr);
    int buffers_ok =
        PyArray_DIM(path_arr, 0) >= (npy_intp)n * MCTS_MAX_PATH &&
        PyArray_DIM(path_lens_arr, 0) >= n &&
        PyArray_DIM(legal_arr, 0) >= (npy_intp)n * CBOARD_MAX_LEGAL_MOVES &&
        PyArray_DIM(legal_lens_arr, 0) >= n &&
        PyArray_DIM(is_term_arr, 0) >= n;
    int pol_ok = (pol_ndim == 2)
        ? (PyArray_DIM(pol_arr, 0) >= n && PyArray_DIM(pol_arr, 1) >= 4672)
        : (n == 1 && PyArray_DIM(pol_arr, 0) >= 4672);
    int wdl_ok = (wdl_ndim == 2)
        ? (PyArray_DIM(wdl_arr, 0) >= n && PyArray_DIM(wdl_arr, 1) >= 3)
        : (n == 1 && PyArray_DIM(wdl_arr, 0) >= 3);
    if (!buffers_ok || !pol_ok || !wdl_ok) {
        Py_DECREF(path_arr); Py_DECREF(path_lens_arr);
        Py_DECREF(legal_arr); Py_DECREF(legal_lens_arr);
        Py_DECREF(is_term_arr); Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
        PyErr_SetString(PyExc_ValueError, "batch integration buffers have invalid shape");
        return NULL;
    }

    int32_t *path_data = (int32_t *)PyArray_DATA(path_arr);
    int32_t *path_lens = (int32_t *)PyArray_DATA(path_lens_arr);
    int32_t *legal_data = (int32_t *)PyArray_DATA(legal_arr);
    int32_t *legal_lens = (int32_t *)PyArray_DATA(legal_lens_arr);
    int8_t *is_term = (int8_t *)PyArray_DATA(is_term_arr);
    float *pol_data = (float *)PyArray_DATA(pol_arr);
    float *wdl_data = (float *)PyArray_DATA(wdl_arr);

    /* Stride between leaves in pol/wdl: contiguous 4672/3 if 2D, else 0
     * (caller passes one row at a time — degenerate for n=1 only). */
    npy_intp pol_stride = (pol_ndim == 2) ? PyArray_DIM(pol_arr, 1) : 4672;
    npy_intp wdl_stride = (wdl_ndim == 2) ? PyArray_DIM(wdl_arr, 1) : 3;

    TreeData *t = &self->tree;

    for (int i = 0; i < n; i++) {
        if (is_term[i]) continue;
        const int32_t *path_i = path_data + (size_t)i * MCTS_MAX_PATH;
        int32_t plen = path_lens[i];
        const int32_t *legal_i = legal_data + (size_t)i * CBOARD_MAX_LEGAL_MOVES;
        int32_t n_legal = legal_lens[i];
        if (!validate_node_path(t, path_i, plen) ||
            !validate_policy_indices(legal_i, n_legal)) {
            Py_DECREF(path_arr); Py_DECREF(path_lens_arr);
            Py_DECREF(legal_arr); Py_DECREF(legal_lens_arr);
            Py_DECREF(is_term_arr); Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
            return NULL;
        }
    }

    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < n; i++) {
        if (is_term[i]) continue;  /* descend already backpropped + solved */
        const int32_t *path_i = path_data + (size_t)i * MCTS_MAX_PATH;
        int32_t plen = path_lens[i];
        int32_t leaf_id = path_i[plen - 1];
        const int32_t *legal_i = legal_data + (size_t)i * 256;
        int32_t n_legal = legal_lens[i];
        const float *pol_i = pol_data + (size_t)i * pol_stride;
        const float *wdl_i = wdl_data + (size_t)i * wdl_stride;

        double q = wdl_logits_to_q((double)wdl_i[0], (double)wdl_i[1], (double)wdl_i[2]);

        /* Expand if not yet — idempotent under tree_lock. */
        if (n_legal > 0 &&
            !__atomic_load_n(&t->expanded[leaf_id], __ATOMIC_ACQUIRE)) {
            double priors_stack[256];
            for (int j = 0; j < n_legal; j++) {
                priors_stack[j] = (double)pol_i[legal_i[j]];
            }
            softmax_inplace(priors_stack, n_legal);
            tree_expand(t, leaf_id, legal_i, priors_stack, n_legal);
        }

        if (vloss_weight > 0) {
            tree_remove_vloss_path(t, path_i, plen);
        }
        tree_backprop(t, path_i, plen, q);
    }
    Py_END_ALLOW_THREADS

    Py_DECREF(path_arr); Py_DECREF(path_lens_arr);
    Py_DECREF(legal_arr); Py_DECREF(legal_lens_arr);
    Py_DECREF(is_term_arr); Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
    Py_RETURN_NONE;
}


/* backprop_many(list_of_node_paths, list_of_values) -> None
 * Batched backprop: avoids per-call Python overhead. */
static PyObject *MCTSTree_backprop_many(MCTSTreeObject *self, PyObject *args) {
    PyObject *paths_list, *values_list;
    if (!PyArg_ParseTuple(args, "OO", &paths_list, &values_list))
        return NULL;
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */

    Py_ssize_t n = PyList_Size(paths_list);
    if (n != PyList_Size(values_list)) {
        PyErr_SetString(PyExc_ValueError, "paths and values must have same length");
        return NULL;
    }

    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *path_obj = PyList_GET_ITEM(paths_list, i);
        double value = PyFloat_AsDouble(PyList_GET_ITEM(values_list, i));
        if (value == -1.0 && PyErr_Occurred()) return NULL;

        PyArrayObject *path_arr = FROMANY_1D(path_obj, NPY_INT32);
        if (!path_arr) return NULL;

        int32_t path_len = (int32_t)PyArray_SIZE(path_arr);
        const int32_t *path = (const int32_t *)PyArray_DATA(path_arr);

        if (!validate_node_path(&self->tree, path, path_len)) {
            Py_DECREF(path_arr);
            return NULL;
        }

        tree_backprop(&self->tree, path, path_len, value);
        Py_DECREF(path_arr);
    }

    Py_RETURN_NONE;
}


/* ================================================================
 * Softmax helper
 * ================================================================ */

static void softmax_inplace(double *arr, int n) {
    if (n <= 0) return;
    double max_val = arr[0];
    for (int i = 1; i < n; i++)
        if (arr[i] > max_val) max_val = arr[i];
    /* Fall back to uniform if inputs are non-finite (e.g. all -inf). */
    if (!isfinite(max_val)) {
        double u = 1.0 / (double)n;
        for (int i = 0; i < n; i++) arr[i] = u;
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        arr[i] = exp(arr[i] - max_val);
        sum += arr[i];
    }
    if (sum > 0.0 && isfinite(sum)) {
        for (int i = 0; i < n; i++)
            arr[i] /= sum;
    } else {
        double u = 1.0 / (double)n;
        for (int i = 0; i < n; i++) arr[i] = u;
    }
}

/* ================================================================
 * Gumbel improved-policy selection
 * ================================================================ */

/* Select best child using Gumbel improved-policy.
 * Returns slot index (offset from children_offset).
 * When vloss_weight > 0, child virtual_loss counts like visits (with a
 * penalty on Q) so concurrent walkers diverge. */
static int32_t tree_gumbel_select_child(const TreeData *t, int32_t node_id,
                                         double c_scale, double c_visit,
                                         double q_visit_exp, int32_t global_max_visit,
                                         double q_visit_floor, int vloss_weight,
                                         int vloss_mode, double q_spread_floor,
                                         int interior_raw_value) {
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];
    if (n_ch <= 0) return 0;

    /* Solved-aware fast paths (mirrors tree_select_child). Gated on
     * has_solved_child[node_id] so the no-proofs-yet common case skips the
     * pre-pass. When 0, all children are unknown ⇒ any_unsolved_or_draw=1,
     * winning_slot stays -1, no exclusions in the main scoring pass.
     *   - any SOLVED_LOSS child (winning move for parent) → pick highest-prior one.
     *   - exclude SOLVED_WIN children (losing for parent) unless every child is
     *     SOLVED_WIN, in which case we fall through (parent already lost). */
    int32_t any_unsolved_or_draw = 1;
    int32_t check_solved = t->has_solved_child[node_id];
    if (check_solved) {
        int32_t winning_slot = -1;
        double  winning_prior = -1.0;
        any_unsolved_or_draw = 0;
        for (int32_t i = 0; i < n_ch; i++) {
            int8_t cs = t->solved[t->child_node[off + i]];
            if (cs == SOLVED_LOSS) {
                double pr = t->prior[t->child_node[off + i]];
                if (pr > winning_prior) { winning_prior = pr; winning_slot = i; }
            } else if (cs != SOLVED_WIN) {
                any_unsolved_or_draw = 1;
            }
        }
        if (winning_slot >= 0) return winning_slot;
    }

    /* The node's own value, which the unvisited children are completed from.
     * Running-mean rule: the parent's effective N also includes its own in-flight
     * visits so completed_Q for unvisited children reflects the penalized parent. */
    int32_t parent_vl = (vloss_weight > 0) ? t->virtual_loss[node_id] : 0;
    double parent_N = (double)(atomic_load_i32(&t->N[node_id]) + vloss_weight * parent_vl);
    double parent_W = atomic_load_double(&t->W[node_id]) + (double)(vloss_weight * parent_vl);
    double parent_Q = interior_raw_value ? tree_raw_value(t, node_id)
        : (parent_N > 0) ? (parent_W / parent_N) : 0.0;

    /* Two arrays — log_prior and completed_Q — precomputed in the same pass
     * that computes max_visit + total_visits. Avoids re-reading child arrays. */
    double *log_priors = (double *)alloca(n_ch * sizeof(double));
    double *cqs        = (double *)alloca(n_ch * sizeof(double));
    int32_t *eff_ns    = (int32_t *)alloca(n_ch * sizeof(int32_t));
    int8_t  *exclude   = (int8_t *)alloca(n_ch * sizeof(int8_t));
    int32_t max_visit = 0;
    int32_t total_visits = 0;
    double sum_probs = 0.0;
    double weighted_q_num = 0.0;
    for (int32_t i = 0; i < n_ch; i++) {
        int32_t cid = t->child_node[off + i];
        int8_t  cs  = check_solved ? t->solved[cid] : SOLVED_UNKNOWN;
        /* Exclude SOLVED_WIN children when alternatives exist. Mark in
         * `exclude` and skip them in scoring + argmax below. */
        exclude[i] = (any_unsolved_or_draw && cs == SOLVED_WIN) ? 1 : 0;
        int32_t vl = (vloss_weight > 0) ? t->virtual_loss[cid] : 0;
        int32_t eff_n = atomic_load_i32(&t->N[cid]) + vloss_weight * vl;
        eff_ns[i] = eff_n;
        if (!exclude[i] && eff_n > max_visit) max_visit = eff_n;
        if (!exclude[i]) total_visits += eff_n;
        log_priors[i] = log(t->prior[cid] > 1e-12 ? t->prior[cid] : 1e-12);
        /* Two ways to account for an in-flight walker, and they differ ONLY in
         * the value assigned to the pending visit — `eff_n` above is the same
         * integer either way.
         *
         *   LEGACY        W += vloss_weight*vl, i.e. the pending visit is
         *                 scored as a LOSS. This is the parallel-PUCT
         *                 construct: it deliberately biases the child down so
         *                 concurrent walkers spread out.
         *   VIRTUAL_MEAN  the pending visit is valued at the child's EXISTING
         *                 MEAN, so N moves and Q does not.
         *
         * Gumbel's descent is already matching visits to the improved policy,
         * so counting an in-flight sim as a visit is exactly what the rule
         * would do once it completed — VIRTUAL_MEAN expresses that and adds no
         * value bias. LEGACY additionally imports PUCT's pessimism, which
         * nothing in the Gumbel scheme asks for. Mirrors tree_select_child.
         *
         * For SOLVED_DRAW children the proven Q from parent's frame is 0
         * (drawing line); use that instead of the noisy averaged W/N. */
        if (cs == SOLVED_DRAW) {
            cqs[i] = 0.0;
        } else if (eff_n <= 0) {
            cqs[i] = parent_Q;
        } else if (vloss_weight > 0 && vloss_mode == VLOSS_MODE_VIRTUAL_MEAN) {
            double pending = (double)(vloss_weight * vl);
            int32_t child_visits = atomic_load_i32(&t->N[cid]);
            double child_w = atomic_load_double(&t->W[cid]);
            double w;
            if (pending > 0.0) {
                /* Value the pending visit at the child's own mean, so it moves
                 * the visit count without moving the estimate. An unvisited
                 * child has no mean of its own; -parent_Q is its frame-flipped
                 * prior expectation, matching tree_select_child. */
                double child_ref = (child_visits > 0)
                    ? (child_w / (double)child_visits)
                    : -parent_Q;
                w = child_w + pending * child_ref;
            } else {
                w = child_w;
            }
            cqs[i] = -w / (double)eff_n;
        } else {
            cqs[i] = -(atomic_load_double(&t->W[cid]) + (double)(vloss_weight * vl))
                     / (double)eff_n;
        }
        if (!exclude[i] && eff_n > 0) {
            double pr = t->prior[cid] > DBL_MIN ? t->prior[cid] : DBL_MIN;
            sum_probs += pr;
            weighted_q_num += pr * cqs[i];
        }
    }
    double weighted_q = (sum_probs > 0.0 && isfinite(sum_probs))
        ? (weighted_q_num / sum_probs)
        : parent_Q;
    double mixed_value = (parent_Q + (double)total_visits * weighted_q)
        / ((double)total_visits + 1.0);
    double min_q = INFINITY;
    double max_q = -INFINITY;
    for (int32_t i = 0; i < n_ch; i++) {
        if (exclude[i]) continue;
        double cq = (eff_ns[i] > 0) ? cqs[i] : mixed_value;
        if (cq < min_q) min_q = cq;
        if (cq > max_q) max_q = cq;
    }
    double q_denom = fmax(max_q - min_q, q_spread_floor);
    /* Global-scale mode: use the root's max-visit (passed in) instead of this
     * node's local max_visit, so deep low-visit nodes don't collapse to the
     * c_scale*c_visit floor. global_max_visit<=0 keeps legacy local behavior. */
    int32_t mv_eff = (global_max_visit > 0) ? global_max_visit : max_visit;
    double q_scale;
  /* q_visit_exp < 0 = LOG mode, floor inside the log (see the root-halving site):
   * q_scale = c_scale * log(1 + c_visit + max_visit). */
    if (q_visit_exp < 0.0) {
        q_scale = c_scale * log1p((double)c_visit + (double)mv_eff);
    } else {
        double mv_term = (q_visit_exp == 1.0)
            ? (double)mv_eff : pow((double)mv_eff, q_visit_exp);
        q_scale = (q_visit_floor >= 0.0)
            ? (q_visit_floor + c_scale * mv_term)
            : c_scale * (c_visit + mv_term);
    }
    double inv_total = 1.0 / (1.0 + (double)total_visits);

    /* Fuse score-compute with softmax-max tracking. Excluded slots get
     * -infinity so they're invisible to the softmax. */
    double *scores = (double *)alloca(n_ch * sizeof(double));
    double max_score = -INFINITY;
    for (int32_t i = 0; i < n_ch; i++) {
        if (exclude[i]) { scores[i] = -INFINITY; continue; }
        double cq = (eff_ns[i] > 0) ? cqs[i] : mixed_value;
        double s = log_priors[i] + q_scale * ((cq - min_q) / q_denom);
        scores[i] = s;
        if (s > max_score) max_score = s;
    }

    /* exp + sum, with fallback to uniform if all inputs are non-finite. */
    double sum = 0.0;
    if (isfinite(max_score)) {
        for (int32_t i = 0; i < n_ch; i++) {
            if (exclude[i]) { scores[i] = 0.0; continue; }
            scores[i] = exp(scores[i] - max_score);
            sum += scores[i];
        }
    }
    int uniform_fallback = !(sum > 0.0 && isfinite(sum));
    /* Uniform fallback only over the non-excluded slot count. */
    int32_t n_active = 0;
    for (int32_t i = 0; i < n_ch; i++) if (!exclude[i]) n_active++;
    double inv_sum = uniform_fallback
        ? (n_active > 0 ? (1.0 / (double)n_active) : (1.0 / (double)n_ch))
        : (1.0 / sum);

    /* Fused normalize + argmax(prob - N/(1+total_N)). */
    int32_t best_slot = -1;
    double best_val = -1e30;
    for (int32_t i = 0; i < n_ch; i++) {
        if (exclude[i]) continue;
        double p = uniform_fallback ? inv_sum : (scores[i] * inv_sum);
        double target = p - (double)eff_ns[i] * inv_total;
        if (target > best_val) {
            best_val = target;
            best_slot = i;
        }
    }
    /* If everything was excluded (all children solved-WIN against parent),
     * fall back to slot 0 — keeps N/W bookkeeping consistent. */
    return best_slot >= 0 ? best_slot : 0;
}


/* Traverse: follow forced_action from root, then improved-policy below.
 * Returns path length. path[0]=root, path[len-1]=leaf. */
static int32_t tree_gumbel_collect_leaf(const TreeData *t, int32_t root_id,
                                         int32_t forced_action,
                                         const GumbelSelectParams *sel,
                                         int32_t *path, int32_t max_path,
                                         uint64_t *interior_counts) {
    int32_t depth = 0;
    path[depth++] = root_id;

    int32_t n_ch = t->num_children[root_id];
    int32_t off = t->children_offset[root_id];
    /* Global-scale mode: the ROOT's max child-visit, fed to every descent node's
     * value-transform so q_scale is uniform across the tree (search-size driven). */
    int32_t root_max_visit = 0;
    if (sel->q_global_scale) {
        for (int32_t i = 0; i < n_ch; i++) {
            int32_t cn = atomic_load_i32(&t->N[t->child_node[off + i]]);
            if (cn > root_max_visit) root_max_visit = cn;
        }
    }
    int32_t child_id = -1;
    for (int32_t i = 0; i < n_ch; i++) {
        if (t->child_action[off + i] == forced_action) {
            child_id = t->child_node[off + i];
            break;
        }
    }
    if (child_id < 0) return depth;

    path[depth++] = child_id;
    int32_t node = child_id;

    /* Acquire-load pairs with release-store in tree_expand. */
    while (__atomic_load_n(&t->expanded[node], __ATOMIC_ACQUIRE) && t->num_children[node] > 0) {
        if (depth >= max_path) break;

        int32_t n_ch2 = t->num_children[node];
        int32_t off2 = t->children_offset[node];
        /* Fused scan: find any visited child; if none, track best-prior slot.
         * Early exit as soon as a visited child is found — prior tracking
         * only matters on the frontier path. */
        int32_t any_visited = 0;
        int32_t best_prior_slot = 0;
        double best_pri = -1.0;
        for (int32_t i = 0; i < n_ch2; i++) {
            int32_t cid = t->child_node[off2 + i];
            /* In-flight walkers count as visits for divergence: if vloss>0
             * on an unvisited child, PUCT still has enough signal to pick a
             * different child for this walker. */
            int32_t eff_n = atomic_load_i32(&t->N[cid]);
            if (sel->vloss_weight > 0) eff_n += t->virtual_loss[cid];
            if (eff_n > 0) { any_visited = 1; break; }
            if (t->prior[cid] > best_pri) {
                best_pri = t->prior[cid];
                best_prior_slot = i;
            }
        }

        int32_t slot;
        if (!any_visited) {
            /* Frontier: all children unvisited — highest prior wins */
            slot = best_prior_slot;
        } else if (sel->full_tree) {
            slot = tree_gumbel_select_child(t, node, sel->c_scale, sel->c_visit,
                                            sel->q_visit_exp,
                                            sel->q_global_scale ? root_max_visit : 0,
                                            sel->q_visit_floor, sel->vloss_weight,
                                            sel->vloss_mode, sel->q_spread_floor,
                                            sel->interior_raw_value);
            if (sel->interior_raw_value) interior_counts[0]++;
        } else {
            slot = tree_select_child(t, node, sel->c_puct, sel->fpu_reduction,
                                     sel->vloss_weight, VLOSS_MODE_LEGACY);
            interior_counts[1]++;
        }
        node = t->child_node[t->children_offset[node] + slot];
        path[depth++] = node;
    }

    return depth;
}



/* get_children_visits(node_id) -> (actions: int32[], visits: int32[]) */
static PyObject *MCTSTree_get_children_visits(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id))
        return NULL;

    TreeData *t = &self->tree;
    if (!validate_node_id(t, node_id, "node_id")) return NULL;
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];

    npy_intp dims[1] = {n_ch};
    PyObject *actions = PyArray_SimpleNew(1, dims, NPY_INT32);
    PyObject *visits = PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!actions || !visits) {
        Py_XDECREF(actions);
        Py_XDECREF(visits);
        return NULL;
    }

    int32_t *a_data = (int32_t *)PyArray_DATA((PyArrayObject *)actions);
    int32_t *v_data = (int32_t *)PyArray_DATA((PyArrayObject *)visits);

    for (int32_t i = 0; i < n_ch; i++) {
        a_data[i] = t->child_action[off + i];
        v_data[i] = atomic_load_i32(&t->N[t->child_node[off + i]]);
    }

    PyObject *result = PyTuple_Pack(2, actions, visits);
    Py_DECREF(actions);
    Py_DECREF(visits);
    return result;
}


/* get_children_priors(node_id) -> (actions: int32[], priors: float64[])
 * The priors selection reads (`t->prior`), in child-slot order: the solved
 * pre-pass of `tree_select_child` / `tree_gumbel_select_child` takes the
 * highest-prior proving child, the first slot on a tie (#1747). */
static PyObject *MCTSTree_get_children_priors(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id))
        return NULL;

    TreeData *t = &self->tree;
    if (!validate_node_id(t, node_id, "node_id")) return NULL;
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];

    npy_intp dims[1] = {n_ch};
    PyObject *actions = PyArray_SimpleNew(1, dims, NPY_INT32);
    PyObject *priors = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    if (!actions || !priors) {
        Py_XDECREF(actions);
        Py_XDECREF(priors);
        return NULL;
    }

    int32_t *a_data = (int32_t *)PyArray_DATA((PyArrayObject *)actions);
    double *p_data = (double *)PyArray_DATA((PyArrayObject *)priors);

    for (int32_t i = 0; i < n_ch; i++) {
        a_data[i] = t->child_action[off + i];
        p_data[i] = (double)t->prior[t->child_node[off + i]];
    }

    PyObject *result = PyTuple_Pack(2, actions, priors);
    Py_DECREF(actions);
    Py_DECREF(priors);
    return result;
}


/* get_children_q(node_id, default_q) -> (actions: int32[], visits: int32[], q: float64[])
 * Parent-perspective Q: exact for proven outcomes, otherwise -child_W/child_N
 * for visited children or default_q for unvisited. Visits remain unchanged. */
static PyObject *MCTSTree_get_children_q(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    double default_q;
    if (!PyArg_ParseTuple(args, "id", &node_id, &default_q))
        return NULL;

    TreeData *t = &self->tree;
    if (!validate_node_id(t, node_id, "node_id")) return NULL;
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];

    npy_intp dims[1] = {n_ch};
    PyObject *actions = PyArray_SimpleNew(1, dims, NPY_INT32);
    PyObject *visits = PyArray_SimpleNew(1, dims, NPY_INT32);
    PyObject *q_out = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    if (!actions || !visits || !q_out) {
        Py_XDECREF(actions); Py_XDECREF(visits); Py_XDECREF(q_out);
        return NULL;
    }

    int32_t *a_data = (int32_t *)PyArray_DATA((PyArrayObject *)actions);
    int32_t *v_data = (int32_t *)PyArray_DATA((PyArrayObject *)visits);
    double *q_data = (double *)PyArray_DATA((PyArrayObject *)q_out);

    for (int32_t i = 0; i < n_ch; i++) {
        int32_t cid = t->child_node[off + i];
        a_data[i] = t->child_action[off + i];
        int32_t child_n = atomic_load_i32(&t->N[cid]);
        v_data[i] = child_n;
        q_data[i] = tree_child_q(t, node_id, cid, child_n, default_q);
    }

    PyObject *result = PyTuple_Pack(3, actions, visits, q_out);
    Py_DECREF(actions);
    Py_DECREF(visits);
    Py_DECREF(q_out);
    return result;
}


/* node_q(node_id) -> exact solved value, otherwise the accumulated mean. */
static PyObject *MCTSTree_node_q(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id))
        return NULL;

    TreeData *t = &self->tree;
    if (!validate_node_id(t, node_id, "node_id")) return NULL;
    if (t->solved[node_id] != SOLVED_UNKNOWN)
        return PyFloat_FromDouble(solved_value(t->solved[node_id]));
    int32_t node_n = atomic_load_i32(&t->N[node_id]);
    double q = (node_n > 0) ? (atomic_load_double(&t->W[node_id]) / (double)node_n) : 0.0;
    return PyFloat_FromDouble(q);
}


/* mark_solved_path(node_path, status) -> None
 *
 * Direct entry point for marking a node solved + propagating ancestors.
 * Used by tests and (forthcoming) by the phase-2 brute-force terminal
 * extender that runs a few plies past frontier leaves to discover proven
 * lines. status is SOLVED_WIN (+1), SOLVED_LOSS (-1), or SOLVED_DRAW (+2)
 * from the leaf's STM perspective; SOLVED_UNKNOWN is silently ignored. */
static PyObject *MCTSTree_mark_solved_path(MCTSTreeObject *self, PyObject *args) {
    PyObject *path_obj;
    int status;
    if (!PyArg_ParseTuple(args, "Oi", &path_obj, &status)) return NULL;
    rep_clean_forget(self);  /* can add visits or marks: see rep_clean_forget */
    PyArrayObject *p = FROMANY_1D(path_obj, NPY_INT32);
    if (!p) return NULL;
    npy_intp n = PyArray_DIM(p, 0);
    if ((status != SOLVED_WIN && status != SOLVED_LOSS &&
         status != SOLVED_DRAW && status != SOLVED_UNKNOWN) ||
        !validate_node_path(&self->tree,
            (const int32_t *)PyArray_DATA(p), (int32_t)n)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid solved status");
        Py_DECREF(p);
        return NULL;
    }
    tree_mark_solved_and_propagate(&self->tree,
        (const int32_t *)PyArray_DATA(p), (int32_t)n, (int8_t)status);
    Py_DECREF(p);
    Py_RETURN_NONE;
}


/* get_solved_status(node_id) -> int (SOLVED_UNKNOWN/WIN/LOSS/DRAW). */
static PyObject *MCTSTree_get_solved_status(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id)) return NULL;
    if (node_id < 0 || node_id >= self->tree.node_count)
        return PyLong_FromLong(SOLVED_UNKNOWN);
    return PyLong_FromLong((long)self->tree.solved[node_id]);
}


/* root_context_matches(node_id, CBoard, strict_ply=False) -> bool */
static PyObject *MCTSTree_root_context_matches(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    PyObject *board_obj;
    int strict_ply = 0;
    if (!PyArg_ParseTuple(args, "iO|p", &node_id, &board_obj, &strict_ply)) return NULL;
    PyObject *boards = PyList_New(1);
    if (!boards) return NULL;
    Py_INCREF(board_obj);
    PyList_SET_ITEM(boards, 0, board_obj);
    CBoard cb;
    int rc = extract_cboards(boards, 1, &cb, NULL);
    Py_DECREF(boards);
    if (rc < 0) return NULL;
    return PyBool_FromLong(tree_root_context_match(&self->tree, node_id, &cb, strict_ply));
}

/* is_expanded(node_id) -> bool */
static PyObject *MCTSTree_is_expanded(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id))
        return NULL;
    if (node_id < 0 || node_id >= self->tree.node_count)
        Py_RETURN_FALSE;
    return PyBool_FromLong(self->tree.expanded[node_id]);
}


/* node_count() -> int */
static PyObject *MCTSTree_node_count(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLong(self->tree.node_count);
}


/* node_capacity() -> int. Allocated node slots (node_cap). memory_bytes() is
 * sized from this, so callers sizing a Hash-cap budget should divide allocated
 * bytes by capacity (not the live node_count, which can be far smaller right
 * after a reserve and would wildly overestimate per-node cost). */
static PyObject *MCTSTree_node_capacity(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLong(self->tree.node_cap);
}


/* Bytes per node slot across every per-node array (N, W, prior, expanded,
 * parent, action_from_parent, num_children, children_offset, virtual_loss,
 * solved, has_solved_child, node_hash). */
#define TREE_NODE_BYTES ( \
    sizeof(int32_t) + sizeof(double) + sizeof(double) + sizeof(int8_t) \
  + sizeof(int32_t) + sizeof(int32_t) + sizeof(int32_t) + sizeof(int32_t) \
  + sizeof(int32_t) + sizeof(int8_t) + sizeof(int8_t) + sizeof(uint64_t))

/* Bytes per cached board: the CBoard and its node's network value (cb_raw). */
#define TREE_CB_ENTRY_BYTES (sizeof(CBoard) + sizeof(double))

/* memory_bytes() -> int — rough total bytes allocated for the tree's own
 * buffers. Sums the realloc'd node arrays (sized to node_cap), the children
 * pool (child_cap), the lazy CBoard cache (cb_cache_cap, a big per-entry
 * cost because CBoard contains history stacks), per-node hashes, and the
 * transposition hash table. Enough for a "halt before OOM" safety check. */
static PyObject *MCTSTree_memory_bytes(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    const TreeData *t = &self->tree;
    int64_t bytes = 0;
    /* Per-node arrays sized to node_cap. */
    bytes += (int64_t)t->node_cap * (int64_t)TREE_NODE_BYTES;
    /* Children pool. */
    bytes += (int64_t)t->child_cap * (sizeof(int32_t) + sizeof(int32_t));
    /* CBoard cache (only if lazily allocated). */
    if (t->cb_slot) {
        bytes += (int64_t)t->cb_slot_cap * (int64_t)sizeof(int32_t);
        bytes += (int64_t)t->cb_pool_cap * (int64_t)TREE_CB_ENTRY_BYTES;
    }
    /* Transposition hash table. */
    bytes += (int64_t)t->ht_cap * sizeof(int32_t);
    return PyLong_FromLongLong(bytes);
}


/* Bytes the tree really holds resident — the quantity the UCI Hash budget
 * and `hashfull` are measured against. Differs from memory_bytes() (allocated
 * capacity) where capacity is not touched:
 *   - per-node arrays: node_cap slots (tree_grow_nodes zero-fills new slots,
 *     so the whole capacity is resident);
 *   - children pool: child_count entries (realloc'd, never zero-filled, so
 *     the untouched tail costs address space only);
 *   - CBoard cache: the slot index (memset to -1 → resident at cb_slot_cap)
 *     plus the LIVE pool entries;
 *   - transposition table: ht_cap (memset at init).
 * Validated against process RSS by the UCI Hash-accounting harness. */
static int64_t tree_footprint_bytes(const TreeData *t) {
    int64_t bytes = (int64_t)t->node_cap * (int64_t)TREE_NODE_BYTES;
    bytes += (int64_t)t->child_count * (int64_t)(sizeof(int32_t) + sizeof(int32_t));
    bytes += (int64_t)t->cb_slot_cap * (int64_t)sizeof(int32_t);
    bytes += (int64_t)t->cb_pool_count * (int64_t)TREE_CB_ENTRY_BYTES;
    bytes += (int64_t)t->ht_cap * (int64_t)sizeof(int32_t);
    return bytes;
}

static PyObject *MCTSTree_footprint_bytes(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLongLong(tree_footprint_bytes(&self->tree));
}

/* memory_stats() -> dict. Diagnostic breakdown of the tree's buffers:
 * allocated capacities and live counts for every buffer memory_bytes() and
 * footprint_bytes() sum, plus the per-element sizes, so tests and the
 * Hash-accounting harness can compare both against measured RSS. */
static PyObject *MCTSTree_memory_stats(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    const TreeData *t = &self->tree;
    return Py_BuildValue(
        "{s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:n,s:n,s:n,s:n}",
        "node_count", (int)t->node_count,
        "node_cap", (int)t->node_cap,
        "child_count", (int)t->child_count,
        "child_cap", (int)t->child_cap,
        "cb_slot_cap", (int)t->cb_slot_cap,
        "cb_pool_count", (int)t->cb_pool_count,
        "cb_pool_cap", (int)t->cb_pool_cap,
        "ht_cap", (int)t->ht_cap,
        "grow_step_max", (int)t->grow_step_max,
        "node_bytes", (Py_ssize_t)TREE_NODE_BYTES,
        "child_bytes", (Py_ssize_t)(sizeof(int32_t) + sizeof(int32_t)),
        "cb_slot_bytes", (Py_ssize_t)sizeof(int32_t),
        "cboard_bytes", (Py_ssize_t)TREE_CB_ENTRY_BYTES);
}

/* tt_entry_stats() -> (live_entries, max_node_id). Diagnostic scan of the
 * transposition table (max_node_id -1 when empty); lets tests assert that
 * every surviving entry addresses a live node after compaction. */
static PyObject *MCTSTree_tt_entry_stats(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    const TreeData *t = &self->tree;
    long long live = 0;
    int32_t mx = -1;
    for (int32_t sl = 0; sl < t->ht_cap; sl++) {
        int32_t nid = t->hash_table[sl];
        if (nid >= 0) { live++; if (nid > mx) mx = nid; }
    }
    return Py_BuildValue("(Li)", live, (int)mx);
}

/* Post-search occupancy census. Nothing is recorded by the search hot path.
 *
 * The cache contains bound roots, evaluated leaves AND TT-reused recipients.
 * Counting it is NOT counting NN requests, visits or saved work. All cached
 * boards are inspected, including nodes outside a subsequently advanced root.
 * The caller must have stopped every worker using this tree. Keeping the GIL
 * prevents Python calls from overlapping, not GIL-released native walkers.
 * Enforcement is asymmetric: only a pending GUMBEL batch is refused (gsim.phase
 * == 1 below). PUCT has no such flag -- select_leaves/integrate, the pucv pool
 * and walker_descend_puct[_tb]/walker_integrate_leaf release the GIL inside one
 * call and leave no tree-level in-flight marker -- so a census taken while a
 * PUCT walker runs on another thread is NOT detected and may read a torn cache.
 * Refusing it would need an atomic in-flight counter on every GIL-released
 * entry (hot-path cost for a diagnostic); the PUCT case is a documented limit.
 *
 * Hashes only select candidates. Structural, context and encoded-row equality
 * are each verified exactly before a group is reused. Two row buffers keep
 * memory O(cached boards), rather than storing a full encoded row per board.
 */
static uint64_t census_hash_bytes(uint64_t h, const void *data, size_t size) {
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t i = 0; i < size; i++) {
        h ^= (uint64_t)bytes[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t census_context_hash(const CBoard *b) {
    uint64_t h = UINT64_C(14695981039346656037);
    /* Exactly the fields compared by cboard_context_match(..., 0). Never hash
     * padding, inactive stack slots, bookkeeping ply or ring-buffer layout. */
#define CENSUS_HASH_FIELD(field) \
    h = census_hash_bytes(h, &b->field, sizeof(b->field))
    CENSUS_HASH_FIELD(bb);
    CENSUS_HASH_FIELD(occ);
    CENSUS_HASH_FIELD(turn);
    CENSUS_HASH_FIELD(castling);
    CENSUS_HASH_FIELD(ep_square);
    CENSUS_HASH_FIELD(halfmove_clock);
    CENSUS_HASH_FIELD(hash);
    CENSUS_HASH_FIELD(hist_len);
    uint8_t fills_history = (uint8_t)cboard_fills_history(b);
    h = census_hash_bytes(h, &fills_history, sizeof(fills_history));
    CENSUS_HASH_FIELD(hash_stack_len);
    h = census_hash_bytes(h, b->hash_stack,
                         (size_t)b->hash_stack_len * sizeof(uint64_t));
    for (int hi = 0; hi < b->hist_len; hi++) {
        int i = (b->hist_head - 1 - hi + CBOARD_HISTORY_MAX) % CBOARD_HISTORY_MAX;
        CENSUS_HASH_FIELD(hist_bb[i]);
        CENSUS_HASH_FIELD(hist_occ[i]);
        CENSUS_HASH_FIELD(hist_turn[i]);
        CENSUS_HASH_FIELD(hist_castling[i]);
        CENSUS_HASH_FIELD(hist_hash[i]);
        CENSUS_HASH_FIELD(hist_was_rep[i]);
    }
#undef CENSUS_HASH_FIELD
    return h;
}

static PyObject *MCTSTree_transposition_census(
    MCTSTreeObject *self, PyObject *args, PyObject *kwargs)
{
    int input_history_mode, n_extra, max_cached_boards = 8192;
    static char *kwlist[] = {
        "input_history_mode", "n_extra", "max_cached_boards", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "ii|i:transposition_census", kwlist,
            &input_history_mode, &n_extra, &max_cached_boards))
        return NULL;
    if (input_history_mode < 0 || input_history_mode > 2) {
        PyErr_SetString(PyExc_ValueError, "input_history_mode must be 0, 1 or 2");
        return NULL;
    }
    if (!IS_SUPPORTED_EXTRA_FEATURES(n_extra)) {
        PyErr_SetString(PyExc_ValueError, "n_extra must be a registered feature width");
        return NULL;
    }
    if (max_cached_boards <= 0) {
        PyErr_SetString(PyExc_ValueError, "max_cached_boards must be positive");
        return NULL;
    }
    if (self->gsim.phase == 1) {
        PyErr_SetString(PyExc_RuntimeError,
                        "transposition_census requires a completed search; batch pending");
        return NULL;
    }

    const TreeData *t = &self->tree;
    const int32_t n = t->cb_pool_count;
    if (n > max_cached_boards) {
        PyErr_Format(PyExc_ValueError,
                     "transposition_census requires all %d cached boards; limit is %d "
                     "(no partial census was taken)", (int)n, max_cached_boards);
        return NULL;
    }
    /* The next-power-of-two tables use fewer than four slots per board.
     * Guard the byte arithmetic before doubling, including on 32-bit hosts. */
    if ((size_t)n > SIZE_MAX / (4 * sizeof(int32_t)))
        return PyErr_NoMemory();
    size_t ht_cap = 1;
    while (ht_cap < (size_t)n * 2) ht_cap <<= 1;
    const size_t mask = ht_cap - 1;
    const size_t count = n > 0 ? (size_t)n : 1;
    const size_t row_bytes = (size_t)(112 + n_extra) * 64 * sizeof(float);
    CaeDagPosition *positions = PyMem_Calloc(count, sizeof(*positions));
    uint64_t *context_hashes = PyMem_Calloc(count, sizeof(*context_hashes));
    uint64_t *row_hashes = PyMem_Calloc(count, sizeof(*row_hashes));
    int32_t *structural_table = PyMem_Malloc(ht_cap * sizeof(*structural_table));
    int32_t *context_table = PyMem_Malloc(ht_cap * sizeof(*context_table));
    int32_t *row_table = PyMem_Malloc(ht_cap * sizeof(*row_table));
    int32_t *contexts_per_position = PyMem_Calloc(count, sizeof(*contexts_per_position));
    float *row = PyMem_Malloc(row_bytes);
    float *representative_row = PyMem_Malloc(row_bytes);
    PyObject *result = NULL;
    if (!positions || !context_hashes || !row_hashes || !structural_table ||
        !context_table || !row_table || !contexts_per_position ||
        !row || !representative_row) {
        PyErr_NoMemory();
        goto cleanup;
    }
    for (size_t i = 0; i < ht_cap; i++)
        structural_table[i] = context_table[i] = row_table[i] = -1;

    int32_t unique_structures = 0, unique_contexts = 0, unique_rows = 0;
    for (int32_t i = 0; i < n; i++) {
        const CBoard *b = &t->cb_pool[i];
        if (!cboard_context_match(b, b, 0)) {
            PyErr_SetString(PyExc_RuntimeError, "invalid cached board context in census");
            goto cleanup;
        }
        cae_dag_position_from_cboard(b, &positions[i]);
        size_t slot = (size_t)positions[i].key & mask;
        while (structural_table[slot] >= 0 &&
               !cae_dag_position_equal(&positions[structural_table[slot]], &positions[i]))
            slot = (slot + 1) & mask;
        if (structural_table[slot] < 0) {
            structural_table[slot] = i;
            unique_structures++;
        }
        const int32_t structural_representative = structural_table[slot];

        context_hashes[i] = census_context_hash(b);
        slot = (size_t)context_hashes[i] & mask;
        while (context_table[slot] >= 0) {
            int32_t j = context_table[slot];
            if (context_hashes[j] == context_hashes[i] &&
                cboard_context_match(&t->cb_pool[j], b, 0))
                break;
            slot = (slot + 1) & mask;
        }
        if (context_table[slot] < 0) {
            context_table[slot] = i;
            unique_contexts++;
            contexts_per_position[structural_representative]++;
        }

        cboard_encode_history_planes_into(b, row, n_extra, input_history_mode);
        row_hashes[i] = census_hash_bytes(UINT64_C(14695981039346656037), row, row_bytes);
        slot = (size_t)row_hashes[i] & mask;
        while (row_table[slot] >= 0) {
            int32_t j = row_table[slot];
            if (row_hashes[j] == row_hashes[i]) {
                cboard_encode_history_planes_into(
                    &t->cb_pool[j], representative_row, n_extra, input_history_mode);
                if (memcmp(row, representative_row, row_bytes) == 0) break;
            }
            slot = (slot + 1) & mask;
        }
        if (row_table[slot] < 0) {
            row_table[slot] = i;
            unique_rows++;
        }
    }

    int32_t multiple_context_positions = 0, max_contexts = 0;
    for (int32_t i = 0; i < n; i++) {
        if (contexts_per_position[i] > 1) multiple_context_positions++;
        if (contexts_per_position[i] > max_contexts) max_contexts = contexts_per_position[i];
    }
    result = Py_BuildValue(
        "{s:s,s:O,s:s,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i}",
        "scope", "all_cached_boards",
        "complete", Py_True,
        "encoded_dtype", "reconstructed_float32_planes",
        "input_history_mode", input_history_mode,
        "n_extra", n_extra,
        "max_cached_boards", max_cached_boards,
        "cached_boards", (int)n,
        "unique_structural_positions", (int)unique_structures,
        "structural_duplicate_nodes", (int)(n - unique_structures),
        "unique_search_contexts", (int)unique_contexts,
        "same_context_duplicate_nodes", (int)(n - unique_contexts),
        "unique_encoded_inputs", (int)unique_rows,
        "same_input_duplicate_nodes", (int)(n - unique_rows),
        "positions_with_multiple_contexts", (int)multiple_context_positions,
        "max_contexts_per_position", (int)max_contexts);

cleanup:
    PyMem_Free(positions);
    PyMem_Free(context_hashes);
    PyMem_Free(row_hashes);
    PyMem_Free(structural_table);
    PyMem_Free(context_table);
    PyMem_Free(row_table);
    PyMem_Free(contexts_per_position);
    PyMem_Free(row);
    PyMem_Free(representative_row);
    return result;
}

/* set_growth_step(max_nodes) -> None. Cap on node slots one arena growth may
 * add (0 = plain doubling, the default every non-UCI caller keeps). */
static PyObject *MCTSTree_set_growth_step(MCTSTreeObject *self, PyObject *args) {
    int step;
    if (!PyArg_ParseTuple(args, "i", &step)) return NULL;
    if (step < 0) {
        PyErr_SetString(PyExc_ValueError, "growth step must be >= 0");
        return NULL;
    }
    self->tree.grow_step_max = step;
    Py_RETURN_NONE;
}

/* node_raw_value(node_id) -> float: the node value the descent uses under
 * interior_raw_value (see tree_raw_value). Diagnostic. */
static PyObject *MCTSTree_node_raw_value(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id)) return NULL;
    if (!validate_node_id(&self->tree, node_id, "node_id")) return NULL;
    return PyFloat_FromDouble(tree_raw_value(&self->tree, node_id));
}

/* Shrink one realloc'd array to `n` elements; keeps the old block on failure
 * (realloc leaves it valid), which only forgoes the memory return. */
#define SHRINK_ARRAY(ptr, type, n) do { \
    type *_p = (type *)realloc((ptr), (size_t)(n) * sizeof(type)); \
    if (_p) (ptr) = _p; \
} while (0)

/* compact_to_subtree(root_id, max_footprint_bytes) -> int
 *
 * Rebuild the arena so it holds ONLY the subtree under `root_id`, which
 * becomes node 0 (parent -1). Cross-move tree reuse otherwise just repoints
 * the root: the discarded siblings stay in the arena and the footprint climbs
 * monotonically across a game. Compaction is in place — nodes keep their
 * relative order (a child is always created after its parent, so new id <=
 * old id and an ascending copy never clobbers unread data); the
 * virtual_loss array is the old->new id map during the rebuild (it is zero
 * for every node at the quiescent points this is called from and is zeroed
 * again on exit). Transient extra memory: the kept children pool and a
 * 4-byte owner index per cached board. The node arrays, slot index and CBoard
 * pool are then shrunk so the freed memory goes back to the allocator.
 *
 * Refuses (returns -1, tree unchanged apart from cleared virtual loss) when
 * the compacted footprint would exceed `max_footprint_bytes` (<= 0: no
 * limit). Returns the new root id (0) on success. Pending Gumbel/stored batch
 * state references old node ids and is discarded, exactly as reset() does. */
static PyObject *MCTSTree_compact_to_subtree(MCTSTreeObject *self, PyObject *args) {
    int rid;
    long long max_bytes = 0;
    if (!PyArg_ParseTuple(args, "i|L", &rid, &max_bytes)) return NULL;
    TreeData *t = &self->tree;
    if (!validate_node_id(t, rid, "root_id")) return NULL;
    rep_clean_forget(self);  /* every kept node is renumbered */
    const int32_t n = t->node_count;
    int32_t *map = t->virtual_loss;

    /* Pass 1: old -> new id map (ascending; parent[id] < id). */
    for (int32_t i = 0; i < rid; i++) map[i] = -1;
    map[rid] = 0;
    int32_t m = 1;
    int64_t kept_children = t->num_children[rid];
    int64_t kept_cb = tree_cb_lookup(t, rid) ? 1 : 0;
    for (int32_t i = rid + 1; i < n; i++) {
        int32_t p = t->parent[i];
        if (p >= rid && p < i && map[p] >= 0) {
            map[i] = m++;
            kept_children += t->num_children[i];
            if (tree_cb_lookup(t, i)) kept_cb++;
        } else {
            map[i] = -1;
        }
    }

    /* A searched root normally has its own cached board; an advanced root
     * that was only expanded by forced collapse does not. Derive it from
     * the nearest cached ancestor (as tree_root_context_match does) so the
     * compacted root stays bound to its history context. */
    CBoard root_cb;
    int have_root_cb = 0;
    if (t->cb_slot) {
        const CBoard *own = tree_cb_lookup(t, rid);
        if (own) {
            root_cb = *own;
            have_root_cb = 1;
        } else {
            int32_t actions[MCTS_MAX_PATH], na = 0, anc = rid;
            int ok = 1;
            while (anc >= 0 && !tree_cb_lookup(t, anc)) {
                if (na >= MCTS_MAX_PATH || t->action_from_parent[anc] < 0) { ok = 0; break; }
                actions[na++] = t->action_from_parent[anc];
                anc = t->parent[anc];
            }
            if (ok && anc >= 0) {
                root_cb = *tree_cb_lookup(t, anc);
                for (int32_t i = na - 1; i >= 0; i--) cboard_push_index(&root_cb, actions[i]);
                have_root_cb = 1;
                kept_cb++;
            }
        }
    }

    const int32_t new_node_cap = m > INITIAL_NODE_CAP ? m : INITIAL_NODE_CAP;
    const int32_t new_child_cap = kept_children > INITIAL_CHILD_CAP
        ? (int32_t)kept_children : INITIAL_CHILD_CAP;
    if (max_bytes > 0) {
        int64_t projected = (int64_t)new_node_cap * (int64_t)TREE_NODE_BYTES
            + kept_children * (int64_t)(sizeof(int32_t) + sizeof(int32_t))
            + (t->cb_slot ? (int64_t)new_node_cap * (int64_t)sizeof(int32_t) : 0)
            + kept_cb * (int64_t)TREE_CB_ENTRY_BYTES
            + (int64_t)t->ht_cap * (int64_t)sizeof(int32_t);
        if (projected > (int64_t)max_bytes) {
            memset(map, 0, (size_t)n * sizeof(int32_t));
            return PyLong_FromLong(-1);
        }
    }

    int32_t *new_action = (int32_t *)malloc((size_t)new_child_cap * sizeof(int32_t));
    int32_t *new_cnode = (int32_t *)malloc((size_t)new_child_cap * sizeof(int32_t));
    int32_t *owner = NULL;
    if (t->cb_pool_count > 0)
        owner = (int32_t *)malloc((size_t)t->cb_pool_count * sizeof(int32_t));
    if (!new_action || !new_cnode || (t->cb_pool_count > 0 && !owner)) {
        free(new_action); free(new_cnode); free(owner);
        memset(map, 0, (size_t)n * sizeof(int32_t));
        return PyErr_NoMemory();
    }

    pthread_mutex_lock(&t->tree_lock);
    gss_free(&self->gsim);
    stored_free(&self->stored);

    /* Pass 2: move per-node data down (new id <= old id). children_offset
     * keeps the OLD offset until pass 3 rebuilds the children pool. */
    for (int32_t i = rid; i < n; i++) {
        int32_t j = map[i];
        if (j < 0) continue;
        int32_t old_parent = t->parent[i];
        t->N[j] = t->N[i];
        t->W[j] = t->W[i];
        t->prior[j] = t->prior[i];
        t->expanded[j] = t->expanded[i];
        t->action_from_parent[j] = (i == rid) ? -1 : t->action_from_parent[i];
        t->parent[j] = (i == rid) ? -1 : map[old_parent];
        t->num_children[j] = t->num_children[i];
        t->children_offset[j] = t->children_offset[i];
        t->solved[j] = t->solved[i];
        t->has_solved_child[j] = t->has_solved_child[i];
        t->node_hash[j] = t->node_hash[i];
    }

    /* Pass 3: children pool rebuilt in new-id order. */
    int32_t k = 0;
    for (int32_t j = 0; j < m; j++) {
        int32_t nc = t->num_children[j];
        int32_t off = t->children_offset[j];
        for (int32_t c = 0; c < nc; c++) {
            new_action[k + c] = t->child_action[off + c];
            new_cnode[k + c] = map[t->child_node[off + c]];
        }
        t->children_offset[j] = nc > 0 ? k : 0;
        k += nc;
    }
    free(t->child_action);
    free(t->child_node);
    t->child_action = new_action;
    t->child_node = new_cnode;
    t->child_count = k;
    t->child_cap = new_child_cap;

    /* Transposition table: keep each surviving entry, remapped; drop the rest. */
    for (int32_t sl = 0; sl < t->ht_cap; sl++) {
        int32_t nid = t->hash_table[sl];
        t->hash_table[sl] = (nid >= rid && nid < n) ? map[nid] : -1;
    }

    /* CBoard cache: compact the pool in slot order (k <= slot), re-index. */
    if (t->cb_slot) {
        int32_t pool_n = t->cb_pool_count;
        if (owner) {
            for (int32_t q = 0; q < pool_n; q++) owner[q] = -1;
            int32_t lim = t->cb_slot_cap < n ? t->cb_slot_cap : n;
            for (int32_t i = 0; i < lim; i++)
                if (t->cb_slot[i] >= 0) owner[t->cb_slot[i]] = i;
        }
        memset(t->cb_slot, -1, (size_t)t->cb_slot_cap * sizeof(int32_t));
        int32_t kc = 0;
        for (int32_t q = 0; q < pool_n; q++) {
            int32_t i = owner[q];
            if (i < rid || map[i] < 0) continue;
            if (kc != q) {
                t->cb_pool[kc] = t->cb_pool[q];
                t->cb_raw[kc] = t->cb_raw[q];
            }
            t->cb_slot[map[i]] = kc++;
        }
        t->cb_pool_count = kc;
        if (have_root_cb && t->cb_slot[0] < 0)
            (void)tree_cb_store(t, 0, &root_cb);  /* derived root board */
    }
    free(owner);

    /* Clear the scratch map and the vacated tail, then return memory. */
    memset(t->virtual_loss, 0, (size_t)n * sizeof(int32_t));
    t->node_count = m;
    #define SHRINK_NODE_FIELD(field, type) SHRINK_ARRAY(t->field, type, new_node_cap)
    SHRINK_NODE_FIELD(N, int32_t);
    SHRINK_NODE_FIELD(W, double);
    SHRINK_NODE_FIELD(prior, double);
    SHRINK_NODE_FIELD(expanded, int8_t);
    SHRINK_NODE_FIELD(parent, int32_t);
    SHRINK_NODE_FIELD(action_from_parent, int32_t);
    SHRINK_NODE_FIELD(num_children, int32_t);
    SHRINK_NODE_FIELD(children_offset, int32_t);
    SHRINK_NODE_FIELD(virtual_loss, int32_t);
    SHRINK_NODE_FIELD(solved, int8_t);
    SHRINK_NODE_FIELD(has_solved_child, int8_t);
    SHRINK_NODE_FIELD(node_hash, uint64_t);
    #undef SHRINK_NODE_FIELD
    if (new_node_cap < t->node_cap) t->node_cap = new_node_cap;  /* m <= n <= node_cap */
    /* Vacated slots [m, node_cap) must look freshly zero-filled, as
     * tree_grow_nodes leaves them (parent/action -1). */
    {
        int32_t tail = t->node_cap - m;
        if (tail > 0) {
            memset(t->N + m, 0, (size_t)tail * sizeof(int32_t));
            memset(t->W + m, 0, (size_t)tail * sizeof(double));
            memset(t->prior + m, 0, (size_t)tail * sizeof(double));
            memset(t->expanded + m, 0, (size_t)tail * sizeof(int8_t));
            memset(t->parent + m, -1, (size_t)tail * sizeof(int32_t));
            memset(t->action_from_parent + m, -1, (size_t)tail * sizeof(int32_t));
            memset(t->num_children + m, 0, (size_t)tail * sizeof(int32_t));
            memset(t->children_offset + m, 0, (size_t)tail * sizeof(int32_t));
            memset(t->solved + m, 0, (size_t)tail * sizeof(int8_t));
            memset(t->has_solved_child + m, 0, (size_t)tail * sizeof(int8_t));
            memset(t->node_hash + m, 0, (size_t)tail * sizeof(uint64_t));
        }
    }
    if (t->cb_slot && t->cb_slot_cap > t->node_cap) {
        SHRINK_ARRAY(t->cb_slot, int32_t, t->node_cap);
        t->cb_slot_cap = t->node_cap;
    }
    if (t->cb_pool && t->cb_pool_cap > 256 && t->cb_pool_count < t->cb_pool_cap) {
        int32_t pc = t->cb_pool_count > 256 ? t->cb_pool_count : 256;
        CBoard *np = (CBoard *)realloc(t->cb_pool, (size_t)pc * sizeof(CBoard));
        if (np) { t->cb_pool = np; t->cb_pool_cap = pc; }
        SHRINK_ARRAY(t->cb_raw, double, t->cb_pool_cap);
    }
    pthread_mutex_unlock(&t->tree_lock);
    return PyLong_FromLong(0);
}


/* gumbel_buffer_full_flushes() -> int: buffer-full flushes of the last (or
 * current) Gumbel search on this tree; reset by start_gumbel_sims. */
static PyObject *MCTSTree_gumbel_buffer_full_flushes(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLongLong((long long)self->gsim.buffer_full_flushes);
}

/* gumbel_eval_batches() -> int: leaf batches the last (or current) Gumbel
 * search on this tree handed to the evaluator; reset by start_gumbel_sims. */
static PyObject *MCTSTree_gumbel_eval_batches(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLongLong((long long)self->gsim.eval_batches);
}

/* Only appended leaves have virtual loss. Drop it on both an intentional
 * stop and an allocation failure partway through building a batch. */
static void gss_discard_batch(MCTSTreeObject *self) {
    GumbelSimState *g = &self->gsim;
    StoredPrepState *s = &self->stored;
    if (g->sel.vloss_weight > 0 && self->tree.virtual_loss != NULL) {
        for (int32_t li = 0; li < s->n_leaves; li++)
            tree_remove_vloss_path(&self->tree, s->path_flat + s->path_offset[li],
                                   s->path_count[li]);
    }
    stored_reset_batch(s);
    g->q_resume = -1;
    g->q_pending_n = 0;
}

/* abandon_gumbel_sims() -> bool. End a Gumbel search that is waiting for the
 * evaluation of a pending batch (phase 1) WITHOUT backing that batch up: the
 * pending leaves' virtual loss is removed from their paths, the batch is
 * discarded, and the search is marked done, so `continue_gumbel_sims` refuses
 * it and the next `start_gumbel_sims` starts clean. Every visit in the tree is
 * then a completed backup: leaves are only visited by `gss_finish_batch`, and
 * terminals were backed up when they were collected. Nodes allocated for the
 * discarded leaves stay unexpanded with N = 0 (a later search evaluates them
 * as new leaves). The candidates are re-ranked by the halving score on the
 * completed simulations (`gss_score_candidates`, rank only), best first; a
 * root proven won / drawn is collapsed to its proof-preserving child.
 * Returns False (nothing changed) when no batch is pending.
 * Opt-in: only a caller that asks for it (the UCI engine on `stop`) calls it. */
static PyObject *MCTSTree_abandon_gumbel_sims(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    GumbelSimState *g = &self->gsim;
    if (g->phase != 1) Py_RETURN_FALSE;
    gss_discard_batch(self);
    /* Rank the unfinished round's candidates by the halving score on the
     * completed simulations, so get_gumbel_remaining()[0] is the round's
     * current best rather than whatever order the last halving left. */
    gss_score_candidates(g, &self->tree, 1);
    /* A root proven won / drawn during this round (a terminal collected while
     * the abandoned batch was prepared) keeps its proof: collapse its
     * candidates to the proof-preserving child exactly as the next round's
     * `gss_begin_round` would (highest prior among the children that preserve
     * the outcome), so the result is that singleton and never the visit
     * leader of the unfinished round. No such child: the candidates stay, and
     * get_gumbel_remaining's witness recovery applies as for any search. */
    {
        TreeData *t = &self->tree;
        for (int32_t i = 0; i < g->n_boards; i++) {
            int32_t rid = g->root_ids[i];
            if (rid < 0 || rid >= t->node_count || g->cands_count[i] == 0) continue;
            int8_t proof = t->solved[rid] == SOLVED_WIN ? SOLVED_LOSS
                         : t->solved[rid] == SOLVED_DRAW ? SOLVED_DRAW : SOLVED_UNKNOWN;
            if (proof == SOLVED_UNKNOWN) continue;
            int32_t off = t->children_offset[rid];
            int32_t best_slot = -1;
            double best_prior = -1.0;
            for (int32_t j = 0; j < t->num_children[rid]; j++) {
                int32_t cid = t->child_node[off + j];
                if (t->solved[cid] == proof && t->prior[cid] > best_prior) {
                    best_slot = j;
                    best_prior = t->prior[cid];
                }
            }
            if (best_slot >= 0) {
                g->cands_flat[g->cands_offset[i]] = t->child_action[off + best_slot];
                g->cands_count[i] = 1;
            }
        }
    }
    g->phase = 2;
    Py_RETURN_TRUE;
}

/* Configure before starting any workers. A normal search starts at the root,
 * a root-parallel PUCT descent at a child. Snapshot both under the GIL. */
static PyObject *MCTSTree_set_repetition_rule(MCTSTreeObject *self, PyObject *args) {
    int rule, offset = 0;
    if (!PyArg_ParseTuple(args, "i|i", &rule, &offset)) return NULL;
    if (rule != REPETITION_DRAW_ANY_TWOFOLD && rule != REPETITION_DRAW_IN_TREE_TWOFOLD) {
        PyErr_Format(PyExc_ValueError,
                     "repetition rule must be %d (any_twofold) or %d (in_tree_twofold), got %d",
                     REPETITION_DRAW_ANY_TWOFOLD, REPETITION_DRAW_IN_TREE_TWOFOLD, rule);
        return NULL;
    }
    if (offset != 0 && offset != 1) {
        PyErr_SetString(PyExc_ValueError, "PUCT root offset must be 0 or 1");
        return NULL;
    }
    self->repetition_rule = rule;
    self->puct_root_offset = offset;
    Py_RETURN_NONE;
}

static PyObject *MCTSTree_get_repetition_rule(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLong(self->repetition_rule);
}

/* invalidate_repetition_draws(node_id, CBoard) -> int. Under the in-tree
 * twofold rule, revert the twofold DRAW leaves of node_id's subtree that the
 * root (CBoard, node_id's position with its game history) no longer supports;
 * see tree_invalidate_pre_root_twofold. Returns the number reverted. Returns 0
 * without walking when node_id with this root board is the clean root (see
 * rep_clean_forget): a walk there would revert nothing. */
static PyObject *MCTSTree_invalidate_repetition_draws(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    PyObject *board_obj;
    if (!PyArg_ParseTuple(args, "iO", &node_id, &board_obj)) return NULL;
    PyObject *boards = PyList_New(1);
    if (!boards) return NULL;
    Py_INCREF(board_obj);
    PyList_SET_ITEM(boards, 0, board_obj);
    CBoard cb;
    int rc = extract_cboards(boards, 1, &cb, NULL);
    Py_DECREF(boards);
    if (rc < 0) return NULL;
    if (rep_clean_matches(self, node_id, &cb))
        return PyLong_FromLong(0);
    int64_t n = tree_invalidate_pre_root_twofold(&self->tree, node_id, &cb);
    if (n < 0) return PyErr_NoMemory();
    self->rep_walks++;
    if (node_id >= 0 && node_id < self->tree.node_count) {
        rep_clean_set(self, node_id, &cb);
    }
    return PyLong_FromLongLong((long long)n);
}

/* repetition_walks() -> int: subtree walks invalidate_repetition_draws has run
 * on this object (skipped calls are not counted). Diagnostic. */
static PyObject *MCTSTree_repetition_walks(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return PyLong_FromLongLong((long long)self->rep_walks);
}

/* reset() -> None  (clear tree for reuse) */
static PyObject *MCTSTree_reset(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    /* Pending batches contain node ids from the discarded tree. Reject
     * their continuation before those ids can be allocated again. */
    gss_free(&self->gsim);
    stored_free(&self->stored);
    rep_clean_forget(self);  /* node ids are reused from 0 */
    self->tree.node_count = 0;
    self->tree.child_count = 0;
    /* Invalidate CBoard cache */
    if (self->tree.cb_slot && self->tree.cb_slot_cap > 0)
        memset(self->tree.cb_slot, -1, (size_t)self->tree.cb_slot_cap * sizeof(int32_t));
    self->tree.cb_pool_count = 0;
    /* Clear transposition hash table to prevent stale lookups */
    if (self->tree.hash_table && self->tree.ht_cap > 0)
        memset(self->tree.hash_table, -1, self->tree.ht_cap * sizeof(int32_t));
    Py_RETURN_NONE;
}


/* reset_compact() -> None
 *
 * Discard high-water buffers and replace the tree with a fresh initial tree.
 * This is intended for existing reset sites that already invalidate root_ids:
 * it preserves that behavior while returning large per-node CBoard caches and
 * overgrown node/child pools to the allocator. */
static PyObject *MCTSTree_reset_compact(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    TreeData fresh;
    if (tree_init(&fresh) < 0) {
        tree_free(&fresh);
        PyErr_NoMemory();
        return NULL;
    }

    /* Cpuct scaling is CONFIG, not tree state — carry it into the fresh
     * tree so compaction cannot silently disable a UCI-set schedule (the
     * struct comment promises it survives both reset paths). */
    fresh.puct_cpuct_factor = self->tree.puct_cpuct_factor;
    fresh.puct_cpuct_base = self->tree.puct_cpuct_base;
    fresh.grow_step_max = self->tree.grow_step_max;
    gss_free(&self->gsim);
    stored_free(&self->stored);
    tree_free(&self->tree);
    self->tree = fresh;
    rep_clean_forget(self);  /* node ids are reused from 0 */
    Py_RETURN_NONE;
}


static PyObject *MCTSTree_set_cpuct_scaling(MCTSTreeObject *self, PyObject *args) {
    double factor, base = 38739.0;
    if (!PyArg_ParseTuple(args, "d|d", &factor, &base)) {
        return NULL;
    }
    self->tree.puct_cpuct_factor = factor;
    self->tree.puct_cpuct_base = (base >= 1.0) ? base : 38739.0;
    Py_RETURN_NONE;
}

static PyObject *MCTSTree_get_cpuct_scaling(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {
    return Py_BuildValue("dd", self->tree.puct_cpuct_factor, self->tree.puct_cpuct_base);
}

/* reserve(node_cap, child_cap=0) -> None.
 *
 * Pre-grows the tree's per-node arrays (and child arrays if child_cap>0)
 * so that no tree_grow_nodes / tree_grow_children realloc fires during
 * subsequent concurrent descent. Required before running multiple walkers
 * against one tree — otherwise a reader can dereference a stale pointer
 * after a mid-descent realloc. Safe to call at any time.
 *
 * Idempotent: shrinking not supported (calls with smaller caps are no-ops). */
static PyObject *MCTSTree_reserve(MCTSTreeObject *self, PyObject *args) {
    int node_cap, child_cap = 0;
    if (!PyArg_ParseTuple(args, "i|i", &node_cap, &child_cap)) return NULL;
    TreeData *t = &self->tree;
    pthread_mutex_lock(&t->tree_lock);
    while (t->node_cap < node_cap) {
        if (tree_grow_nodes(t) < 0) {
            pthread_mutex_unlock(&t->tree_lock);
            PyErr_NoMemory();
            return NULL;
        }
    }
    if (child_cap > t->child_count) {
        int32_t need = child_cap - t->child_count;
        if (tree_grow_children(t, need) < 0) {
            pthread_mutex_unlock(&t->tree_lock);
            PyErr_NoMemory();
            return NULL;
        }
    }
    pthread_mutex_unlock(&t->tree_lock);
    Py_RETURN_NONE;
}


/* get_virtual_loss(node_id) -> int. Accessor for tests of the walker-pool
 * vloss scaffolding (phase 2+3). Returns 0 for out-of-range ids rather than
 * raising — matches is_expanded() / node_q() behavior on bad ids. */
static PyObject *MCTSTree_get_virtual_loss(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    if (!PyArg_ParseTuple(args, "i", &node_id))
        return NULL;
    if (node_id < 0 || node_id >= self->tree.node_count)
        return PyLong_FromLong(0);
    return PyLong_FromLong(self->tree.virtual_loss[node_id]);
}


/* Shared parser for apply/remove_vloss_path(path_int32).
 * On success returns a borrowed pointer to path data + length; on failure
 * sets a Python error and returns NULL. Caller owns the returned
 * PyArrayObject reference in *out_arr — must Py_DECREF it. */
static int32_t *MCTSTree_parse_vloss_path_args(
    PyObject *args, int32_t node_count, int32_t *out_len, PyArrayObject **out_arr
) {
    PyObject *path_obj;
    if (!PyArg_ParseTuple(args, "O", &path_obj)) return NULL;
    PyArrayObject *path_arr = FROMANY_1D(path_obj, NPY_INT32);
    if (!path_arr) return NULL;
    int32_t path_len = (int32_t)PyArray_DIM(path_arr, 0);
    int32_t *path_data = (int32_t *)PyArray_DATA(path_arr);
    for (int32_t i = 0; i < path_len; i++) {
        if (path_data[i] < 0 || path_data[i] >= node_count) {
            Py_DECREF(path_arr);
            PyErr_SetString(PyExc_ValueError, "path contains out-of-range node id");
            return NULL;
        }
    }
    *out_len = path_len;
    *out_arr = path_arr;
    return path_data;
}


/* apply_vloss_path(path_int32) -> None.
 * Path[0] is treated as the root and skipped (walker-pool design: all
 * walkers share the root, so vloss there doesn't steer them apart). */
static PyObject *MCTSTree_apply_vloss_path(MCTSTreeObject *self, PyObject *args) {
    int32_t path_len;
    PyArrayObject *path_arr;
    int32_t *path_data = MCTSTree_parse_vloss_path_args(
        args, self->tree.node_count, &path_len, &path_arr);
    if (!path_data) return NULL;
    tree_apply_vloss_path(&self->tree, path_data, path_len);
    Py_DECREF(path_arr);
    Py_RETURN_NONE;
}


/* remove_vloss_path(path_int32) -> None. Pairs with apply_vloss_path. */
static PyObject *MCTSTree_remove_vloss_path(MCTSTreeObject *self, PyObject *args) {
    int32_t path_len;
    PyArrayObject *path_arr;
    int32_t *path_data = MCTSTree_parse_vloss_path_args(
        args, self->tree.node_count, &path_len, &path_arr);
    if (!path_data) return NULL;
    tree_remove_vloss_path(&self->tree, path_data, path_len);
    Py_DECREF(path_arr);
    Py_RETURN_NONE;
}


/*
 * expand_from_logits(node_id, legal_indices_int32, logits_float32_4672)
 *   -> None
 *
 * Takes the full 4672-logit policy vector, extracts values at legal indices,
 * computes softmax, and expands the node — all in C.
 * Eliminates per-leaf Python _softmax_legal + astype + expand overhead.
 */
static PyObject *MCTSTree_expand_from_logits(MCTSTreeObject *self, PyObject *args) {
    int node_id;
    PyObject *legal_obj, *logits_obj;
    if (!PyArg_ParseTuple(args, "iOO", &node_id, &legal_obj, &logits_obj))
        return NULL;

    PyArrayObject *legal_arr = FROMANY_1D(legal_obj, NPY_INT32);
    PyArrayObject *logits_arr = FROMANY_1D(logits_obj, NPY_FLOAT32);

    if (!legal_arr || !logits_arr) {
        Py_XDECREF(legal_arr);
        Py_XDECREF(logits_arr);
        return NULL;
    }

    int32_t n_legal = (int32_t)PyArray_SIZE(legal_arr);
    const int32_t *legal = (const int32_t *)PyArray_DATA(legal_arr);
    const float *logits = (const float *)PyArray_DATA(logits_arr);
    if (!validate_node_id(&self->tree, node_id, "node_id") ||
        PyArray_SIZE(logits_arr) < 4672 ||
        !validate_policy_indices(legal, n_legal)) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_ValueError, "logits must contain at least 4672 values");
        Py_DECREF(legal_arr);
        Py_DECREF(logits_arr);
        return NULL;
    }

    if (n_legal <= 0) {
        __atomic_store_n(&self->tree.expanded[node_id], 1, __ATOMIC_RELEASE);
        Py_DECREF(legal_arr);
        Py_DECREF(logits_arr);
        Py_RETURN_NONE;
    }

    /* Extract legal logits and compute softmax in float64 */
    double priors_stack[256];
    double *priors = (n_legal <= 256) ? priors_stack : (double *)malloc(n_legal * sizeof(double));
    if (!priors) {
        Py_DECREF(legal_arr);
        Py_DECREF(logits_arr);
        return PyErr_NoMemory();
    }

    for (int32_t i = 0; i < n_legal; i++)
        priors[i] = (double)logits[legal[i]];

    softmax_inplace(priors, n_legal);

    if (tree_expand(&self->tree, (int32_t)node_id, legal, priors, n_legal) < 0) {
        if (priors != priors_stack) free(priors);
        Py_DECREF(legal_arr);
        Py_DECREF(logits_arr);
        return PyErr_NoMemory();
    }

    if (priors != priors_stack) free(priors);
    Py_DECREF(legal_arr);
    Py_DECREF(logits_arr);
    Py_RETURN_NONE;
}


/*
 * batch_wdl_to_q(wdl_logits_float32_Bx3) -> float64 array of Q values
 *
 * Vectorized WDL logits → Q ∈ [-1,1] for a batch of positions.
 * Eliminates 2048 individual _value_scalar_from_wdl_logits Python calls.
 */
static PyObject *MCTSTree_batch_wdl_to_q(MCTSTreeObject *self, PyObject *args) {
    (void)self;  /* static method, doesn't use self */
    PyObject *wdl_obj;
    if (!PyArg_ParseTuple(args, "O", &wdl_obj))
        return NULL;

    PyArrayObject *wdl_arr = FROMANY_2D(wdl_obj, NPY_FLOAT32);
    if (!wdl_arr) return NULL;

    npy_intp batch = PyArray_DIM(wdl_arr, 0);
    if (PyArray_DIM(wdl_arr, 1) != 3) {
        PyErr_SetString(PyExc_ValueError, "wdl must have shape (B, 3)");
        Py_DECREF(wdl_arr);
        return NULL;
    }

    npy_intp out_dims[1] = {batch};
    PyObject *out = PyArray_SimpleNew(1, out_dims, NPY_FLOAT64);
    if (!out) {
        Py_DECREF(wdl_arr);
        return NULL;
    }

    const float *wdl = (const float *)PyArray_DATA(wdl_arr);
    double *q = (double *)PyArray_DATA((PyArrayObject *)out);

    for (npy_intp i = 0; i < batch; i++) {
        q[i] = wdl_logits_to_q((double)wdl[i * 3 + 0],
                               (double)wdl[i * 3 + 1],
                               (double)wdl[i * 3 + 2]);
    }

    Py_DECREF(wdl_arr);
    return out;
}


/*
 * Encode a CBoard into (112 + n_extra) float32 planes (112 LC0 + extra
 * features; n_extra is a registered feature width).
 * Writes into a pre-allocated buffer — no Python/numpy allocation.
 */
#define ENC_PLANES_MAX (112 + FEAT_EXTRA_V3_PASSERS)

/* Every encoder below writes EVERY element of its (112 + n_extra) * 64 row:
 * the lc0_112 fills and the feature planes write each plane in full, so no
 * caller needs a pre-zeroed buffer and nothing memsets the row first (that
 * memset was 18% of the C search's samples). A reused row therefore must not
 * keep anything from the leaf encoded into it before -- the guard is
 * tests/test_encode_full_write.py. */
static void cboard_encode_planes_into(const CBoard *b, float * restrict out, int n_extra) {
    cboard_fill_lc0_112(b, out);
    cboard_compute_features_ext(b, out + 112 * 64, n_extra);
}

static void cboard_encode_planes_lc0_root_into(const CBoard *b, float * restrict out, int n_extra) {
    cboard_fill_lc0_112_root(b, out);
    cboard_compute_features_ext(b, out + 112 * 64, n_extra);
}

static void cboard_encode_planes_lc0_root_legacy_meta_into(const CBoard *b, float * restrict out, int n_extra) {
    cboard_fill_lc0_112_root_legacy_meta(b, out);
    cboard_compute_features_ext(b, out + 112 * 64, n_extra);
}

static void cboard_encode_planes_bf16_into(const CBoard *b, uint16_t * restrict out, int n_extra) {
    float tmp[ENC_PLANES_MAX * 64];
    int n = (112 + n_extra) * 64;
    cboard_encode_planes_into(b, tmp, n_extra);
    for (int32_t i = 0; i < n; i++) {
        out[i] = float_to_bf16_bits(tmp[i]);
    }
}

static void cboard_encode_planes_lc0_root_bf16_into(const CBoard *b, uint16_t * restrict out, int n_extra) {
    float tmp[ENC_PLANES_MAX * 64];
    int n = (112 + n_extra) * 64;
    cboard_encode_planes_lc0_root_into(b, tmp, n_extra);
    for (int32_t i = 0; i < n; i++) {
        out[i] = float_to_bf16_bits(tmp[i]);
    }
}

static void cboard_encode_planes_lc0_root_legacy_meta_bf16_into(const CBoard *b, uint16_t * restrict out, int n_extra) {
    float tmp[ENC_PLANES_MAX * 64];
    int n = (112 + n_extra) * 64;
    cboard_encode_planes_lc0_root_legacy_meta_into(b, tmp, n_extra);
    for (int32_t i = 0; i < n; i++) {
        out[i] = float_to_bf16_bits(tmp[i]);
    }
}




/* Start and both continuations have the same failure boundary. A failed
 * step may have prepared only a prefix of a batch. Never accept evaluations
 * for that prefix or expose the candidates as a completed search. */
static PyObject *gss_advance(MCTSTreeObject *self) {
    GumbelSimState *g = &self->gsim;
    StoredPrepState *s = &self->stored;
    int32_t n;
    Py_BEGIN_ALLOW_THREADS
    for (;;) {
        n = gss_step(&self->tree, s, g, g->enc_data);
        if (n <= 0 || !g->lec) break;
        /* Leaf cache on: the caller evaluates ROWS. A batch the cache answered
         * whole is backed up here, exactly as continue_gumbel_sims would after
         * an empty forward, and the search goes on. */
        if (s->n_rows > 0) {
            n = s->n_rows;
            break;
        }
        gss_finish_batch_mapped(&self->tree, s, g, NULL, NULL, NULL);
        stored_reset_batch(s);
        lec_bump(&g_lec_cached_batches, 1);
    }
    Py_END_ALLOW_THREADS

    if (n < 0) {
        gss_discard_batch(self);
        gss_free(g);
        return PyErr_NoMemory();
    }
    if (n == 0) Py_RETURN_NONE;  /* gss_step set phase 2 */
    g->eval_batches++;
    return PyLong_FromLong(n);
}


/*
 * start_gumbel_sims(root_cboards, root_ids, remaining_per_board,
 *                   gumbels_per_board, root_priors, budget_remaining,
 *                   root_qs, c_scale, c_visit, c_puct, fpu_reduction,
 *                   full_tree, enc_buf[, vloss_weight, target_batch, input_history_lc0_root])
 *
 * Initializes the gumbel simulation state machine and runs until
 * the first batch of positions needs GPU eval.
 * Returns n_leaves (int) or None if simulation completed immediately.
 *
 * vloss_weight (default 0): penalty applied to in-flight child paths during
 * PUCT descent. Only matters when walker threads are running concurrent
 * descends; 0 keeps behavior bit-identical to the pre-vloss code path.
 *
 * leaf_cache, leaf_cache_token, leaf_cache_tb_pieces (the last three optional
 * arguments; default None / 0 / 0 = no cache): a LeafEvalCache, the 64-bit
 * identity of the network and transport this search's results come from
 * (mcts/leaf_cache.py), and the tablebase probe's max_pieces. With a cache,
 * every batch this search returns holds only the leaves the cache could not
 * answer: n_leaves and the encoded rows, pol/wdl, get_pending_legal_indices,
 * pending_leaf_cboards, get_pending_tb_leaves and mark_tb_solved all count
 * ROWS. Refused together with rel_buf. See the LeafEvalCache comment.
 *
 * enc_buf says the form of the rows: 4-D float32 or uint16 (bf16 bits) planes, or
 * (N, PACKED_ROW_WORDS) int64, the packed row of encoding/_packed_row_impl.h, which
 * holds the planes of lc0_root_legacy_meta + v2_threats only: refused with another
 * input_history_lc0_root than 2, and with rel_buf.
 */
static PyObject *MCTSTree_start_gumbel_sims(MCTSTreeObject *self, PyObject *args) {
    PyObject *root_cbs_list, *root_ids_obj, *remaining_list, *gumbels_list;
    PyObject *priors_list, *budget_obj, *root_qs_obj, *enc_buf_obj;
    double c_scale, c_visit, c_puct, fpu_reduction;
    int full_tree;
    int vloss_weight = 0;
    int target_batch = 0;  /* 0 => use GSS_GPU_BATCH default in gss_step */
    int input_history_lc0_root = 0;
    PyObject *rel_buf_obj = Py_None;
    double q_visit_exp = 1.0;  /* optional; 1.0 = standard linear Gumbel value-transform */
    int q_global_scale = 0;    /* optional; 1 = descent scales by root max_visit, not local */
    double q_visit_floor = -1.0; /* optional; >=0 = additive decoupled floor (see GumbelSelectParams) */
    int halving_div = 2;         /* optional; sequential-halving divisor (2 = keep top half) */
    double c_visit_root = -1.0;  /* optional; >=0 = root-halving c_visit override (see GumbelSelectParams) */
    double c_scale_root = -1.0;     /* optional; >=0 = root-only c_scale (else use c_scale) */
    double q_visit_exp_root = 99.0; /* optional; <90 = root-only exponent (else use q_visit_exp) */
    /* optional; how an in-flight walker is VALUED. 0 = LEGACY (parallel-PUCT
     * pessimism) keeps every existing caller bit-identical. */
    int vloss_mode = VLOSS_MODE_LEGACY;
    /* optional; floor on the completed-Q spread the min-max rescale divides by
     * (#1582). 1e-8 = the legacy epsilon, bit-identical. */
    double q_spread_floor = 1e-8;
    /* optional; see GumbelSelectParams. 0 = the running mean, bit-identical. */
    int interior_raw_value = 0;
    /* optional; see GumbelSimState.per_board_rounds. 0 = shared rounds,
     * bit-identical. Needs target_batch 1. */
    int per_board_rounds = 0;
    /* optional, after per_board_rounds; the cross-ply leaf cache (LeafEvalCache or None = off, the
     * default), the 64-bit identity of the net + output transforms this
     * search's evaluations belong to, and the tablebase probe's max pieces
     * (0 = no probe). See the LeafEvalCache comment. */
    PyObject *leaf_cache_obj = Py_None;
    unsigned long long leaf_cache_token = 0;
    int leaf_cache_tb_pieces = 0;

    if (!PyArg_ParseTuple(args, "OOOOOOOddddpO|iiiOdididddidppOKi",
                          &root_cbs_list, &root_ids_obj, &remaining_list,
                          &gumbels_list, &priors_list, &budget_obj, &root_qs_obj,
                          &c_scale, &c_visit, &c_puct, &fpu_reduction, &full_tree,
                          &enc_buf_obj, &vloss_weight, &target_batch, &input_history_lc0_root,
                          &rel_buf_obj, &q_visit_exp, &q_global_scale, &q_visit_floor,
                          &halving_div, &c_visit_root, &c_scale_root, &q_visit_exp_root,
                          &vloss_mode, &q_spread_floor, &interior_raw_value,
                          &per_board_rounds,
                          &leaf_cache_obj, &leaf_cache_token, &leaf_cache_tb_pieces))
        return NULL;

    /* Per-board rounds return after every rep (the target batch 1 rule) and
     * have no rule for gathering several reps of one board into a batch: a
     * larger target would be accepted and then not honoured. */
    if (per_board_rounds && target_batch != 1) {
        PyErr_Format(PyExc_ValueError,
                     "per_board_rounds needs target_batch 1, got %d", target_batch);
        return NULL;
    }

    if (leaf_cache_obj != Py_None) {
        if (!PyObject_TypeCheck(leaf_cache_obj, &LeafEvalCacheType) ||
            ((LeafEvalCacheObject *)leaf_cache_obj)->entries == NULL) {
            PyErr_SetString(PyExc_TypeError,
                            "leaf_cache must be an initialised LeafEvalCache or None");
            return NULL;
        }
        if (rel_buf_obj != Py_None) {
            /* The relations rows ride beside the encoded rows and are not
             * covered by the digest; refuse rather than serve around them. */
            PyErr_SetString(PyExc_ValueError,
                            "leaf_cache cannot be combined with a relations buffer");
            return NULL;
        }
        if (leaf_cache_tb_pieces < 0) {
            PyErr_SetString(PyExc_ValueError, "leaf_cache_tb_pieces must be >= 0");
            return NULL;
        }
    }

    if (!(q_spread_floor > 0.0) || !isfinite(q_spread_floor)) {
        PyErr_SetString(PyExc_ValueError, "q_spread_floor must be finite and > 0");
        return NULL;
    }

    if (vloss_mode != VLOSS_MODE_LEGACY && vloss_mode != VLOSS_MODE_VIRTUAL_MEAN) {
        PyErr_SetString(PyExc_ValueError,
                        "vloss_mode must be 0 (legacy) or 1 (virtual-mean)");
        return NULL;
    }

    /* Validate list args before any indexing — PyList_GET_ITEM has no
     * bounds check, and a mismatched companion list would silently read
     * past the last element into arbitrary PyObject pointers. */
    if (!PyList_Check(root_cbs_list) || !PyList_Check(remaining_list) ||
        !PyList_Check(gumbels_list) || !PyList_Check(priors_list)) {
        PyErr_SetString(PyExc_TypeError,
            "root_cbs / remaining / gumbels / priors must be lists");
        return NULL;
    }
    int32_t n_boards = (int32_t)PyList_Size(root_cbs_list);
    if (n_boards <= 0) {
        PyErr_SetString(PyExc_ValueError, "root_cbs_list must be non-empty");
        return NULL;
    }
    if (PyList_Size(remaining_list) != n_boards ||
        PyList_Size(gumbels_list)   != n_boards ||
        PyList_Size(priors_list)    != n_boards) {
        PyErr_SetString(PyExc_ValueError,
            "remaining/gumbels/priors lists must match root_cbs_list length");
        return NULL;
    }

    /* Parse numpy arrays */
    PyArrayObject *root_ids_arr = FROMANY_1D(root_ids_obj, NPY_INT32);
    PyArrayObject *budget_arr = FROMANY_1D(budget_obj, NPY_INT32);
    PyArrayObject *root_qs_arr = FROMANY_1D(root_qs_obj, NPY_FLOAT64);
    PyArrayObject *enc_arr = NULL;
    if (PyArray_Check(enc_buf_obj)) {
        PyArrayObject *candidate = (PyArrayObject *)enc_buf_obj;
        /* Two dimensions are the packed rows, and only they are int64. */
        if ((PyArray_NDIM(candidate) == 4 || PyArray_NDIM(candidate) == 2) && PyArray_ISCARRAY(candidate)) {
            enc_arr = candidate;
            Py_INCREF(enc_arr);
        } else {
            PyErr_SetString(PyExc_ValueError,
                "enc_buf must be a writable C-contiguous native 4-D array (or 2-D, packed rows)");
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "enc_buf must be a NumPy array");
    }

    if (!root_ids_arr || !budget_arr || !root_qs_arr || !enc_arr) {
        Py_XDECREF(root_ids_arr); Py_XDECREF(budget_arr);
        Py_XDECREF(root_qs_arr); Py_XDECREF(enc_arr);
        return NULL;
    }
    int enc_typenum = PyArray_TYPE(enc_arr);
    int enc_form = ENC_ROW_F32;
    if (PyArray_NDIM(enc_arr) == 2) {
        enc_form = ENC_ROW_PACKED;
        const char *why = NULL;
        if (enc_typenum != NPY_INT64 || PyArray_DIM(enc_arr, 1) != PACKED_ROW_WORDS)
            why = "a 2-D enc_buf must be the packed rows, int64 (>=N, PACKED_ROW_WORDS)";
        else if (input_history_lc0_root != 2)
            why = "packed rows hold the lc0_root_legacy_meta history only: input_history_lc0_root must be 2";
        else if (rel_buf_obj != Py_None)
            why = "packed rows have no relations buffer";
        if (why) {
            Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
            Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
            PyErr_SetString(PyExc_ValueError, why);
            return NULL;
        }
    } else if (enc_typenum == NPY_UINT16) {
        enc_form = ENC_ROW_BF16;
    } else if (enc_typenum != NPY_FLOAT32) {
        Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
        Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
        PyErr_SetString(PyExc_TypeError, "enc_buf must be float32 or uint16 bf16 bits");
        return NULL;
    }

    if (PyArray_DIM(root_ids_arr, 0) < n_boards ||
        PyArray_DIM(budget_arr, 0)   < n_boards ||
        PyArray_DIM(root_qs_arr, 0)  < n_boards) {
        Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
        Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
        PyErr_SetString(PyExc_ValueError,
            "root_ids/budget/root_qs must have at least n_boards elements");
        return NULL;
    }
    if (enc_form != ENC_ROW_PACKED &&
        (!IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(enc_arr, 1) - 112) ||
         PyArray_DIM(enc_arr, 2) != 8 ||
         PyArray_DIM(enc_arr, 3) != 8)) {
        Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
        Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
        PyErr_SetString(PyExc_ValueError,
            "enc_buf must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra_planes = enc_form == ENC_ROW_PACKED ? FEAT_EXTRA_V2 : (int)PyArray_DIM(enc_arr, 1) - 112;

    /* Preflight identity while the previous pending batch is still intact.
     * Refusing a changed context must not discard its continuation or strand
     * its virtual loss. Check the whole batch before any tree/state mutation. */
    if (ensure_cboard_type() < 0) {
        Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
        Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
        return NULL;
    }
    const int32_t *incoming_ids = (const int32_t *)PyArray_DATA(root_ids_arr);
    for (int32_t i = 0; i < n_boards; i++) {
        int32_t rid = incoming_ids[i];
        PyObject *cb_obj = PyList_GET_ITEM(root_cbs_list, i);
        if (Py_TYPE(cb_obj) != _cached_cboard_type) {
            PyErr_SetString(PyExc_TypeError, "all list elements must be CBoard objects");
        } else if (rid != -1 && (rid < 0 || rid >= self->tree.node_count)) {
            PyErr_Format(PyExc_ValueError, "root_id[%d]=%d out of range [-1, %d)",
                         i, rid, self->tree.node_count);
        } else if (rid >= 0 &&
                   !tree_root_context_match(&self->tree, rid,
                                            &((PyCBoard *)cb_obj)->board,
                                            self->repetition_rule == REPETITION_DRAW_IN_TREE_TWOFOLD)) {
            PyErr_Format(PyExc_ValueError,
                         "root_id[%d]=%d has a different board/history context; "
                         "create a fresh root", i, rid);
        }
        if (PyErr_Occurred()) {
            Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
            Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
            return NULL;
        }
        if (rid >= 0 && self->tree.parent[rid] < 0 &&
            !tree_cb_lookup(&self->tree, rid)) {
            /* An unbound root may appear twice in a raw batch, but can bind to
             * only one context. Normal Python roots are already bound, so this
             * duplicate check costs no pairwise work on the production path. */
            for (int32_t j = 0; j < i; j++) {
                if (incoming_ids[j] != rid) continue;
                const CBoard *previous =
                    &((PyCBoard *)PyList_GET_ITEM(root_cbs_list, j))->board;
                if (!cboard_context_match(previous, &((PyCBoard *)cb_obj)->board, 1)) {
                    PyErr_Format(PyExc_ValueError,
                                 "root_id[%d]=%d has a different board/history context "
                                 "from root_id[%d]; create a fresh root", i, rid, j);
                    Py_DECREF(root_ids_arr); Py_DECREF(budget_arr);
                    Py_DECREF(root_qs_arr); Py_DECREF(enc_arr);
                    return NULL;
                }
            }
        }
    }

    /* Stage the replacement separately. A refused start must leave any
     * previous pending batch, its buffers and the root edge priors intact. */
    GumbelSimState next = {0};
    GumbelSimState *g = &next;
    PyObject *dense_priors = NULL;

    /* Initialize */
    g->n_boards = n_boards;
    g->sel.c_scale = c_scale;
    g->sel.c_visit = c_visit;
    g->sel.c_puct = c_puct;
    g->sel.fpu_reduction = fpu_reduction;
  /* No clamp: q_visit_exp <= 0 is meaningful (0 = constant, < 0 = log sentinel).
   * The Python default is 1.0, so unset callers still get linear. The old
   * `(>0)?:1.0` silently forced the ROOT halving to linear for any log/constant
   * config, so those transforms were never actually exercised at the root. */
    g->sel.q_visit_exp = q_visit_exp;
    g->sel.q_global_scale = q_global_scale ? 1 : 0;
    g->sel.q_visit_floor = q_visit_floor;
    g->sel.c_visit_root = c_visit_root;
  /* Root-only transform: fall back to the shared c_scale / q_visit_exp when
   * unset (c_scale_root < 0, q_visit_exp_root >= 90) so legacy callers are
   * bit-identical; set them to give the root a different (e.g. log) transform
   * than the descent. */
    g->sel.c_scale_root = (c_scale_root >= 0.0) ? c_scale_root : c_scale;
    g->sel.q_visit_exp_root = (q_visit_exp_root < 90.0) ? q_visit_exp_root : q_visit_exp;
    g->sel.full_tree = full_tree;
    g->sel.vloss_weight = (vloss_weight > 0) ? vloss_weight : 0;
    g->sel.vloss_mode = vloss_mode;
    g->sel.q_spread_floor = q_spread_floor;
    g->sel.interior_raw_value = interior_raw_value;
    g->halving_div = (halving_div >= 2) ? halving_div : 2;
    g->allocated = 1;
    if (leaf_cache_obj != Py_None) {
        Py_INCREF(leaf_cache_obj);
        g->lec_ref = leaf_cache_obj;   /* released by gss_free, also on refusal */
        g->lec = (LeafEvalCacheObject *)leaf_cache_obj;
        g->lec_token = (uint64_t)leaf_cache_token;
        g->lec_tb_pieces = leaf_cache_tb_pieces;
    }

    g->root_ids = (int32_t *)malloc(n_boards * sizeof(int32_t));
    g->budget_remaining = (int32_t *)malloc(n_boards * sizeof(int32_t));
    g->root_qs = (double *)malloc(n_boards * sizeof(double));
    g->root_cboards = (CBoard *)malloc(n_boards * sizeof(CBoard));
    g->root_priors = NULL;
    g->gumbels = NULL;
    g->cands_offset = (int32_t *)malloc(n_boards * sizeof(int32_t));
    g->cands_count = (int32_t *)malloc(n_boards * sizeof(int32_t));
    g->visits_per_action = (int32_t *)calloc(n_boards, sizeof(int32_t));
    g->active = (int32_t *)malloc(n_boards * sizeof(int32_t));
    g->per_board_rounds = per_board_rounds ? 1 : 0;
    g->board_rep = per_board_rounds ? (int32_t *)calloc(n_boards, sizeof(int32_t)) : NULL;
    g->q_board_idx = NULL;
    g->q_root_ids = NULL;
    g->q_forced = NULL;
    g->q_cap = 0;

    if (!g->root_ids || !g->budget_remaining || !g->root_qs || !g->root_cboards ||
        !g->cands_offset || !g->cands_count || !g->visits_per_action || !g->active ||
        (per_board_rounds && !g->board_rep)) {
        PyErr_NoMemory();
        goto refused;
    }

    memcpy(g->root_ids, PyArray_DATA(root_ids_arr), n_boards * sizeof(int32_t));
    memcpy(g->budget_remaining, PyArray_DATA(budget_arr), n_boards * sizeof(int32_t));
    memcpy(g->root_qs, PyArray_DATA(root_qs_arr), n_boards * sizeof(double));

    /* Validate root_cbs_list items — extract_cboards caches the PyCBoard
     * type pointer and rejects anything else. Do it before dereferencing
     * raw pcb->board through PyList_GET_ITEM. */
    if (extract_cboards(root_cbs_list, n_boards, g->root_cboards, NULL) < 0) {
        goto refused;
    }

    int32_t total_cands = 0;
    for (int32_t i = 0; i < n_boards; i++) {
        PyObject *item = PyList_GET_ITEM(remaining_list, i);
        if (item != Py_None && !PyList_Check(item)) {
            PyErr_Format(PyExc_TypeError, "remaining_list[%d] must be a list or None", i);
            goto refused;
        }
        Py_ssize_t len = item == Py_None ? 0 : PyList_GET_SIZE(item);
        if (len > INT32_MAX - total_cands) {
            PyErr_SetString(PyExc_OverflowError, "too many Gumbel candidates");
            goto refused;
        }
        g->cands_offset[i] = total_cands;
        g->cands_count[i] = (int32_t)len;
        total_cands += (int32_t)len;
    }
    g->cands_flat_cap = total_cands > 0 ? total_cands : 1;
    g->cands_flat = (int32_t *)malloc(g->cands_flat_cap * sizeof(int32_t));
    g->root_priors = (double *)malloc(g->cands_flat_cap * sizeof(double));
    g->gumbels = (double *)malloc(g->cands_flat_cap * sizeof(double));
    if (!g->cands_flat || !g->root_priors || !g->gumbels) {
        PyErr_NoMemory();
        goto refused;
    }
    /* Validate candidate actions at ingest so the hot path can index
     * action_to_slot without per-use range checks. Cost is paid once here. */
    for (int32_t i = 0; i < n_boards; i++) {
        PyObject *item = PyList_GET_ITEM(remaining_list, i);
        if (item == Py_None) continue;
        int32_t off = g->cands_offset[i];
        for (Py_ssize_t j = 0; j < PyList_Size(item); j++) {
            long v = PyLong_AsLong(PyList_GET_ITEM(item, j));
            if (v == -1 && PyErr_Occurred()) {
                goto refused;
            }
            if (v < 0 || v >= GSS_POLICY_SIZE) {
                PyErr_Format(PyExc_ValueError,
                    "remaining_list[%d][%zd]=%ld out of range [0, %d)",
                    i, (Py_ssize_t)j, v, GSS_POLICY_SIZE);
                goto refused;
            }
            g->cands_flat[off + j] = (int32_t)v;
        }
    }

    for (int32_t i = 0; i < n_boards; i++) {
        int32_t off = g->cands_offset[i];
        int32_t count = g->cands_count[i];
        PyObject *item = PyList_GET_ITEM(gumbels_list, i);
        if (item == Py_None) {
            memset(g->gumbels + off, 0, (size_t)count * sizeof(double));
            continue;
        }
        PyArrayObject *garr = FROMANY_1D(item, NPY_FLOAT64);
        if (!garr) {
            goto refused;
        }
        if (PyArray_DIM(garr, 0) < GSS_POLICY_SIZE) {
            Py_DECREF(garr);
            PyErr_SetString(PyExc_ValueError, "gumbels array must have at least GSS_POLICY_SIZE elements");
            goto refused;
        }
        const double *src = (const double *)PyArray_DATA(garr);
        for (int32_t j = 0; j < count; j++)
            g->gumbels[off + j] = src[g->cands_flat[off + j]];
        Py_DECREF(garr);
    }

    /* Encoding buffer (strong ref to keep alive) */
    g->enc_data = PyArray_DATA(enc_arr);
    g->enc_form = enc_form;
    g->input_history_lc0_root = input_history_lc0_root;
    g->n_extra_planes = n_extra_planes;
    {
        PyArrayObject *rel_arr = NULL;
        uint8_t *rel_data = NULL;
        if (!parse_relations_buffer(rel_buf_obj, (int)PyArray_DIM(enc_arr, 0),
                                    &rel_arr, &rel_data)) {
            goto refused;
        }
        g->rel_data = rel_data;
        g->rel_arr_ref = (PyObject *)rel_arr;  /* may be NULL (no relations) */
    }
    g->enc_capacity = (int32_t)PyArray_DIM(enc_arr, 0);
    if (g->enc_capacity < 1) {
        PyErr_SetString(PyExc_ValueError, "start_gumbel_sims: enc_buf must have at least one row");
        goto refused;
    }

    /* Hold the converted arrays until every board has passed validation.
     * Converting a later row can fail even when its input has the right shape. */
    dense_priors = PyTuple_New(n_boards);
    if (!dense_priors) goto refused;
    for (int32_t i = 0; i < n_boards; i++) {
        PyArrayObject *pri = FROMANY_1D(PyList_GET_ITEM(priors_list, i), NPY_FLOAT64);
        if (!pri) goto refused;
        PyTuple_SET_ITEM(dense_priors, i, (PyObject *)pri);
        if (PyArray_DIM(pri, 0) < GSS_POLICY_SIZE) {
            PyErr_SetString(PyExc_ValueError, "priors array must have at least GSS_POLICY_SIZE elements");
            goto refused;
        }
    }

    /* No input refusal beyond this point. Transfer ownership to the tree. */
    g->enc_arr_ref = (PyObject *)enc_arr;
    /* A successful restart can turn virtual loss off. Release the replaced
     * batch's own penalties before its paths and weight are forgotten. Both
     * reset variants already invalidate phase 1 before reusing node ids. */
    if (self->gsim.phase == 1) gss_discard_batch(self);
    gss_free(&self->gsim);
    self->gsim = next;
    g = &self->gsim;

    /* The prior API is dense for a reason: a persistent root can carry child
     * nodes created on the previous ply, whose t->prior values therefore name
     * the PREVIOUS evaluation of this position. gss_score_and_halve uses those
     * edge priors to weight visited child Qs in mctx's mixed value, so leaving
     * them stale makes tree carry score the same statistics differently from a
     * fresh root.
     *
     * Refresh every current root edge from THIS search's dense prior before the
     * state machine begins. This runs while the tree is quiescent (before the
     * GIL is dropped for any descent). We still retain only the candidate priors
     * in GumbelSimState, so there is no n_boards*4672 persistent-memory cost. */
    for (int32_t i = 0; i < n_boards; i++) {
        PyArrayObject *pri = (PyArrayObject *)PyTuple_GET_ITEM(dense_priors, i);
        const double *src = (const double *)PyArray_DATA(pri);

        int32_t rid = g->root_ids[i];
        if (rid >= 0 && __atomic_load_n(&self->tree.expanded[rid], __ATOMIC_ACQUIRE)) {
            int32_t n_ch = self->tree.num_children[rid];
            int32_t ch_off = self->tree.children_offset[rid];
            for (int32_t j = 0; j < n_ch; j++) {
                int32_t action = self->tree.child_action[ch_off + j];
                int32_t cid = self->tree.child_node[ch_off + j];
                self->tree.prior[cid] = src[action];
            }
        }

        int32_t off = g->cands_offset[i];
        for (int32_t j = 0; j < g->cands_count[i]; j++)
            g->root_priors[off + j] = src[g->cands_flat[off + j]];
    }

    Py_DECREF(dense_priors);

    /* Minibatch target (0 => fall back to GSS_GPU_BATCH in gss_step) */
    g->target_batch = (int32_t)target_batch;
    g->q_resume = -1;
    g->q_pending_n = 0;
    g->buffer_full_flushes = 0;
    g->eval_batches = 0;

    /* Keep the existing clean slate for virtual-loss searches on a reused
     * tree. Searches with virtual loss off leave unrelated penalties alone. */
    if (vloss_weight > 0 && self->tree.virtual_loss != NULL) {
        memset(self->tree.virtual_loss, 0,
               (size_t)self->tree.node_count * sizeof(int32_t));
    }

    /* Seed CBoard cache */
    tree_ensure_cb_cache(&self->tree, self->tree.node_count);
    for (int32_t i = 0; i < n_boards; i++) {
        int32_t rid = g->root_ids[i];
        if (rid >= 0 && rid < self->tree.cb_slot_cap)
            (void)tree_cb_store(&self->tree, rid, &g->root_cboards[i]);
    }

    Py_DECREF(root_ids_arr);
    Py_DECREF(budget_arr);
    Py_DECREF(root_qs_arr);

    /* Reset stored state */
    StoredPrepState *s = &self->stored;
    stored_reset_batch(s);

    /* Bind the leaf cache to this search's net identity: a different token
     * (a swapped net, another temperature or transport) empties it first. */
    if (g->lec) lec_adopt_token(g->lec, g->lec_token);

    /* Search-time twofold rule (#1581). A carried root's stale twofold marks
     * are reverted by invalidate_repetition_draws, which the Python driver
     * calls at reuse time -- before it reads the root's solved status. */
    g->repetition_rule = self->repetition_rule;
    rep_clean_note_gumbel_search(self, g);

    /* Begin first halving round */
    g->phase = 1;
    if (gss_begin_round(g, &self->tree) == 0) {
        g->phase = 2;
        Py_RETURN_NONE;
    }

    return gss_advance(self);

refused:
    Py_XDECREF(dense_priors);
    gss_free(&next);
    Py_DECREF(root_ids_arr);
    Py_DECREF(budget_arr);
    Py_DECREF(root_qs_arr);
    Py_DECREF(enc_arr);
    return NULL;
}


/*
 * continue_gumbel_sims(pol_logits, wdl_logits)
 *
 * Feed GPU eval results back and continue simulation.
 * Returns n_leaves (int) for next GPU eval, or None if done.
 */
static PyObject *MCTSTree_continue_gumbel_sims(MCTSTreeObject *self, PyObject *args) {
    PyObject *pol_obj, *wdl_obj;

    if (!PyArg_ParseTuple(args, "OO", &pol_obj, &wdl_obj))
        return NULL;

    PyArrayObject *pol_arr = FROMANY_2D(pol_obj, NPY_FLOAT32);
    PyArrayObject *wdl_arr = FROMANY_2D(wdl_obj, NPY_FLOAT32);

    if (!pol_arr || !wdl_arr) {
        Py_XDECREF(pol_arr); Py_XDECREF(wdl_arr);
        return NULL;
    }

    GumbelSimState *g = &self->gsim;
    StoredPrepState *s = &self->stored;

    if (g->phase != 1) {
        PyErr_SetString(PyExc_RuntimeError, "continue_gumbel_sims called but simulation not in needs_eval state");
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
        return NULL;
    }
    /* gss_finish_batch indexes rows as li*4672 / li*3 (raw stride assumption),
     * so column counts must match EXACTLY; a mismatched array would silently
     * read out of bounds and backprop garbage into the tree. With the leaf
     * cache on the evaluator answered the ROWS, not every leaf. */
    const int32_t rows = g->lec ? s->n_rows : s->n_leaves;
    if (PyArray_DIM(pol_arr, 0) < rows ||
        PyArray_DIM(pol_arr, 1) != GSS_POLICY_SIZE) {
        PyErr_Format(PyExc_ValueError,
            "pol must have shape (>=%d, %d); got (%ld, %ld)",
            rows, GSS_POLICY_SIZE,
            (long)PyArray_DIM(pol_arr, 0), (long)PyArray_DIM(pol_arr, 1));
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
        return NULL;
    }
    if (PyArray_DIM(wdl_arr, 0) < rows || PyArray_DIM(wdl_arr, 1) != 3) {
        PyErr_Format(PyExc_ValueError,
            "wdl must have shape (>=%d, 3); got (%ld, %ld)",
            rows,
            (long)PyArray_DIM(wdl_arr, 0), (long)PyArray_DIM(wdl_arr, 1));
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr);
        return NULL;
    }

    const float *pol_data = (const float *)PyArray_DATA(pol_arr);
    const float *wdl_data = (const float *)PyArray_DATA(wdl_arr);

    /* Finish batch (expand + backprop) and continue simulation */
    Py_BEGIN_ALLOW_THREADS

    if (g->lec)
        gss_finish_batch_mapped(&self->tree, s, g, pol_data, NULL, wdl_data);
    else
        gss_finish_batch(&self->tree, s, pol_data, wdl_data, g->sel.vloss_weight);

    /* Reset stored state for next batch */
    stored_reset_batch(s);

    Py_END_ALLOW_THREADS

    Py_DECREF(pol_arr);
    Py_DECREF(wdl_arr);

    /* Continue simulation */
    return gss_advance(self);
}

static PyObject *MCTSTree_continue_gumbel_sims_legal_bf16(MCTSTreeObject *self, PyObject *args) {
    PyObject *pol_obj, *wdl_obj;

    if (!PyArg_ParseTuple(args, "OO", &pol_obj, &wdl_obj))
        return NULL;

    PyArrayObject *pol_arr = FROMANY_1D(pol_obj, NPY_UINT16);
    PyArrayObject *wdl_arr = FROMANY_2D(wdl_obj, NPY_FLOAT32);

    if (!pol_arr || !wdl_arr) {
        Py_XDECREF(pol_arr); Py_XDECREF(wdl_arr);
        return NULL;
    }

    GumbelSimState *g = &self->gsim;
    StoredPrepState *s = &self->stored;

    if (g->phase != 1) {
        PyErr_SetString(PyExc_RuntimeError, "continue_gumbel_sims_legal_bf16 called but simulation not in needs_eval state");
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr); return NULL;
    }
    /* With the leaf cache on the compact policy covers the ROWS only. */
    const int32_t compact_need = g->lec ? s->row_legal_used : s->legal_flat_used;
    const int32_t rows = g->lec ? s->n_rows : s->n_leaves;
    if (PyArray_DIM(pol_arr, 0) < compact_need) {
        PyErr_Format(PyExc_ValueError,
            "compact policy has %ld entries, need at least %d",
            (long)PyArray_DIM(pol_arr, 0), compact_need);
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr); return NULL;
    }
    /* Column count must be exactly 3 — gss_finish_batch_legal_bf16 reads rows
     * at li*3 (raw stride), so a wider array would silently misalign. */
    if (PyArray_DIM(wdl_arr, 0) < rows || PyArray_DIM(wdl_arr, 1) != 3) {
        PyErr_SetString(PyExc_ValueError, "wdl must have shape (>=n_leaves, 3)");
        Py_DECREF(pol_arr); Py_DECREF(wdl_arr); return NULL;
    }

    const uint16_t *pol_data = (const uint16_t *)PyArray_DATA(pol_arr);
    const float *wdl_data = (const float *)PyArray_DATA(wdl_arr);

    Py_BEGIN_ALLOW_THREADS

    if (g->lec)
        gss_finish_batch_mapped(&self->tree, s, g, NULL, pol_data, wdl_data);
    else
        gss_finish_batch_legal_bf16(&self->tree, s, pol_data, wdl_data, g->sel.vloss_weight);

    stored_reset_batch(s);

    Py_END_ALLOW_THREADS

    Py_DECREF(pol_arr);
    Py_DECREF(wdl_arr);

    return gss_advance(self);
}

static PyObject *MCTSTree_get_pending_legal_indices(MCTSTreeObject *self, PyObject *Py_UNUSED(ignored)) {
    StoredPrepState *s = &self->stored;
    GumbelSimState *g = &self->gsim;
    if (g->phase != 1) {
        PyErr_SetString(PyExc_RuntimeError,
            "get_pending_legal_indices: no batch pending (phase != 1)");
        return NULL;
    }

    if (g->lec) {
        /* Leaf cache on: the ROWS' legal moves, in row order. */
        npy_intp fd[1] = { s->row_legal_used };
        npy_intp rd[1] = { s->n_rows };
        PyArrayObject *fa = (PyArrayObject *)PyArray_SimpleNew(1, fd, NPY_INT32);
        PyArrayObject *ca = (PyArrayObject *)PyArray_SimpleNew(1, rd, NPY_INT32);
        if (!fa || !ca) {
            Py_XDECREF(fa); Py_XDECREF(ca);
            return NULL;
        }
        int32_t *fp = (int32_t *)PyArray_DATA(fa);
        int32_t *cp = (int32_t *)PyArray_DATA(ca);
        for (int32_t r = 0; r < s->n_rows; r++) {
            int32_t li = s->leaf_of_row[r];
            cp[r] = s->legal_count[li];
            memcpy(fp + s->row_legal_offset[r], s->legal_flat + s->legal_offset[li],
                   (size_t)s->legal_count[li] * sizeof(int32_t));
        }
        PyObject *t = PyTuple_Pack(2, (PyObject *)fa, (PyObject *)ca);
        Py_DECREF(fa);
        Py_DECREF(ca);
        return t;
    }

    npy_intp flat_dims[1] = { s->legal_flat_used };
    npy_intp leaf_dims[1] = { s->n_leaves };
    PyArrayObject *flat_arr = (PyArrayObject *)PyArray_SimpleNew(1, flat_dims, NPY_INT32);
    PyArrayObject *count_arr = (PyArrayObject *)PyArray_SimpleNew(1, leaf_dims, NPY_INT32);
    if (!flat_arr || !count_arr) {
        Py_XDECREF(flat_arr); Py_XDECREF(count_arr);
        return NULL;
    }
    if (s->legal_flat_used > 0) {
        memcpy(PyArray_DATA(flat_arr), s->legal_flat, s->legal_flat_used * sizeof(int32_t));
    }
    if (s->n_leaves > 0) {
        memcpy(PyArray_DATA(count_arr), s->legal_count, s->n_leaves * sizeof(int32_t));
    }
    PyObject *tup = PyTuple_Pack(2, (PyObject *)flat_arr, (PyObject *)count_arr);
    Py_DECREF(flat_arr);
    Py_DECREF(count_arr);
    return tup;
}


/*
 * pending_leaf_cboards() -> list[CBoard]
 *
 * The WHOLE pending batch, in encoded-planes row order: element i is the board
 * whose planes were written to row i of the buffer start/continue_gumbel_sims
 * filled, and continue_gumbel_sims consumes row i of pol/wdl for it.
 *
 * ⚑ This exists because a CPU value function that is not a neural network --
 * the native NNUE arms -- cannot read the encoded planes: they need the real
 * position (castling rights, en passant, the halfmove clock and the repetition
 * history all change what the check resolver and the quiescence search see, and
 * none of them survive the plane encoding). Reconstructing a board from planes
 * would hand such an evaluator a position that merely looks right.
 *
 * ⚑ NOT get_pending_tb_leaves(32). That one filters to the SYZYGY-eligible
 * subset -- castling == 0 AND popcount <= max_pieces -- so it silently drops
 * every leaf that still has a castling right, which is most of the opening and
 * middlegame. Reusing it here would evaluate a biased subset of the batch and
 * leave the rest at whatever the caller padded with. Two different questions,
 * two methods.
 */
static PyObject *MCTSTree_pending_leaf_cboards(MCTSTreeObject *self,
                                               PyObject *Py_UNUSED(ignored)) {
    StoredPrepState *s = &self->stored;
    GumbelSimState *g = &self->gsim;
    if (g->phase != 1) {
        PyErr_SetString(PyExc_RuntimeError,
            "pending_leaf_cboards: no batch pending (phase != 1)");
        return NULL;
    }
    PyTypeObject *cb_type = _cached_cboard_type;
    if (!cb_type) {
        PyErr_SetString(PyExc_RuntimeError,
            "CBoard type not cached; call start_gumbel_sims first");
        return NULL;
    }
    int32_t n = stored_rows(s, g);
    PyObject *lst = PyList_New(n);
    if (!lst) return NULL;
    for (int32_t i = 0; i < n; i++) {
        PyCBoard *cp = (PyCBoard *)cb_type->tp_alloc(cb_type, 0);
        if (!cp) { Py_DECREF(lst); return NULL; }
        cp->board = s->leaf_cboards[stored_row_leaf(s, g, i)];
        PyList_SET_ITEM(lst, i, (PyObject *)cp);
    }
    return lst;
}


/*
 * get_pending_tb_leaves(max_pieces) -> (indices: np.int32, list[CBoard])
 *
 * Between start/continue_gumbel_sims returning n_leaves > 0 and the caller
 * calling continue_gumbel_sims with NN outputs, StoredPrepState holds the
 * leaf CBoards corresponding to rows [0..n_leaves-1] of the encoded-planes
 * buffer. This method returns the Syzygy-eligible subset (popcount(occ) ≤
 * max_pieces AND castling == 0), paired with their original indices.
 *
 * Filtering in C skips the PyCBoard alloc + Python iteration for ineligible
 * leaves — during opening/middlegame almost every leaf fails the popcount
 * check, so the per-batch cost drops to a single popcount loop.
 */
static PyObject *MCTSTree_get_pending_tb_leaves(MCTSTreeObject *self, PyObject *args) {
    int max_pieces;
    if (!PyArg_ParseTuple(args, "i", &max_pieces))
        return NULL;
    StoredPrepState *s = &self->stored;
    GumbelSimState *g = &self->gsim;
    if (g->phase != 1) {
        PyErr_SetString(PyExc_RuntimeError,
            "get_pending_tb_leaves: no batch pending (phase != 1)");
        return NULL;
    }
    PyTypeObject *cb_type = _cached_cboard_type;
    if (!cb_type) {
        PyErr_SetString(PyExc_RuntimeError,
            "CBoard type not cached; call start_gumbel_sims first");
        return NULL;
    }
    /* Indices are ROWS (the evaluator's wdl rows the caller overrides). With
     * the leaf cache on no eligible leaf is ever answered by the cache, so
     * every eligible leaf has a row. */
    int32_t n = stored_rows(s, g);

    int32_t *elig_idx = n > 0 ? (int32_t *)malloc((size_t)n * sizeof(int32_t)) : NULL;
    if (n > 0 && !elig_idx) return PyErr_NoMemory();
    int32_t n_elig = 0;
    for (int32_t i = 0; i < n; i++) {
        const CBoard *cb = &s->leaf_cboards[stored_row_leaf(s, g, i)];
        if (cb->castling != 0) continue;
        uint64_t occ = cb->occ[0] | cb->occ[1];
        if (popcount64(occ) > max_pieces) continue;
        elig_idx[n_elig++] = i;
    }

    npy_intp dims[1] = { n_elig };
    PyArrayObject *idx_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!idx_arr) { free(elig_idx); return NULL; }
    if (n_elig > 0) {
        memcpy(PyArray_DATA(idx_arr), elig_idx, n_elig * sizeof(int32_t));
    }
    PyObject *lst = PyList_New(n_elig);
    if (!lst) { free(elig_idx); Py_DECREF(idx_arr); return NULL; }
    for (int32_t j = 0; j < n_elig; j++) {
        PyCBoard *cp = (PyCBoard *)cb_type->tp_alloc(cb_type, 0);
        if (!cp) { free(elig_idx); Py_DECREF(idx_arr); Py_DECREF(lst); return NULL; }
        cp->board = s->leaf_cboards[stored_row_leaf(s, g, elig_idx[j])];
        PyList_SET_ITEM(lst, j, (PyObject *)cp);
    }
    PyObject *tup = PyTuple_Pack(2, (PyObject *)idx_arr, lst);
    free(elig_idx);
    Py_DECREF(idx_arr);
    Py_DECREF(lst);
    return tup;
}


/*
 * mark_tb_solved(indices: np.int32, statuses: np.int8) -> int (count marked)
 *
 * For each i in indices, look up the corresponding leaf in the current
 * pending batch (must be in phase 1, paired with get_pending_tb_leaves) and
 * mark its tree node solved with statuses[i] (one of SOLVED_WIN, SOLVED_LOSS,
 * SOLVED_DRAW from STM perspective). Then propagate the solved status up
 * each leaf's path. UNKNOWN entries are skipped silently.
 *
 * The two arrays must have the same length and indices[k] must reference a
 * leaf row in [0, n_leaves). The leaf's path is taken from
 * StoredPrepState.path_flat — same source the eventual backprop uses.
 */
static PyObject *MCTSTree_mark_tb_solved(MCTSTreeObject *self, PyObject *args) {
    PyObject *indices_obj, *statuses_obj;
    if (!PyArg_ParseTuple(args, "OO", &indices_obj, &statuses_obj)) return NULL;
    StoredPrepState *s = &self->stored;
    GumbelSimState *g = &self->gsim;
    if (g->phase != 1) {
        PyErr_SetString(PyExc_RuntimeError,
            "mark_tb_solved: no batch pending (phase != 1)");
        return NULL;
    }
    PyArrayObject *idx_arr = FROMANY_1D(indices_obj, NPY_INT32);
    if (!idx_arr) return NULL;
    PyArrayObject *st_arr = FROMANY_1D(statuses_obj, NPY_INT8);
    if (!st_arr) { Py_DECREF(idx_arr); return NULL; }
    npy_intp n_idx = PyArray_DIM(idx_arr, 0);
    if (n_idx != PyArray_DIM(st_arr, 0)) {
        Py_DECREF(idx_arr); Py_DECREF(st_arr);
        PyErr_SetString(PyExc_ValueError,
            "mark_tb_solved: indices and statuses length mismatch");
        return NULL;
    }
    const int32_t *indices = (const int32_t *)PyArray_DATA(idx_arr);
    const int8_t  *statuses = (const int8_t *)PyArray_DATA(st_arr);
    int32_t marked = 0;
    for (npy_intp k = 0; k < n_idx; k++) {
        int32_t i = indices[k];
        int8_t status = statuses[k];
        if (status == SOLVED_UNKNOWN) continue;
        if (status != SOLVED_WIN && status != SOLVED_LOSS && status != SOLVED_DRAW) {
            Py_DECREF(idx_arr); Py_DECREF(st_arr);
            PyErr_SetString(PyExc_ValueError, "invalid solved status");
            return NULL;
        }
        if (i < 0 || i >= stored_rows(s, g)) continue;
        const int32_t li = stored_row_leaf(s, g, i);   /* indices are rows */
        const int32_t *path = s->path_flat + s->path_offset[li];
        int32_t plen = s->path_count[li];
        if (plen <= 0) continue;
        tree_mark_solved_and_propagate(&self->tree, path, plen, status);
        marked++;
    }
    Py_DECREF(idx_arr);
    Py_DECREF(st_arr);
    return PyLong_FromLong(marked);
}


/*
     * get_gumbel_remaining(allow_incomplete=False) -> list[list[int]]
 *
 * After simulation completes, get the remaining candidates per board.
 */
static PyObject *MCTSTree_get_gumbel_remaining(MCTSTreeObject *self, PyObject *args) {
    int allow_incomplete = 0;
    if (!PyArg_ParseTuple(args, "|p", &allow_incomplete)) return NULL;
    GumbelSimState *g = &self->gsim;
    if (!g->allocated) {
        PyErr_SetString(PyExc_RuntimeError, "No gumbel simulation state");
        return NULL;
    }
    if (g->phase == 2) {
        TreeData *t = &self->tree;
        for (int32_t i = 0; i < g->n_boards; i++) {
            int32_t rid = g->root_ids[i];
            if (rid < 0 || g->cands_count[i] == 0) continue;
            int8_t proof = t->solved[rid] == SOLVED_WIN ? SOLVED_LOSS
                         : t->solved[rid] == SOLVED_DRAW ? SOLVED_DRAW : SOLVED_UNKNOWN;
            if (proof == SOLVED_UNKNOWN) continue;
            int32_t action = g->cands_flat[g->cands_offset[i]];
            int32_t off = t->children_offset[rid];
            int witnessed = 0;
            for (int32_t j = 0; j < t->num_children[rid]; j++) {
                if (t->child_action[off + j] == action &&
                    t->solved[t->child_node[off + j]] == proof) {
                    witnessed = 1;
                    break;
                }
            }
            /* An out-of-budget tablebase lookup may have supplied a witness.
             * Recover it without running another simulation. */
            if (!witnessed) {
                int32_t best = -1;
                double prior = -1.0;
                for (int32_t j = 0; j < t->num_children[rid]; j++) {
                    int32_t cid = t->child_node[off + j];
                    if (t->solved[cid] == proof && t->prior[cid] > prior) {
                        best = j;
                        prior = t->prior[cid];
                    }
                }
                if (best >= 0) {
                    g->cands_flat[g->cands_offset[i]] = t->child_action[off + best];
                    g->cands_count[i] = 1;
                    witnessed = 1;
                }
            }
            if (!witnessed && allow_incomplete) {
                /* Empty support is an explicit incomplete result, never the
                 * unproven candidate. Retain storage for a later search. */
                g->cands_flat[g->cands_offset[i]] = -1;
                continue;
            }
            if (!witnessed) {
                PyErr_Format(PyExc_RuntimeError,
                    "solved root %d has no outcome-preserving child witness within simulation budget", rid);
                return NULL;
            }
        }
    }
    PyObject *result = PyList_New(g->n_boards);
    for (int32_t i = 0; i < g->n_boards; i++) {
        int32_t off = g->cands_offset[i];
        int32_t cnt = g->cands_count[i];
        if (allow_incomplete && cnt > 0 && g->cands_flat[off] < 0) cnt = 0;
        PyObject *lst = PyList_New(cnt);
        for (int32_t j = 0; j < cnt; j++) {
            PyList_SET_ITEM(lst, j, PyLong_FromLong(g->cands_flat[off + j]));
        }
        PyList_SET_ITEM(result, i, lst);
    }
    return result;
}


/* find_child(node_id, action) -> child_node_id or -1 */
static PyObject *MCTSTree_find_child(MCTSTreeObject *self, PyObject *args) {
    int32_t node_id, action;
    if (!PyArg_ParseTuple(args, "ii", &node_id, &action))
        return NULL;
    TreeData *t = &self->tree;
    if (node_id < 0 || node_id >= t->node_count)
        return PyLong_FromLong(-1);
    int32_t n_ch = t->num_children[node_id];
    int32_t off = t->children_offset[node_id];
    for (int32_t i = 0; i < n_ch; i++) {
        if (t->child_action[off + i] == action)
            return PyLong_FromLong(t->child_node[off + i]);
    }
    return PyLong_FromLong(-1);
}

/* ================================================================
 * Eval-plugin seam
 * ================================================================ */

/* Names a caller may pass instead of a capsule, and the module that publishes
 * each. A provider outside this table is still installable — pass its capsule
 * directly — so adding one needs no edit here; the table only exists so the
 * common case reads as set_value_provider("nnue", path). */
/* Providers this build knows by name. ⚑ The ATTRIBUTE is part of the entry, not
 * a constant: one module publishes several capsules (the raw evaluator and the
 * two resolver-backed arms), so a hard-wired "value_provider_capsule" would
 * accept every arm's name and install the same provider for all of them —
 * exactly a value accepted and then ignored. Any provider not listed here is
 * still installable by passing its capsule directly. */
static const struct {
    const char *name;
    const char *module;
    const char *attribute;
} CAE_VALUE_PROVIDER_MODULES[] = {
    {"nnue",         "chess_anti_engine.nnue._nnue_ext", "value_provider_capsule"},
    {"nnue-static",  "chess_anti_engine.nnue._nnue_ext", "static_arm_capsule"},
    {"nnue-qsearch", "chess_anti_engine.nnue._nnue_ext", "qsearch_arm_capsule"},
    {NULL, NULL, NULL}
};

/* Resolve a str-or-capsule argument to the export its publishing module owns.
 * Returns NULL with an exception set. */
static const CaeValueProviderExport *resolve_provider_export(PyObject *spec) {
    PyObject *capsule = NULL;      /* owned only when we imported it ourselves */

    if (PyUnicode_Check(spec)) {
        const char *name = PyUnicode_AsUTF8(spec);
        if (!name) return NULL;
        const char *module = NULL, *attribute = NULL;
        for (int i = 0; CAE_VALUE_PROVIDER_MODULES[i].name; i++)
            if (strcmp(CAE_VALUE_PROVIDER_MODULES[i].name, name) == 0) {
                module = CAE_VALUE_PROVIDER_MODULES[i].module;
                attribute = CAE_VALUE_PROVIDER_MODULES[i].attribute;
            }
        if (!module) {
            PyErr_Format(PyExc_ValueError,
                         "no value provider named '%s'; pass its capsule to install "
                         "a provider this build does not know by name", name);
            return NULL;
        }
        PyObject *mod = PyImport_ImportModule(module);
        if (!mod) return NULL;
        capsule = PyObject_GetAttrString(mod, attribute);
        Py_DECREF(mod);
        if (!capsule) return NULL;
    } else {
        capsule = spec;
        Py_INCREF(capsule);
    }

    void *raw = PyCapsule_GetPointer(capsule, CAE_VALUE_PROVIDER_CAPSULE_NAME);
    Py_DECREF(capsule);
    if (!raw) {
        /* CPython's own message is "called with incorrect name", which says
         * neither what was passed nor what was wanted. */
        PyErr_Clear();
        PyErr_Format(PyExc_ValueError,
                     "not a value-provider capsule: expected one named \"%s\", as "
                     "published by a provider module's value_provider_capsule",
                     CAE_VALUE_PROVIDER_CAPSULE_NAME);
        return NULL;
    }

    const CaeValueProviderExport *ex = (const CaeValueProviderExport *)raw;
    /* ⚑ The ABI is checked because the capsule crosses a .so boundary: the two
     * extensions are built together here, but nothing in the mechanism forces
     * that, and a stale one would be reinterpreted field-by-field rather than
     * rejected. */
    if (ex->abi_version != CAE_VALUE_PROVIDER_ABI
        || ex->struct_size != (uint32_t)sizeof(CaeValueProviderExport)) {
        PyErr_Format(PyExc_ImportError,
                     "value-provider ABI mismatch (capsule abi=%u size=%u, "
                     "this build abi=%u size=%u); rebuild C extensions",
                     ex->abi_version, ex->struct_size,
                     (unsigned)CAE_VALUE_PROVIDER_ABI,
                     (unsigned)sizeof(CaeValueProviderExport));
        return NULL;
    }
    if (!ex->provider || !ex->provider->init || !ex->provider->eval
        || !ex->provider->retain || !ex->provider->destroy) {
        PyErr_SetString(PyExc_ImportError,
                        "value provider is missing a required vtable entry "
                        "(init/eval/retain/destroy are all mandatory)");
        return NULL;
    }
    /* ⚑⚑ REFUSED AT THE DOOR, NOT BY BEING UNREACHABLE. The tree evaluates from
     * several search threads with the GIL released, so a provider that declares
     * eval() non-reentrant cannot be driven here at all — see requires_gil in
     * _value_provider.h.
     *
     * This check is deliberately HERE, after the capsule has been resolved and
     * before anything is installed, because that is the only point BOTH routes
     * pass through: the name table above, and a capsule handed in directly.
     * Filtering by name would leave the direct-capsule route open, which is the
     * route the table's own comment invites callers to use — and the guard
     * would then be a rule the code states and does not apply. */
    if (cae_value_requires_gil(ex->provider)) {
        PyErr_Format(PyExc_ValueError,
                     "value provider '%s' declares eval() non-reentrant "
                     "(requires_gil) and cannot be installed in MCTSTree, which "
                     "evaluates from several threads with the GIL released; drive "
                     "it through a single-threaded surface such as "
                     "_nnue_ext.arm_open()/arm_eval()",
                     ex->provider->name ? ex->provider->name : "?");
        return NULL;
    }
    return ex;
}

static PyObject *MCTSTree_set_value_provider(MCTSTreeObject *self, PyObject *args) {
    PyObject *spec;
    const char *weights_path;
    if (!PyArg_ParseTuple(args, "Os", &spec, &weights_path))
        return NULL;

    const CaeValueProviderExport *ex = resolve_provider_export(spec);
    if (!ex) return NULL;
    const CaeValueProvider *vp = ex->provider;

    char err[512] = {0};
    void *ctx;
    Py_BEGIN_ALLOW_THREADS
    ctx = vp->init(weights_path, err, sizeof(err));
    Py_END_ALLOW_THREADS
    if (!ctx) {
        PyErr_Format(PyExc_ValueError, "value provider '%s' failed to load weights: %s",
                     vp->name, err[0] ? err : "unknown error");
        return NULL;
    }
    MCTSTree_drop_value_provider(self);
    self->value_provider = vp;
    self->value_provider_ctx = ctx;
    self->value_provider_export = ex;
    Py_RETURN_NONE;
}

static PyObject *MCTSTree_clear_value_provider(MCTSTreeObject *self,
                                               PyObject *Py_UNUSED(ignored)) {
    MCTSTree_drop_value_provider(self);
    Py_RETURN_NONE;
}

static PyObject *MCTSTree_value_provider_name(MCTSTreeObject *self,
                                              PyObject *Py_UNUSED(ignored)) {
    if (!self->value_provider) Py_RETURN_NONE;
    return PyUnicode_FromString(self->value_provider->name);
}

static PyObject *MCTSTree_value_provider_kernel(MCTSTreeObject *self,
                                                PyObject *Py_UNUSED(ignored)) {
    if (!self->value_provider || !self->value_provider->kernel_name) Py_RETURN_NONE;
    return PyUnicode_FromString(self->value_provider->kernel_name());
}

/* Raise for a refusal, using the provider's OWN exception class for the
 * in-check case. The resolver that has to catch this lives in a third module
 * and will catch by type; a ValueError carrying an explanatory string would
 * make it match on message text, which is not a contract anyone can keep. */
static void raise_provider_status(const CaeValueProviderExport *ex,
                                  const CaeValueProvider *vp, int status) {
    if (status == CAE_VALUE_ERR_IN_CHECK && ex && ex->in_check_error) {
        PyErr_Format((PyObject *)ex->in_check_error,
                     "value provider '%s' refuses a position in check: resolve check "
                     "nodes recursively (search the evasions, which may themselves "
                     "give check) instead of evaluating", vp->name);
        return;
    }
    PyErr_Format(PyExc_ValueError, "value provider '%s' refused: %s",
                 vp->name, cae_value_status_name(status));
}

static PyObject *MCTSTree_value_provider_eval(MCTSTreeObject *self, PyObject *args) {
    PyObject *board_obj;
    if (!PyArg_ParseTuple(args, "O", &board_obj))
        return NULL;
    if (!self->value_provider) {
        PyErr_SetString(PyExc_ValueError,
                        "no value provider set; call set_value_provider(name, path) first");
        return NULL;
    }
    if (ensure_cboard_type() != 0) return NULL;
    if (Py_TYPE(board_obj) != _cached_cboard_type) {
        PyErr_Format(PyExc_TypeError, "expected a CBoard, got %s",
                     Py_TYPE(board_obj)->tp_name ? Py_TYPE(board_obj)->tp_name : "?");
        return NULL;
    }
    const CBoard *board = &((PyCBoard *)board_obj)->board;

    /* ⚑ SNAPSHOT AND RETAIN BEFORE DROPPING THE GIL. Another thread may call
     * clear_value_provider() or install a different one while this evaluation
     * is in flight; without holding a reference, its destroy() unmaps the
     * weights under us and the read that follows is a use-after-free — which on
     * a 62 MB read-only mapping most often returns data rather than crashing,
     * i.e. a wrong evaluation rather than a visible failure. */
    const CaeValueProviderExport *ex = self->value_provider_export;
    const CaeValueProvider *vp = self->value_provider;
    void *ctx = cae_value_retain(vp, self->value_provider_ctx);
    if (!ctx) {
        PyErr_Format(PyExc_ValueError,
                     "value provider '%s' cannot be retained for evaluation", vp->name);
        return NULL;
    }

    int32_t value = 0;
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = cae_value_eval(vp, ctx, board, &value);
    Py_END_ALLOW_THREADS
    cae_value_destroy(vp, ctx);

    if (status != CAE_VALUE_OK) {
        raise_provider_status(ex, vp, status);
        return NULL;
    }
    return PyLong_FromLong((long)value);
}

static PyMethodDef MCTSTree_methods[] = {
    {"set_value_provider", (PyCFunction)MCTSTree_set_value_provider, METH_VARARGS,
     "set_value_provider(provider, weights_path) -> None\n\n"
     "Install a CPU value provider on the tree's eval seam. `provider` is either\n"
     "a known name ('nnue') or the value_provider_capsule published by the\n"
     "extension that implements it — the tree IMPORTS the provider rather than\n"
     "compiling it in, so the code it calls is the same copy, with the same\n"
     "kernel selection and the same weight cache, that the provider's own module\n"
     "exposes. A later provider (a leaf qsearch, a mate-search extension, a\n"
     "composition of both) publishes the same capsule shape and needs no change\n"
     "here. Replacing a provider releases the previous context."},
    {"clear_value_provider", (PyCFunction)MCTSTree_clear_value_provider, METH_NOARGS,
     "clear_value_provider() -> None — drop the provider and release its context.\n\n"
     "Safe against a concurrent value_provider_eval: an evaluation in flight\n"
     "holds its own reference, so this drops the tree's, not the last one."},
    {"value_provider_name", (PyCFunction)MCTSTree_value_provider_name, METH_NOARGS,
     "value_provider_name() -> str or None\n\n"
     "The name read off the POINTER THE TREE IS HOLDING, not off the argument\n"
     "that was passed to set_value_provider — so it reports what would actually\n"
     "be called."},
    {"value_provider_kernel", (PyCFunction)MCTSTree_value_provider_kernel, METH_NOARGS,
     "value_provider_kernel() -> str or None\n\n"
     "Which compute kernel the installed provider will really use ('avx2' /\n"
     "'scalar'), asked of the vtable the tree holds. It therefore reports the\n"
     "state of the provider's own module — the thing that does the work — and\n"
     "changes when that module's set_simd() is called. None if the provider has\n"
     "no kernel choice to report."},
    {"value_provider_eval", (PyCFunction)MCTSTree_value_provider_eval, METH_VARARGS,
     "value_provider_eval(cboard) -> int\n\n"
     "Evaluate a position through the installed provider, from inside the tree\n"
     "extension.\n\n"
     "⚑ WHETHER A POSITION IN CHECK RAISES DEPENDS ON THE PROVIDER, and that is\n"
     "the seam working as designed rather than an inconsistency. The RAW 'nnue'\n"
     "provider refuses one — as its OWN InCheckError, so a caller catches by type\n"
     "rather than by message text — because the NNUE evaluation is undefined\n"
     "there. The resolver-backed arms ('nnue-static', 'nnue-qsearch') answer it,\n"
     "because resolving the check recursively is exactly what they add.\n\n"
     "The raw provider's refusal is the enforcement backstop for that invariant,\n"
     "not a substitute for it: a caller that leans on it has a hole in its\n"
     "search."},
    {"find_child", (PyCFunction)MCTSTree_find_child, METH_VARARGS,
     "find_child(node_id, action) -> child_node_id or -1"},
    {"add_root", (PyCFunction)MCTSTree_add_root, METH_VARARGS,
     "add_root(N, W[, CBoard]) -> int node_id; bind context before search shortcuts"},
    {"expand", (PyCFunction)MCTSTree_expand, METH_VARARGS,
     "expand(node_id, actions_int32, priors_float64) -> None"},
    {"expand_from_logits", (PyCFunction)MCTSTree_expand_from_logits, METH_VARARGS,
     "expand_from_logits(node_id, legal_int32, logits_float32) -> None"},
    {"batch_wdl_to_q", (PyCFunction)MCTSTree_batch_wdl_to_q, METH_VARARGS,
     "batch_wdl_to_q(wdl_float32_Bx3) -> float64 Q values"},
    {"select_leaves", (PyCFunction)MCTSTree_select_leaves, METH_VARARGS,
     "select_leaves(root_ids_int32, c_puct, fpu_root, fpu_tree) -> [(leaf_id, action_path, node_path)]"},
    {"backprop", (PyCFunction)MCTSTree_backprop, METH_VARARGS,
     "backprop(node_path_int32, value) -> None"},
    {"backprop_many", (PyCFunction)MCTSTree_backprop_many, METH_VARARGS,
     "backprop_many([node_paths], [values]) -> None"},
    {"start_gumbel_sims", (PyCFunction)MCTSTree_start_gumbel_sims, METH_VARARGS,
     "start_gumbel_sims(...) -> n_leaves or None. Start gumbel simulation state machine."},
    {"continue_gumbel_sims", (PyCFunction)MCTSTree_continue_gumbel_sims, METH_VARARGS,
     "continue_gumbel_sims(pol, wdl) -> n_leaves or None. Feed GPU results, continue sim."},
    {"continue_gumbel_sims_legal_bf16", (PyCFunction)MCTSTree_continue_gumbel_sims_legal_bf16, METH_VARARGS,
     "continue_gumbel_sims_legal_bf16(compact_policy_bf16_bits, wdl_float32) -> n_leaves or None."},
    {"get_pending_legal_indices", (PyCFunction)MCTSTree_get_pending_legal_indices, METH_NOARGS,
     "get_pending_legal_indices() -> (legal_flat_int32, legal_counts_int32) for the current pending batch "
     "(per encoded row: with a leaf cache, the leaves it answered are not in the batch)."},
    {"pending_leaf_cboards", (PyCFunction)MCTSTree_pending_leaf_cboards, METH_NOARGS,
     "pending_leaf_cboards() -> list[CBoard]\n\n"
     "The WHOLE pending leaf batch, in encoded-planes ROW ORDER: element i is\n"
     "the board whose planes went to row i, and continue_gumbel_sims reads row\n"
     "i of pol/wdl for it. For a CPU value function that cannot read planes --\n"
     "the native NNUE arms need castling, en passant, the halfmove clock and\n"
     "the repetition history, none of which the encoding carries.\n\n"
     "⚑ Not get_pending_tb_leaves(32): that one returns only the SYZYGY-eligible\n"
     "subset (castling == 0 and few enough pieces), which drops most of the\n"
     "opening and middlegame.\n\n"
     "With a leaf cache the batch is the rows the network is asked for: a leaf\n"
     "the cache answered has no row and is not listed."},
    {"get_pending_tb_leaves", (PyCFunction)MCTSTree_get_pending_tb_leaves, METH_VARARGS,
     "get_pending_tb_leaves(max_pieces) -> (np.int32 indices, list[CBoard]). Syzygy-eligible subset of the current pending batch; "
     "the indices are encoded ROWS (with a leaf cache, rows and leaves differ; eligible leaves always have one)."},
    {"mark_tb_solved", (PyCFunction)MCTSTree_mark_tb_solved, METH_VARARGS,
     "mark_tb_solved(indices: np.int32, statuses: np.int8) -> int. Mark each indexed leaf with its TB-derived solved status (1=WIN, -1=LOSS, 2=DRAW; 0=skip) and propagate upward."},
    {"get_gumbel_remaining", (PyCFunction)MCTSTree_get_gumbel_remaining, METH_VARARGS,
     "get_gumbel_remaining() -> list[list[int]]. Get remaining candidates after sim."},
    {"get_children_visits", (PyCFunction)MCTSTree_get_children_visits, METH_VARARGS,
     "get_children_visits(node_id) -> (actions_int32, visits_int32)"},
    {"get_children_priors", (PyCFunction)MCTSTree_get_children_priors, METH_VARARGS,
     "get_children_priors(node_id) -> (actions_int32, priors_float64)"},
    {"get_children_q", (PyCFunction)MCTSTree_get_children_q, METH_VARARGS,
     "get_children_q(node_id, default_q) -> (actions_int32, visits_int32, q_float64)"},
    {"node_q", (PyCFunction)MCTSTree_node_q, METH_VARARGS,
     "node_q(node_id) -> float"},
    {"get_solved_status", (PyCFunction)MCTSTree_get_solved_status, METH_VARARGS,
     "get_solved_status(node_id) -> int (0=unknown, 1=win, -1=loss, 2=draw, STM perspective)"},
    {"mark_solved_path", (PyCFunction)MCTSTree_mark_solved_path, METH_VARARGS,
     "mark_solved_path(node_path: NDArray[np.int32], status: int) -> None. Mark leaf solved with status (1/-1/2 = WIN/LOSS/DRAW from STM, 0=skip) and propagate upward."},
    {"root_context_matches", (PyCFunction)MCTSTree_root_context_matches, METH_VARARGS,
     "root_context_matches(node_id, CBoard, strict_ply=False) -> bool; unbound roots may bind on "
     "first search; strict_ply also requires the same absolute ply (in-tree twofold rule)"},
    {"is_expanded", (PyCFunction)MCTSTree_is_expanded, METH_VARARGS,
     "is_expanded(node_id) -> bool"},
    {"memory_bytes", (PyCFunction)MCTSTree_memory_bytes, METH_NOARGS,
     "memory_bytes() -> int. Approximate total bytes allocated for tree buffers."},
    {"memory_stats", (PyCFunction)MCTSTree_memory_stats, METH_NOARGS,
     "memory_stats() -> dict. Capacities, live counts and element sizes of the tree buffers."},
    {"tt_entry_stats", (PyCFunction)MCTSTree_tt_entry_stats, METH_NOARGS,
     "tt_entry_stats() -> (live_entries, max_node_id). Transposition-table scan (diagnostic)."},
    {"transposition_census", (PyCFunction)(void (*)(void))MCTSTree_transposition_census,
     METH_VARARGS | METH_KEYWORDS,
     "transposition_census(input_history_mode, n_extra, max_cached_boards=8192) -> dict.\n\n"
     "Read-only full census of cached board occupancy after a completed search.\n"
     "Expensive and opt-in: call outside timed search, never from an eval loop.\n"
     "Counts structures, exact TT contexts and reconstructed float32 plane rows;\n"
     "not visits, NN requests or saved evaluations. Includes roots and TT recipients.\n"
     "Refuses an exceeded bound or pending Gumbel batch. Caller must stop all native\n"
     "walkers; holding the GIL alone does not exclude GIL-released workers.\n"
     "PUCT walkers (select/integrate, pucv pool, walker_*) are NOT detected: no\n"
     "in-flight flag exists, so a concurrent PUCT descent is a documented limit.\n"
     "Reconstructed planes are not a log of actual BF16/relations input transport."},
    {"node_raw_value", (PyCFunction)MCTSTree_node_raw_value, METH_VARARGS,
     "node_raw_value(node_id) -> float. The network's own value of a node, before any search below it."},
    {"footprint_bytes", (PyCFunction)MCTSTree_footprint_bytes, METH_NOARGS,
     "footprint_bytes() -> int. Bytes the tree really holds resident (the UCI Hash measure)."},
    {"set_growth_step", (PyCFunction)MCTSTree_set_growth_step, METH_VARARGS,
     "set_growth_step(max_nodes) -> None. Cap node slots added per arena growth (0 = doubling)."},
    {"compact_to_subtree", (PyCFunction)MCTSTree_compact_to_subtree, METH_VARARGS,
     "compact_to_subtree(root_id, max_footprint_bytes=0) -> int. Keep only root_id's subtree "
     "(new root id 0); -1 = refused because the compacted footprint exceeds the limit."},
    {"abandon_gumbel_sims", (PyCFunction)MCTSTree_abandon_gumbel_sims, METH_NOARGS,
     "abandon_gumbel_sims() -> bool. End a search waiting on a pending batch without backing "
     "it up (virtual loss removed, batch discarded); False when nothing is pending."},
    {"gumbel_buffer_full_flushes", (PyCFunction)MCTSTree_gumbel_buffer_full_flushes, METH_NOARGS,
     "Buffer-full flushes of the last Gumbel search (the evaluator cap re-batched it)."},
    {"gumbel_eval_batches", (PyCFunction)MCTSTree_gumbel_eval_batches, METH_NOARGS,
     "Leaf batches the last Gumbel search handed to the evaluator."},
    {"set_repetition_rule", (PyCFunction)MCTSTree_set_repetition_rule, METH_VARARGS,
     "set_repetition_rule(rule, puct_root_offset=0) -> None. 0 = any earlier occurrence "
     "(legacy), 1 = only at or after the root (LC0). Offset 1 for PUCT from a root child. Survives reset()."},
    {"get_repetition_rule", (PyCFunction)MCTSTree_get_repetition_rule, METH_NOARGS,
     "get_repetition_rule() -> int"},
    {"invalidate_repetition_draws", (PyCFunction)MCTSTree_invalidate_repetition_draws, METH_VARARGS,
     "invalidate_repetition_draws(node_id, CBoard) -> int. In-tree twofold rule: revert the "
     "subtree's twofold DRAW leaves this root no longer supports (pre-root occurrence only). "
     "Skips the walk (returns 0) for a root that has not moved (same node, ply and game "
     "history) since its last walk or in-tree search, with nothing else added to the tree since."},
    {"repetition_walks", (PyCFunction)MCTSTree_repetition_walks, METH_NOARGS,
     "repetition_walks() -> int. Subtree walks invalidate_repetition_draws has run on this "
     "object; skipped calls are not counted. Diagnostic."},
    {"node_count", (PyCFunction)MCTSTree_node_count, METH_NOARGS,
     "node_count() -> int"},
    {"node_capacity", (PyCFunction)MCTSTree_node_capacity, METH_NOARGS,
     "node_capacity() -> int. Allocated node slots (node_cap)."},
    {"reset", (PyCFunction)MCTSTree_reset, METH_NOARGS,
     "reset() -> None"},
    {"reset_compact", (PyCFunction)MCTSTree_reset_compact, METH_NOARGS,
     "reset_compact() -> None. Reset and release high-water tree buffers."},
    {"reserve", (PyCFunction)MCTSTree_reserve, METH_VARARGS,
     "reserve(node_cap, child_cap=0) -> None (pre-grow for concurrent use)"},
    {"set_cpuct_scaling", (PyCFunction)MCTSTree_set_cpuct_scaling, METH_VARARGS,
     "set_cpuct_scaling(factor, base=38739) -> None. Lc0 classic c(N)=c_puct+factor*log((N+base)/base); factor<=0 disables (fixed c_puct)."},
    {"get_cpuct_scaling", (PyCFunction)MCTSTree_get_cpuct_scaling, METH_NOARGS,
     "get_cpuct_scaling() -> (factor, base)"},
    {"get_virtual_loss", (PyCFunction)MCTSTree_get_virtual_loss, METH_VARARGS,
     "get_virtual_loss(node_id) -> int"},
    {"apply_vloss_path", (PyCFunction)MCTSTree_apply_vloss_path, METH_VARARGS,
     "apply_vloss_path(path: int32[]) -> None (skips path[0] = root)"},
    {"remove_vloss_path", (PyCFunction)MCTSTree_remove_vloss_path, METH_VARARGS,
     "remove_vloss_path(path: int32[]) -> None (floors at 0; pair with apply_vloss_path)"},
    {"walker_descend_puct", (PyCFunction)MCTSTree_walker_descend_puct, METH_VARARGS,
     "walker_descend_puct(root_id, root_cboard, c_puct, fpu_root, fpu_reduction, vloss_weight, enc_out, rel_out=None, input_history_mode=0) -> (leaf_id, node_path, legal, terminal_q_or_None)"},
    {"walker_descend_puct_tb", (PyCFunction)MCTSTree_walker_descend_puct_tb, METH_VARARGS,
     "walker_descend_puct_tb(root_id, root_cboard, c_puct, fpu_root, fpu_reduction, vloss_weight, enc_out, tb_max_pieces, rel_out=None, input_history_mode=0) -> (leaf_id, node_path, legal, terminal_q_or_None, eligible_cboard_or_None)"},
    {"walker_integrate_leaf", (PyCFunction)MCTSTree_walker_integrate_leaf, METH_VARARGS,
     "walker_integrate_leaf(node_path, legal, pol_logits, wdl_logits, vloss_weight) -> None"},
    {"batch_descend_puct", (PyCFunction)MCTSTree_batch_descend_puct, METH_VARARGS,
     "batch_descend_puct(root_id, root_cboard, n, c_puct, fpu_root, fpu_red, vloss, enc_buf, leaf_ids, path_buf, path_lens, legal_buf, legal_lens, term_qs, is_term, vloss_mode=0, cache_keys=None, rel_buf=None, input_history_mode=0, stop_at_pending=0) -> int. Single-call N-leaf descent with vloss; GIL released. stop_at_pending=1 ends the batch before the first leaf already selected in it; the return value is the number of rows filled. Optional cache_keys is uint64[N,2] encoded-row fingerprint output."},
    {"batch_descend_puct_tb", (PyCFunction)MCTSTree_batch_descend_puct_tb, METH_VARARGS,
     "batch_descend_puct_tb(root_id, root_cboard, n, tb_max_pieces, c_puct, fpu_root, fpu_red, vloss, enc_buf, leaf_ids, path_buf, path_lens, legal_buf, legal_lens, term_qs, is_term, vloss_mode=0, cache_keys=None, rel_buf=None, input_history_mode=0, stop_at_pending=0) -> (rows, boards), or (rows, boards, n_filled) with stop_at_pending=1. Sparse caller-owned reset-clock eligible POST-descent snapshots; old ABI unchanged."},
    {"batch_integrate_leaves", (PyCFunction)MCTSTree_batch_integrate_leaves, METH_VARARGS,
     "batch_integrate_leaves(n, path_buf, path_lens, legal_buf, legal_lens, is_term, pol, wdl, vloss) -> None. Companion to batch_descend_puct: integrates GPU results for non-terminal leaves; GIL released."},
    {NULL}
};


static PyTypeObject MCTSTreeType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_mcts_tree.MCTSTree",
    .tp_doc = "Array-based MCTS tree for fast select/expand/backprop.",
    .tp_basicsize = sizeof(MCTSTreeObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)MCTSTree_init,
    .tp_dealloc = (destructor)MCTSTree_dealloc,
    .tp_methods = MCTSTree_methods,
};


/* ================================================================
 * LeafEvalCache: the cross-ply leaf cache object (see the comment at
 * LEC_WAYS). Python owns one per network (mcts/leaf_cache.py) and hands it,
 * with that search's token, to every start_gumbel_sims.
 * ================================================================ */

static int LeafEvalCache_init(LeafEvalCacheObject *self, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"capacity", "fingerprint_bits", NULL};
    long long capacity = 0;
    int fp_bits = 64;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "L|i", kwlist, &capacity, &fp_bits))
        return -1;
    if (self->entries != NULL) {
        PyErr_SetString(PyExc_RuntimeError, "LeafEvalCache is already initialised");
        return -1;
    }
    if (capacity < 1 || capacity > LEC_MAX_CAPACITY) {
        PyErr_Format(PyExc_ValueError, "LeafEvalCache capacity must be in [1, %d], got %lld",
                     LEC_MAX_CAPACITY, capacity);
        return -1;
    }
    if (fp_bits < 0 || fp_bits > 64) {
        PyErr_SetString(PyExc_ValueError, "fingerprint_bits must be in [0, 64]");
        return -1;
    }
    int32_t want_sets = (int32_t)((capacity + LEC_WAYS - 1) / LEC_WAYS);
    int32_t n_sets = 1;
    while (n_sets < want_sets) n_sets <<= 1;
    LecEntry *entries = (LecEntry *)calloc((size_t)n_sets * LEC_WAYS, sizeof(LecEntry));
    float *logits = (float *)malloc((size_t)n_sets * LEC_WAYS * LEC_MAX_LEGAL * sizeof(float));
    if (!entries || !logits) {
        free(entries);
        free(logits);
        PyErr_NoMemory();
        return -1;
    }
    if (!self->lock_init) {
        if (pthread_mutex_init(&self->lock, NULL) != 0) {
            free(entries);
            free(logits);
            PyErr_SetString(PyExc_RuntimeError, "LeafEvalCache: mutex init failed");
            return -1;
        }
        self->lock_init = 1;
    }
    self->n_sets = n_sets;
    self->entries = entries;
    self->logits = logits;
    self->token = 0;
    self->token_set = 0;
    self->stamp = 0;
    self->live = 0;
    self->fp_mask = (fp_bits >= 64) ? UINT64_MAX : ((UINT64_C(1) << fp_bits) - 1);
    return 0;
}

static void LeafEvalCache_dealloc(LeafEvalCacheObject *self) {
    free(self->entries);
    free(self->logits);
    if (self->lock_init) pthread_mutex_destroy(&self->lock);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int lec_require_init(const LeafEvalCacheObject *self) {
    if (self->entries == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "LeafEvalCache is not initialised");
        return 0;
    }
    return 1;
}

/* clear() -> None. Empty every entry (counted as a clear); the token is kept. */
static PyObject *LeafEvalCache_clear(LeafEvalCacheObject *self, PyObject *Py_UNUSED(args)) {
    if (!lec_require_init(self)) return NULL;
    pthread_mutex_lock(&self->lock);
    lec_wipe_locked(self);
    pthread_mutex_unlock(&self->lock);
    lec_bump(&g_lec_clears, 1);
    Py_RETURN_NONE;
}

/* stats() -> dict: capacity (entries the table holds), entries (live), token
 * (the net identity it is bound to; None before the first search). */
static PyObject *LeafEvalCache_stats(LeafEvalCacheObject *self, PyObject *Py_UNUSED(args)) {
    if (!lec_require_init(self)) return NULL;
    pthread_mutex_lock(&self->lock);
    long long capacity = (long long)self->n_sets * LEC_WAYS;
    long long live = (long long)self->live;
    int token_set = self->token_set;
    unsigned long long token = (unsigned long long)self->token;
    pthread_mutex_unlock(&self->lock);
    PyObject *tok = token_set ? PyLong_FromUnsignedLongLong(token) : (Py_INCREF(Py_None), Py_None);
    if (!tok) return NULL;
    PyObject *out = Py_BuildValue("{s:L,s:L,s:O}", "capacity", capacity, "entries", live,
                                  "token", tok);
    Py_DECREF(tok);
    return out;
}

static PyMethodDef LeafEvalCache_methods[] = {
    {"clear", (PyCFunction)LeafEvalCache_clear, METH_NOARGS,
     "clear() -> None. Empty the cache (counted in leaf_cache_counters()['clears'])."},
    {"stats", (PyCFunction)LeafEvalCache_stats, METH_NOARGS,
     "stats() -> dict with capacity, entries (live) and token (None before first use)."},
    {NULL}
};

static PyTypeObject LeafEvalCacheType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_mcts_tree.LeafEvalCache",
    .tp_doc = "LeafEvalCache(capacity, fingerprint_bits=64): network results of Gumbel "
              "search leaves kept across plies, keyed by net token + board fingerprint "
              "+ encoded-row digest. fingerprint_bits < 64 only forces fingerprint "
              "collisions (tests of the digest check).",
    .tp_basicsize = sizeof(LeafEvalCacheObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)LeafEvalCache_init,
    .tp_dealloc = (destructor)LeafEvalCache_dealloc,
    .tp_methods = LeafEvalCache_methods,
};


/* ================================================================
 * Module definition
 * ================================================================ */

/*
 * batch_process_ply(cboards_list, pol_logits, wdl_logits, actions, values,
 *                   mcts_probs,
 *                   df_enabled, df_q_weight, df_pol_scale, df_min, df_slope,
 *                   [input_history_lc0_root, n_extra, with_relations,
 *                    df_norm_scale, df_norm_slope, df_norm_clip,
 *                    swdl_draw_mode, swdl_cp_slope, swdl_cp_draw_width,
 *                    exact_draw])
 *   -> (sample_x, sample_probs, sample_wdl_net, sample_wdl_search,
 *       sample_priority, sample_priority_policy_kl, sample_priority_q_delta,
 *       sample_keep_prob, sample_legal_mask,
 *       sample_ply, sample_pov, game_over)
 *
 * Fused per-ply processing: legal mask, masked softmax, KL divergence,
 * Q-surprise, search WDL, push move, game-over check, position encoding.
 * Runs with GIL released for thread parallelism.
 */
static PyObject *py_batch_process_ply(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *pol_obj, *wdl_obj, *actions_obj, *values_obj;
    PyObject *mcts_probs_obj;
    int df_enabled;
    int input_history_lc0_root = 0;
    int n_extra = FEAT_EXTRA_V1;
    int with_relations = 0;
    double df_q_weight, df_pol_scale, df_min, df_slope;
    /* Scale-free normalization, all optional and all 0.0 = OFF. Appended
     * AFTER the existing optional ints so every existing caller keeps working
     * unchanged and takes the original arithmetic. */
    double df_norm_scale = 0.0, df_norm_slope = 0.0, df_norm_clip = 0.0;
    /* search_wdl draw channel. 0 = SWDL_DRAW_NET_RAW, the production
     * construction; anything else is opt-in and must be passed explicitly, so
     * every existing caller keeps the original arithmetic bit-for-bit. */
    int swdl_draw_mode = SWDL_DRAW_NET_RAW;
    double swdl_cp_slope = 0.0, swdl_cp_draw_width = 0.0;
    /* Per-row "the search value is a PROVEN draw" flags (#1777), uint8, or
     * None. A flagged row stores search WDL (0, 1, 0) in either draw mode:
     * a repetition / tablebase / stalemate draw is a certain draw, not the
     * net's raw draw mass with the rest split W/L around q = 0. */
    PyObject *exact_draw_obj = Py_None;

    if (!PyArg_ParseTuple(args, "OOOOOOidddd|iiidddiddO",
                          &cboards_list, &pol_obj, &wdl_obj, &actions_obj,
                          &values_obj, &mcts_probs_obj,
                          &df_enabled, &df_q_weight, &df_pol_scale, &df_min, &df_slope,
                          &input_history_lc0_root, &n_extra, &with_relations,
                          &df_norm_scale, &df_norm_slope, &df_norm_clip,
                          &swdl_draw_mode, &swdl_cp_slope, &swdl_cp_draw_width,
                          &exact_draw_obj))
        return NULL;
    if (swdl_draw_mode != SWDL_DRAW_NET_RAW &&
        swdl_draw_mode != SWDL_DRAW_PARAMETRIC_Q) {
        PyErr_Format(PyExc_ValueError,
                     "swdl_draw_mode must be %d (net_raw) or %d (parametric_q), got %d",
                     SWDL_DRAW_NET_RAW, SWDL_DRAW_PARAMETRIC_Q, swdl_draw_mode);
        return NULL;
    }
    /* Refuse rather than fall back: a parametric mode armed with an unusable
     * curve would silently write net_raw targets while the config claims the
     * arm is live -- the "accepted then ignored" defect this repo is built
     * against. width 0 is legal for cp_to_wdl but sends coth/csch to infinity. */
    double swdl_coth = 0.0, swdl_csch = 0.0;
    if (swdl_draw_mode == SWDL_DRAW_PARAMETRIC_Q) {
        if (!(swdl_cp_slope > 0.0) || !(swdl_cp_draw_width > 0.0)) {
            /* PyErr_Format does not support floating-point conversions. */
            char message[256];
            PyOS_snprintf(message, sizeof(message),
                         "swdl_draw_mode=parametric_q requires cp_slope>0 and "
                         "cp_draw_width>0, got %g and %g",
                         swdl_cp_slope, swdl_cp_draw_width);
            PyErr_SetString(PyExc_ValueError, message);
            return NULL;
        }
        double sw = swdl_cp_slope * swdl_cp_draw_width;
        double sh = sinh(sw);
        if (!(sh > 0.0) || !isfinite(sh)) {
            char message[256];
            PyOS_snprintf(message, sizeof(message),
                         "swdl_draw_mode=parametric_q: slope*draw_width_cp=%g is "
                         "outside the representable range of sinh", sw);
            PyErr_SetString(PyExc_ValueError, message);
            return NULL;
        }
        swdl_coth = cosh(sw) / sh;
        swdl_csch = 1.0 / sh;
    }
    if (df_norm_scale > 0.0 && !(df_norm_slope > 0.0)) {
        /* Arming the branch with a zero slope would clamp every keep_prob to
         * df_min and discard ~97.5% of plies. Refuse loudly rather than let a
         * half-populated config quietly gut the ply supply. */
        PyErr_SetString(PyExc_ValueError,
                        "df_norm_scale > 0 requires df_norm_slope > 0");
        return NULL;
    }
    if (!IS_SUPPORTED_EXTRA_FEATURES(n_extra)) {
        PyErr_Format(PyExc_ValueError,
                     "n_extra must be a registered feature width (34, 63, 65, 67, 69, or 71), got %d",
                     n_extra);
        return NULL;
    }

    PyArrayObject *pol_arr = FROMANY_2D(pol_obj, NPY_FLOAT32);
    PyArrayObject *wdl_arr = FROMANY_2D(wdl_obj, NPY_FLOAT32);
    PyArrayObject *act_arr = FROMANY_1D(actions_obj, NPY_INT32);
    PyArrayObject *val_arr = FROMANY_1D(values_obj, NPY_FLOAT64);
    PyArrayObject *probs_arr = FROMANY_2D(mcts_probs_obj, NPY_FLOAT32);
    PyArrayObject *exact_arr = exact_draw_obj == Py_None ? NULL : FROMANY_1D(exact_draw_obj, NPY_UINT8);

    if (!pol_arr || !wdl_arr || !act_arr || !val_arr || !probs_arr ||
        (exact_draw_obj != Py_None && !exact_arr)) {
        Py_XDECREF(pol_arr); Py_XDECREF(wdl_arr); Py_XDECREF(act_arr);
        Py_XDECREF(val_arr); Py_XDECREF(probs_arr); Py_XDECREF(exact_arr);
        return NULL;
    }

    /* Heap pointer declared first so the common fail: label can free()
     * unconditionally (free(NULL) is a no-op) even if we goto fail
     * before allocation. */
    CBoard *boards = NULL;

    int32_t n = (int32_t)PyArray_DIM(pol_arr, 0);
    if (PyList_Size(cboards_list) < n) {
        PyErr_SetString(PyExc_ValueError, "cboards_list too short");
        goto fail;
    }
    /* Validate companion arrays. pol_arr is the source of truth for n;
     * all others (and their trailing dims for 2D) must match. */
    if (PyArray_DIM(pol_arr, 1) != 4672) {
        PyErr_SetString(PyExc_ValueError, "pol must have shape (n, 4672)");
        goto fail;
    }
    if (PyArray_DIM(wdl_arr, 0) < n || PyArray_DIM(wdl_arr, 1) != 3) {
        PyErr_SetString(PyExc_ValueError, "wdl must have shape (>=n, 3)");
        goto fail;
    }
    if (PyArray_DIM(act_arr, 0) < n) {
        PyErr_SetString(PyExc_ValueError, "actions too short");
        goto fail;
    }
    if (PyArray_DIM(val_arr, 0) < n) {
        PyErr_SetString(PyExc_ValueError, "values too short");
        goto fail;
    }
    if (exact_arr && PyArray_DIM(exact_arr, 0) < n) {
        PyErr_SetString(PyExc_ValueError, "exact_draw too short");
        goto fail;
    }
    if (PyArray_DIM(probs_arr, 0) < n || PyArray_DIM(probs_arr, 1) != 4672) {
        PyErr_SetString(PyExc_ValueError, "mcts_probs must have shape (>=n, 4672)");
        goto fail;
    }

    /* Extract data pointers */
    const float *pol_data = (const float *)PyArray_DATA(pol_arr);
    const float *wdl_data = (const float *)PyArray_DATA(wdl_arr);
    const int32_t *actions = (const int32_t *)PyArray_DATA(act_arr);
    const double *values = (const double *)PyArray_DATA(val_arr);
    const float *mcts_probs = (const float *)PyArray_DATA(probs_arr);
    const uint8_t *exact_draw = exact_arr ? (const uint8_t *)PyArray_DATA(exact_arr) : NULL;
    /* n is the game/slot batch size (can be 512), not a per-node legal count.
     * Only range-check each played action's policy index. */
    if (!validate_policy_index_values(actions, n)) goto fail;

    boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { PyErr_NoMemory(); goto fail; }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) goto fail;

    /* Allocate output arrays */
    npy_intp dims_x[4] = {n, 112 + n_extra, 8, 8};
    npy_intp dims_p[2] = {n, 4672};
    npy_intp dims_w[2] = {n, 3};
    npy_intp dims_n[1] = {n};
    npy_intp dims_m[2] = {n, 4672};

    npy_intp dims_rel[4] = {n, FEAT_RELATION_COUNT, 64, 64};
    PyArrayObject *out_rel = with_relations
        ? (PyArrayObject *)PyArray_SimpleNew(4, dims_rel, NPY_UINT8)
        : NULL;
    if (with_relations && !out_rel) goto fail;
    PyArrayObject *out_x = (PyArrayObject *)PyArray_ZEROS(4, dims_x, NPY_FLOAT32, 0);
    PyArrayObject *out_probs = (PyArrayObject *)PyArray_SimpleNew(2, dims_p, NPY_FLOAT32);
    PyArrayObject *out_wdl_net = (PyArrayObject *)PyArray_SimpleNew(2, dims_w, NPY_FLOAT32);
    PyArrayObject *out_wdl_search = (PyArrayObject *)PyArray_SimpleNew(2, dims_w, NPY_FLOAT32);
    PyArrayObject *out_priority = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_FLOAT32);
    PyArrayObject *out_priority_policy_kl = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_FLOAT32);
    PyArrayObject *out_priority_q_delta = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_FLOAT32);
    PyArrayObject *out_keep = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_FLOAT32);
    PyArrayObject *out_mask = (PyArrayObject *)PyArray_ZEROS(2, dims_m, NPY_UINT8, 0);
    PyArrayObject *out_ply = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_INT32);
    PyArrayObject *out_pov = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_INT32);
    PyArrayObject *out_over = (PyArrayObject *)PyArray_SimpleNew(1, dims_n, NPY_INT32);

    if (!out_x || !out_probs || !out_wdl_net || !out_wdl_search ||
        !out_priority || !out_priority_policy_kl || !out_priority_q_delta ||
        !out_keep || !out_mask || !out_ply || !out_pov || !out_over) {
        Py_XDECREF(out_rel);
        Py_XDECREF(out_x); Py_XDECREF(out_probs); Py_XDECREF(out_wdl_net);
        Py_XDECREF(out_wdl_search); Py_XDECREF(out_priority);
        Py_XDECREF(out_priority_policy_kl); Py_XDECREF(out_priority_q_delta);
        Py_XDECREF(out_keep);
        Py_XDECREF(out_mask); Py_XDECREF(out_ply); Py_XDECREF(out_pov); Py_XDECREF(out_over);
        goto fail;
    }

    float *x_data = (float *)PyArray_DATA(out_x);
    uint8_t *rel_out_data = out_rel ? (uint8_t *)PyArray_DATA(out_rel) : NULL;
    float *probs_out = (float *)PyArray_DATA(out_probs);
    float *wdl_net_out = (float *)PyArray_DATA(out_wdl_net);
    float *wdl_search_out = (float *)PyArray_DATA(out_wdl_search);
    float *priority_out = (float *)PyArray_DATA(out_priority);
    float *priority_policy_kl_out = (float *)PyArray_DATA(out_priority_policy_kl);
    float *priority_q_delta_out = (float *)PyArray_DATA(out_priority_q_delta);
    float *keep_out = (float *)PyArray_DATA(out_keep);
    uint8_t *mask_out = (uint8_t *)PyArray_DATA(out_mask);
    int32_t *ply_out = (int32_t *)PyArray_DATA(out_ply);
    int32_t *pov_out = (int32_t *)PyArray_DATA(out_pov);
    int32_t *over_out = (int32_t *)PyArray_DATA(out_over);

    /* ── Release GIL for the main computation loop ── */
    Py_BEGIN_ALLOW_THREADS

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 32)
#endif
    for (int32_t i = 0; i < n; i++) {
        CBoard *cb = &boards[i];
        const float *pol = pol_data + i * 4672;
        const float *wdl = wdl_data + i * 3;
        const float *mprobs = mcts_probs + i * 4672;
        int32_t action = actions[i];
        double value = values[i];

        /* Ply index and POV. Use cb->ply (total halfmoves from game start),
         * not cb->hist_len which is the LC0 history-buffer count capped at 8.
         * The +2/+6 lookups in finalize.py rely on monotone per-game ply indices. */
        ply_out[i] = (int32_t)cb->ply;
        pov_out[i] = (int32_t)cb->turn;

        /* Legal mask */
        int legal_indices[256];
        int n_legal = cboard_legal_move_indices(cb, legal_indices, /*sorted=*/0);

        uint8_t *mask = mask_out + i * 4672;
        for (int j = 0; j < n_legal; j++)
            mask[legal_indices[j]] = 1;

        /* Masked softmax + KL. Operating on compact legal_logits instead of
         * the full 4672 drops ~3 full-width passes (~14k ops) to ~3 passes
         * of n_legal (~100 ops) — ~130× fewer iterations for typical ~35
         * legal moves. Illegal indices stay zero since the KL accumulator
         * would skip them anyway. */
        float legal_logits[256];
        float max_val = -1e30f;
        for (int j = 0; j < n_legal; j++) {
            float v = pol[legal_indices[j]];
            legal_logits[j] = v;
            if (v > max_val) max_val = v;
        }
        float sum = 0.0f;
        for (int j = 0; j < n_legal; j++) {
            legal_logits[j] = expf(legal_logits[j] - max_val);
            sum += legal_logits[j];
        }
        int uniform = !(sum > 0.0f) && n_legal > 0;
        float inv_sum = uniform ? (1.0f / (float)n_legal) : (sum > 0.0f ? 1.0f / sum : 0.0f);

        float kl = 0.0f;
        for (int j = 0; j < n_legal; j++) {
            float p = uniform ? inv_sum : (legal_logits[j] * inv_sum);
            float mp = mprobs[legal_indices[j]];
            if (p > 1e-12f && mp > 1e-12f)
                kl += p * (logf(p) - logf(mp));
        }

        /* Q-surprise */
        float wdl_w = wdl[0], wdl_d = wdl[1], wdl_l = wdl[2];
        /* Softmax on WDL logits */
        float wdl_max = wdl_w; if (wdl_d > wdl_max) wdl_max = wdl_d; if (wdl_l > wdl_max) wdl_max = wdl_l;
        float ew = expf(wdl_w - wdl_max), ed = expf(wdl_d - wdl_max), el = expf(wdl_l - wdl_max);
        float ws = ew + ed + el;
        float wdl_net[3];
        if (ws > 0.0f) { wdl_net[0] = ew/ws; wdl_net[1] = ed/ws; wdl_net[2] = el/ws; }
        else { wdl_net[0] = 0.0f; wdl_net[1] = 1.0f; wdl_net[2] = 0.0f; }

        float orig_q = wdl_net[0] - wdl_net[2];
        float best_q = (float)value;
        float q_delta = best_q - orig_q;
        float q_surprise = fabsf(q_delta);

        /* Difficulty / keep_prob.
         *
         * df_norm_scale > 0 selects the SCALE-FREE branch: `difficulty` is
         * divided by a running reference quantile of the CALLING SelfplayState's
         * own recent policy-bearing plies (computed in Python, see
         * selfplay/diff_focus_norm.py) so the fixed clamp below is expressed in
         * units of "typical difficulty right now" rather than in nats.
         * ⚑ This sentence said "this worker's own" until 2026-08-12 and that is
         * wrong: one estimator per SelfplayState == per selfplay THREAD, 32 per
         * worker, unless diff_focus_norm_shared is on. Comment only -- no code
         * on this path changes, so no rebuild is required. The
         * unnormalized branch's thresholds silently decalibrate whenever an
         * unrelated search change moves the scale of `kl` -- measured 11.7x on
         * 2026-08-09. df_norm_scale == 0 (the default) keeps the original
         * arithmetic bit-for-bit, including for callers that never pass it. */
        float difficulty = q_surprise * (float)df_q_weight + kl * (float)df_pol_scale;
        if (!isfinite(difficulty)) difficulty = 1.0f;
        float priority = difficulty;
        float keep_prob = 1.0f;
        if (df_norm_scale > 0.0) {
            /* df_norm_slope is a SEPARATE knob from df_slope: the two are in
             * different units and reusing one value for both would be a silent
             * recalibration of the ply-selection curriculum. */
            float dn = difficulty / (float)df_norm_scale;
            priority = dn;
            if (df_norm_clip > 0.0 && priority > (float)df_norm_clip)
                priority = (float)df_norm_clip;
            if (df_enabled)
                keep_prob = fmaxf((float)df_min, fminf(1.0f, dn * (float)df_norm_slope));
        } else if (df_enabled) {
            keep_prob = fmaxf((float)df_min, fminf(1.0f, difficulty * (float)df_slope));
        }

        /* priority_policy_kl_out / priority_q_delta_out stay RAW under both
         * branches. Python re-derives the raw difficulty from them to feed the
         * quantile window (a normalized value fed back into its own estimator
         * would pin the reference at 1.0 and freeze the scale), and the
         * `replay_pmass_kl_raw_mean` telemetry added by task #172 reads them
         * expecting config-free units. */
        priority_out[i] = priority;
        priority_policy_kl_out[i] = kl;
        priority_q_delta_out[i] = q_delta;
        keep_out[i] = keep_prob;

        /* Store net WDL */
        wdl_net_out[i * 3 + 0] = wdl_net[0];
        wdl_net_out[i * 3 + 1] = wdl_net[1];
        wdl_net_out[i * 3 + 2] = wdl_net[2];

        /* Search WDL estimate from MCTS value.
         *
         * SWDL_DRAW_NET_RAW is the default and keeps the original arithmetic
         * bit-for-bit, including for callers that pass no mode at all (same
         * contract as df_norm_scale == 0 above). */
        if (swdl_draw_mode == SWDL_DRAW_PARAMETRIC_Q) {
            /* D from the searched q alone, via the cp-logistic family's own
             * implied draw curve: D = coth(w) - sqrt(csch(w)^2 + q^2), with
             * w = slope * draw_width_cp. Twin of
             * stockfish/wdl.py::parametric_draw_from_q -- read the derivation
             * and the exactness proof there, not here. The clamps are guards on
             * fp dust (both bounds hold in exact arithmetic on |q| <= 1); the
             * `rem - w_search` tail matches the branch above so the triple sums
             * to 1 the same way. */
            double q_par = (double)best_q;
            if (q_par > 1.0) q_par = 1.0;
            if (q_par < -1.0) q_par = -1.0;
            double d_par = swdl_coth - sqrt(swdl_csch * swdl_csch + q_par * q_par);
            double d_hi = 1.0 - fabs(q_par);
            if (d_par < 0.0) d_par = 0.0;
            if (d_par > d_hi) d_par = d_hi;
            float d_out = (float)d_par;
            float rem_par = 1.0f - d_out;
            float w_par = 0.5f * (rem_par + (float)q_par);
            /* ⚑ CLAMP IN THE PRECISION THE VALUE IS STORED IN. The bound above
             * holds `d_par <= 1 - |q|` in DOUBLE; rounding `d_par` to float32
             * can raise it past that bound, leaving `rem_par < |q|` and a
             * NEGATIVE `w_par` in a soft-CE target. Measured on the built
             * extension before this clamp: 35 of 8000 interior q values at
             * w = 10 (slope 0.02 x width 500) stored W = -7.45e-09, while the
             * float64 Python twin stayed non-negative on the same inputs --- a
             * C/Python divergence too small for the parity test's atol to see.
             * The margin shrinks monotonically in w and reaches 0 at w ~ 5;
             * production w = 0.72 never reached it, but "non-negative by
             * construction" has to be true of the code that ships, not only of
             * the algebra. `l = rem_par - w_par` stays >= 0 and the sum is
             * unchanged, so this cannot perturb the production curve. */
            if (w_par < 0.0f) w_par = 0.0f;
            if (w_par > rem_par) w_par = rem_par;
            wdl_search_out[i * 3 + 0] = w_par;
            wdl_search_out[i * 3 + 1] = d_out;
            wdl_search_out[i * 3 + 2] = rem_par - w_par;
        } else {
            float d_raw = wdl_net[1];
            float rem = fmaxf(0.0f, 1.0f - d_raw);
            float q_clamped = fmaxf(-rem, fminf(rem, best_q));
            float w_search = 0.5f * (rem + q_clamped);
            wdl_search_out[i * 3 + 0] = w_search;
            wdl_search_out[i * 3 + 1] = d_raw;
            wdl_search_out[i * 3 + 2] = rem - w_search;
        }
        if (exact_draw && exact_draw[i]) {
            /* A proven draw (#1777): draw mass 1, in both modes. */
            wdl_search_out[i * 3 + 0] = 0.0f;
            wdl_search_out[i * 3 + 1] = 1.0f;
            wdl_search_out[i * 3 + 2] = 0.0f;
        }
        if (!isfinite(wdl_search_out[i*3]) || !isfinite(wdl_search_out[i*3+1]) || !isfinite(wdl_search_out[i*3+2])) {
            wdl_search_out[i * 3 + 0] = 0.0f;
            wdl_search_out[i * 3 + 1] = 1.0f;
            wdl_search_out[i * 3 + 2] = 0.0f;
        }

        /* Copy MCTS probs to output */
        memcpy(probs_out + i * 4672, mprobs, 4672 * sizeof(float));

        /* Encode position BEFORE pushing move */
        if (input_history_lc0_root == 2)
            cboard_encode_planes_lc0_root_legacy_meta_into(cb, x_data + (size_t)i * (112 + n_extra) * 64, n_extra);
        else if (input_history_lc0_root)
            cboard_encode_planes_lc0_root_into(cb, x_data + (size_t)i * (112 + n_extra) * 64, n_extra);
        else
            cboard_encode_planes_into(cb, x_data + (size_t)i * (112 + n_extra) * 64, n_extra);
        if (rel_out_data)
            cboard_compute_relations(cb, rel_out_data + (size_t)i * REL_ROW_BYTES);

        /* Push move */
        cboard_push_index(cb, action);

        /* Game over check */
        over_out[i] = cboard_is_game_over(cb) ? 1 : 0;
    }  /* omp parallel for */

    Py_END_ALLOW_THREADS

    /* Write back CBoard states to Python objects */
    for (int32_t i = 0; i < n; i++) {
        PyCBoard *pcb = (PyCBoard *)PyList_GET_ITEM(cboards_list, i);
        pcb->board = boards[i];
    }
    free(boards);

    Py_DECREF(pol_arr); Py_DECREF(wdl_arr); Py_DECREF(act_arr);
    Py_DECREF(val_arr); Py_DECREF(probs_arr); Py_XDECREF(exact_arr);

    if (with_relations)
        return Py_BuildValue("(NNNNNNNNNNNNN)",
            out_x, out_probs, out_wdl_net, out_wdl_search,
            out_priority, out_priority_policy_kl, out_priority_q_delta,
            out_keep, out_mask, out_ply, out_pov, out_over, out_rel);
    return Py_BuildValue("(NNNNNNNNNNNN)",
        out_x, out_probs, out_wdl_net, out_wdl_search,
        out_priority, out_priority_policy_kl, out_priority_q_delta,
        out_keep, out_mask, out_ply, out_pov, out_over);

fail:
    free(boards);   /* NULL-safe */
    Py_XDECREF(pol_arr); Py_XDECREF(wdl_arr); Py_XDECREF(act_arr);
    Py_XDECREF(val_arr); Py_XDECREF(probs_arr); Py_XDECREF(exact_arr);
    return NULL;
}

/* batch_compute_relations(cboards_list, out_array)
 * Fill a pre-allocated (>=N, 5, 64, 64) uint8 array with dynamic relation
 * matrices. GIL released. */
static PyObject *py_batch_compute_relations(PyObject *self, PyObject *args) {
    PyObject *cboards_list, *out_obj;
    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;
    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }
    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) Py_RETURN_NONE;
    PyArrayObject *rel_arr;
    uint8_t *rel_data;
    if (!parse_relations_buffer(out_obj, n, &rel_arr, &rel_data))
        return NULL;
    if (rel_arr == NULL) {
        PyErr_SetString(PyExc_ValueError, "out_array must not be None");
        return NULL;
    }
    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(rel_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(rel_arr); return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < n; i++) {
        cboard_compute_relations(&boards[i], rel_data + (size_t)i * REL_ROW_BYTES);
    }
    Py_END_ALLOW_THREADS
    free(boards);
    Py_DECREF(rel_arr);
    Py_RETURN_NONE;
}

/* batch_encode_146(cboards_list, out_array)
 * Encode N CBoards into a pre-allocated (N, registered_planes, 8, 8) float32 array.
 * GIL released during encoding for thread parallelism. */
static PyObject *py_batch_encode_146(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }

    PyArrayObject *out_arr = FROMANY_4D_RW(out_obj, NPY_FLOAT32);
    if (!out_arr) return NULL;

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    /* Verify output array is large enough */
    if (PyArray_DIM(out_arr, 0) < n ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(out_arr, 1) - 112) ||
        PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_ValueError,
            "out_array must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra = (int)PyArray_DIM(out_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + n_extra) * 64;

    /* Pre-extract CBoard structs (validated) */
    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }

    float *out_data = (float *)PyArray_DATA(out_arr);

    Py_BEGIN_ALLOW_THREADS
    /* The encoder writes every element of each row: no pre-zeroing. */
    for (int32_t i = 0; i < n; i++) {
        cboard_encode_planes_into(&boards[i], out_data + i * enc_row, n_extra);
    }
    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

/* batch_encode_146_lc0_root(cboards_list, out_array)
 * Encode N CBoards into LC0 root-history layout + feature planes. */
static PyObject *py_batch_encode_146_lc0_root(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }

    PyArrayObject *out_arr = FROMANY_4D_RW(out_obj, NPY_FLOAT32);
    if (!out_arr) return NULL;

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    if (PyArray_DIM(out_arr, 0) < n ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(out_arr, 1) - 112) ||
        PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_ValueError,
            "out_array must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra = (int)PyArray_DIM(out_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + n_extra) * 64;

    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }

    float *out_data = (float *)PyArray_DATA(out_arr);

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < n; i++) {
        cboard_encode_planes_lc0_root_into(&boards[i], out_data + i * enc_row, n_extra);
    }
    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

static PyObject *py_batch_encode_146_lc0_root_legacy_meta(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }

    PyArrayObject *out_arr = FROMANY_4D_RW(out_obj, NPY_FLOAT32);
    if (!out_arr) return NULL;

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    if (PyArray_DIM(out_arr, 0) < n ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(out_arr, 1) - 112) ||
        PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_ValueError,
            "out_array must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra = (int)PyArray_DIM(out_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + n_extra) * 64;

    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }

    float *out_data = (float *)PyArray_DATA(out_arr);

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < n; i++) {
        cboard_encode_planes_lc0_root_legacy_meta_into(&boards[i], out_data + i * enc_row, n_extra);
    }
    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

/* batch_encode_packed(cboards_list, out_array)
 * N CBoards as packed rows, int64 (>=N, PACKED_ROW_WORDS): the planes of lc0_root_legacy_meta + v2_threats in 1,328
 * bytes a row (encoding/_packed_row_impl.h; model/packed_forward.py unpacks them). GIL released. */
static PyObject *py_batch_encode_packed(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;
    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }
    PyArrayObject *out_arr = FROMANY_2D_RW(out_obj, NPY_INT64);
    if (!out_arr) return NULL;
    Py_ssize_t n = PyList_Size(cboards_list);
    if (PyArray_DIM(out_arr, 0) < n || PyArray_DIM(out_arr, 1) != PACKED_ROW_WORDS) {
        Py_DECREF(out_arr);
        PyErr_Format(PyExc_ValueError, "out_array must have shape (>=N, %d)", PACKED_ROW_WORDS);
        return NULL;
    }
    if (n == 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    CBoard *boards = (CBoard *)malloc((size_t)n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, (int32_t)n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }
    uint64_t *out = (uint64_t *)PyArray_DATA(out_arr);
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < (int32_t)n; i++)
        cboard_encode_packed_row(&boards[i], out + (size_t)i * PACKED_ROW_WORDS);
    Py_END_ALLOW_THREADS
    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

/* batch_encode_146_bf16(cboards_list, out_array)
 * Encode N CBoards into a pre-allocated (N, registered_planes, 8, 8) uint16 array holding
 * bfloat16 bit patterns. GIL released during encoding. */
static PyObject *py_batch_encode_146_bf16(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }

    PyArrayObject *out_arr = FROMANY_4D_RW(out_obj, NPY_UINT16);
    if (!out_arr) return NULL;

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    if (PyArray_DIM(out_arr, 0) < n ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(out_arr, 1) - 112) ||
        PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_ValueError,
            "out_array must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra = (int)PyArray_DIM(out_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + n_extra) * 64;

    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }

    uint16_t *out_data = (uint16_t *)PyArray_DATA(out_arr);

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < n; i++) {
        cboard_encode_planes_bf16_into(&boards[i], out_data + i * enc_row, n_extra);
    }
    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

static PyObject *py_batch_encode_146_lc0_root_bf16(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }

    PyArrayObject *out_arr = FROMANY_4D_RW(out_obj, NPY_UINT16);
    if (!out_arr) return NULL;

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    if (PyArray_DIM(out_arr, 0) < n ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(out_arr, 1) - 112) ||
        PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_ValueError,
            "out_array must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra = (int)PyArray_DIM(out_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + n_extra) * 64;

    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }

    uint16_t *out_data = (uint16_t *)PyArray_DATA(out_arr);

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < n; i++) {
        cboard_encode_planes_lc0_root_bf16_into(&boards[i], out_data + i * enc_row, n_extra);
    }
    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

static PyObject *py_batch_encode_146_lc0_root_legacy_meta_bf16(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *out_obj;

    if (!PyArg_ParseTuple(args, "OO", &cboards_list, &out_obj))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards_list must be a list");
        return NULL;
    }

    PyArrayObject *out_arr = FROMANY_4D_RW(out_obj, NPY_UINT16);
    if (!out_arr) return NULL;

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0) { Py_DECREF(out_arr); Py_RETURN_NONE; }

    if (PyArray_DIM(out_arr, 0) < n ||
        !IS_SUPPORTED_EXTRA_FEATURES(PyArray_DIM(out_arr, 1) - 112) ||
        PyArray_DIM(out_arr, 2) != 8 || PyArray_DIM(out_arr, 3) != 8) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_ValueError,
            "out_array must have shape (>=N, registered planes, 8, 8)");
        return NULL;
    }
    int n_extra = (int)PyArray_DIM(out_arr, 1) - 112;
    size_t enc_row = (size_t)(112 + n_extra) * 64;

    CBoard *boards = (CBoard *)malloc(n * sizeof(CBoard));
    if (!boards) { Py_DECREF(out_arr); return PyErr_NoMemory(); }
    if (extract_cboards(cboards_list, n, boards, NULL) < 0) {
        free(boards); Py_DECREF(out_arr); return NULL;
    }

    uint16_t *out_data = (uint16_t *)PyArray_DATA(out_arr);

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 64)
#endif
    for (int32_t i = 0; i < n; i++) {
        cboard_encode_planes_lc0_root_legacy_meta_bf16_into(&boards[i], out_data + i * enc_row, n_extra);
    }
    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(out_arr);
    Py_RETURN_NONE;
}

/* ================================================================
 * classify_games — classify active games into net / opp groups.
 *
 * Replaces 5 Python list comprehensions + game-over loop in the
 * main selfplay step.  Runs with GIL released.
 *
 * Python signature:
 *   classify_games(cboards: list[CBoard],
 *                  network_color: ndarray[int8],   # 1=WHITE, 0=BLACK
 *                  done: ndarray[int8],            # mutable
 *                  finalized: ndarray[int8],       # read-only
 *                  selfplay_game: ndarray[int8],   # read-only
 *                  starting_ply: ndarray[int32],   # absolute opening ply
 *                  max_plies: int,
 *                  check_terminal: bool = true)
 *   -> (net_idxs, selfplay_opp_idxs, curriculum_opp_idxs)  int32 arrays
 * ================================================================ */
static PyObject *py_classify_games(PyObject *self, PyObject *args) {
    PyObject *cboards_list;
    PyObject *net_color_obj, *done_obj, *final_obj, *sp_obj, *start_ply_obj;
    int max_plies;
    int check_terminal = 1;

    if (!PyArg_ParseTuple(args, "OOOOOOi|p",
            &cboards_list, &net_color_obj, &done_obj, &final_obj,
            &sp_obj, &start_ply_obj, &max_plies, &check_terminal))
        return NULL;

    if (!PyList_Check(cboards_list)) {
        PyErr_SetString(PyExc_TypeError, "cboards must be a list");
        return NULL;
    }

    int32_t n = (int32_t)PyList_Size(cboards_list);
    if (n <= 0)
        return Py_BuildValue("(NNN)",
            PyArray_EMPTY(1, (npy_intp[]){0}, NPY_INT32, 0),
            PyArray_EMPTY(1, (npy_intp[]){0}, NPY_INT32, 0),
            PyArray_EMPTY(1, (npy_intp[]){0}, NPY_INT32, 0));

    PyArrayObject *net_color_arr = FROMANY_1D(net_color_obj, NPY_INT8);
    PyArrayObject *done_arr = FROMANY_1D_RW(done_obj, NPY_INT8);
    PyArrayObject *final_arr = FROMANY_1D(final_obj, NPY_INT8);
    PyArrayObject *sp_arr = FROMANY_1D(sp_obj, NPY_INT8);
    PyArrayObject *start_ply_arr = FROMANY_1D(start_ply_obj, NPY_INT32);

    if (!net_color_arr || !done_arr || !final_arr || !sp_arr || !start_ply_arr) {
        Py_XDECREF(net_color_arr); Py_XDECREF(done_arr);
        Py_XDECREF(final_arr); Py_XDECREF(sp_arr); Py_XDECREF(start_ply_arr);
        return NULL;
    }

    /* Validate companion array lengths match n */
    if (PyArray_DIM(net_color_arr, 0) < n || PyArray_DIM(done_arr, 0) < n ||
        PyArray_DIM(final_arr, 0) < n || PyArray_DIM(sp_arr, 0) < n ||
        PyArray_DIM(start_ply_arr, 0) < n) {
        Py_DECREF(net_color_arr); Py_DECREF(done_arr);
        Py_DECREF(final_arr); Py_DECREF(sp_arr); Py_DECREF(start_ply_arr);
        PyErr_SetString(PyExc_ValueError, "arrays must be at least as long as cboards list");
        return NULL;
    }

    /* Extract CBoard pointers (GIL held here).
     * We store pointers, not copies — safe because the list holds
     * references to all PyCBoard objects, preventing GC. */
    const CBoard **boards = (const CBoard **)malloc(n * sizeof(CBoard *));
    if (!boards) {
        Py_DECREF(net_color_arr); Py_DECREF(done_arr);
        Py_DECREF(final_arr); Py_DECREF(sp_arr);
        return PyErr_NoMemory();
    }
    if (extract_cboards(cboards_list, n, NULL, boards) < 0) {
        free(boards);
        Py_DECREF(net_color_arr); Py_DECREF(done_arr);
        Py_DECREF(final_arr); Py_DECREF(sp_arr); Py_DECREF(start_ply_arr);
        return NULL;
    }

    int8_t *net_color = (int8_t *)PyArray_DATA(net_color_arr);
    int8_t *done_data = (int8_t *)PyArray_DATA(done_arr);
    int8_t *final_data = (int8_t *)PyArray_DATA(final_arr);
    int8_t *sp_data = (int8_t *)PyArray_DATA(sp_arr);
    int32_t *start_ply_data = (int32_t *)PyArray_DATA(start_ply_arr);

    /* Output buffers (worst case: all games in one group) */
    int32_t *net_buf = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *sp_opp_buf = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *cur_opp_buf = (int32_t *)malloc(n * sizeof(int32_t));
    if (!net_buf || !sp_opp_buf || !cur_opp_buf) {
        free(boards); free(net_buf); free(sp_opp_buf); free(cur_opp_buf);
        Py_DECREF(net_color_arr); Py_DECREF(done_arr);
        Py_DECREF(final_arr); Py_DECREF(sp_arr); Py_DECREF(start_ply_arr);
        return PyErr_NoMemory();
    }

    int32_t n_net = 0, n_sp_opp = 0, n_cur_opp = 0;

    Py_BEGIN_ALLOW_THREADS

    /* 1) Mark games that hit max_plies or are over */
    for (int32_t i = 0; i < n; i++) {
        if (final_data[i]) continue;
        if (!done_data[i]) {
            const int played = (int)boards[i]->ply - (int)start_ply_data[i];
            if ((check_terminal && cboard_is_game_over(boards[i])) || played >= max_plies)
                done_data[i] = 1;
        }
    }

    /* 2) Classify active (not finalized, not done) games */
    for (int32_t i = 0; i < n; i++) {
        if (final_data[i] || done_data[i]) continue;
        if (boards[i]->turn == net_color[i]) {
            net_buf[n_net++] = i;
        } else {
            if (sp_data[i])
                sp_opp_buf[n_sp_opp++] = i;
            else
                cur_opp_buf[n_cur_opp++] = i;
        }
    }

    Py_END_ALLOW_THREADS

    free(boards);
    Py_DECREF(net_color_arr);
    /* done_arr was modified in-place — keep it alive via caller's reference */
    Py_DECREF(done_arr);
    Py_DECREF(final_arr);
    Py_DECREF(sp_arr);
    Py_DECREF(start_ply_arr);

    /* Build output arrays by copying from temp buffers */
    npy_intp dims_net[1] = {n_net};
    npy_intp dims_sp[1]  = {n_sp_opp};
    npy_intp dims_cur[1] = {n_cur_opp};

    PyArrayObject *net_out = (PyArrayObject *)PyArray_SimpleNew(1, dims_net, NPY_INT32);
    PyArrayObject *sp_out  = (PyArrayObject *)PyArray_SimpleNew(1, dims_sp, NPY_INT32);
    PyArrayObject *cur_out = (PyArrayObject *)PyArray_SimpleNew(1, dims_cur, NPY_INT32);
    if (!net_out || !sp_out || !cur_out) {
        free(net_buf); free(sp_opp_buf); free(cur_opp_buf);
        Py_XDECREF(net_out); Py_XDECREF(sp_out); Py_XDECREF(cur_out);
        return NULL;
    }
    if (n_net > 0) memcpy(PyArray_DATA(net_out), net_buf, n_net * sizeof(int32_t));
    if (n_sp_opp > 0) memcpy(PyArray_DATA(sp_out), sp_opp_buf, n_sp_opp * sizeof(int32_t));
    if (n_cur_opp > 0) memcpy(PyArray_DATA(cur_out), cur_opp_buf, n_cur_opp * sizeof(int32_t));

    free(net_buf); free(sp_opp_buf); free(cur_opp_buf);

    return Py_BuildValue("(NNN)", net_out, sp_out, cur_out);
}


/* ================================================================
 * temperature_resample — apply per-game temperature to MCTS
 * improved policies and resample actions.
 *
 * Runs with GIL released.
 *
 * Python signature:
 *   temperature_resample(probs: ndarray[float32, (N,4672)],
 *                        temps: ndarray[float64, (N,)],
 *                        actions: ndarray[int32, (N,)],  # mutable
 *                        rand_vals: ndarray[float64, (N,)])
 *   -> None
 * ================================================================ */
static PyObject *py_temperature_resample(PyObject *self, PyObject *args) {
    PyObject *probs_obj, *temps_obj, *actions_obj, *rand_obj;

    if (!PyArg_ParseTuple(args, "OOOO",
            &probs_obj, &temps_obj, &actions_obj, &rand_obj))
        return NULL;

    PyArrayObject *probs_arr = FROMANY_2D(probs_obj, NPY_FLOAT32);
    PyArrayObject *temps_arr = FROMANY_1D(temps_obj, NPY_FLOAT64);
    PyArrayObject *actions_arr = FROMANY_1D_RW(actions_obj, NPY_INT32);
    PyArrayObject *rand_arr = FROMANY_1D(rand_obj, NPY_FLOAT64);

    if (!probs_arr || !temps_arr || !actions_arr || !rand_arr) {
        Py_XDECREF(probs_arr); Py_XDECREF(temps_arr);
        Py_XDECREF(actions_arr); Py_XDECREF(rand_arr);
        return NULL;
    }

    int32_t n = (int32_t)PyArray_DIM(probs_arr, 0);
    int32_t policy_size = (int32_t)PyArray_DIM(probs_arr, 1);

    /* Validate companion arrays match n */
    if (PyArray_DIM(temps_arr, 0) < n || PyArray_DIM(actions_arr, 0) < n ||
        PyArray_DIM(rand_arr, 0) < n) {
        Py_DECREF(probs_arr); Py_DECREF(temps_arr);
        Py_DECREF(actions_arr); Py_DECREF(rand_arr);
        PyErr_SetString(PyExc_ValueError, "temps, actions, rand_vals must be at least as long as probs");
        return NULL;
    }

    float *probs_data    = (float *)PyArray_DATA(probs_arr);
    double *temps_data   = (double *)PyArray_DATA(temps_arr);
    int32_t *actions_data = (int32_t *)PyArray_DATA(actions_arr);
    double *rand_data    = (double *)PyArray_DATA(rand_arr);

    Py_BEGIN_ALLOW_THREADS

    /* Compact legal-move buffers — max ~218 legal moves in chess */
    int32_t legal_idx[256];
    double  legal_pw[256];

    for (int32_t i = 0; i < n; i++) {
        double t = temps_data[i];
        if (t == 1.0) continue;

        float *p = probs_data + i * policy_size;

        /* Collect legal moves (p[j] > 0) into compact arrays */
        int32_t n_legal = 0;
        for (int32_t j = 0; j < policy_size; j++) {
            if (p[j] > 0.0f) {
                legal_idx[n_legal] = j;
                legal_pw[n_legal]  = (double)p[j];
                n_legal++;
                if (n_legal >= 256) break;
            }
        }
        if (n_legal == 0) continue;

        if (t <= 0.0) {
            /* Greedy: pick legal move with highest prob */
            int32_t best = 0;
            for (int32_t k = 1; k < n_legal; k++) {
                if (legal_pw[k] > legal_pw[best]) best = k;
            }
            actions_data[i] = legal_idx[best];
            continue;
        }

        /* Apply temperature: pw[k] = pow(p[k], 1/t) */
        double inv_t = 1.0 / t;
        double sum = 0.0;
        for (int32_t k = 0; k < n_legal; k++) {
            legal_pw[k] = pow(legal_pw[k], inv_t);
            sum += legal_pw[k];
        }
        if (sum <= 0.0) continue;

        /* Sample: cumulative search over compact legal moves */
        double threshold = rand_data[i] * sum;
        double cumsum = 0.0;
        int32_t chosen = legal_idx[n_legal - 1]; /* fallback: last legal */
        for (int32_t k = 0; k < n_legal; k++) {
            cumsum += legal_pw[k];
            if (cumsum >= threshold) {
                chosen = legal_idx[k];
                break;
            }
        }
        actions_data[i] = chosen;
    }

    Py_END_ALLOW_THREADS

    Py_DECREF(probs_arr);
    Py_DECREF(temps_arr);
    Py_DECREF(actions_arr);
    Py_DECREF(rand_arr);

    Py_RETURN_NONE;
}


/* set_history_rep_fix(enabled: bool) -> None. Gated candidate toggle for the
 * batch encoders' per-slot repetition planes; see g_history_rep_fix in
 * _cboard_impl.h. Keep in sync with the _lc0_ext setter (each .so has its own
 * copy of the flag). */
static PyObject *py_set_history_rep_fix(PyObject *Py_UNUSED(self), PyObject *arg) {
    int v = PyObject_IsTrue(arg);
    if (v < 0) return NULL;
    g_history_rep_fix = v;
    Py_RETURN_NONE;
}

/* TEST HOOK: set the Gumbel walk's forced-chain cap (1..16); returns the old
 * value. Callers must restore it. */
static PyObject *py_set_forced_collapse_cap(PyObject *Py_UNUSED(self), PyObject *args) {
    int cap;
    if (!PyArg_ParseTuple(args, "i", &cap)) return NULL;
    if (cap < 1 || cap > 16) {
        PyErr_SetString(PyExc_ValueError, "forced-collapse cap must be in 1..16");
        return NULL;
    }
    return PyLong_FromLong(__atomic_exchange_n(&g_forced_collapse_cap, cap, __ATOMIC_RELAXED));
}

/* tt_stats() -> dict. Process-cumulative transposition-table counters:
 *   probe_hits     — probes that found an expanded structural donor
 *   reuse          — donor legal set AND eval/search context matched; reused
 *   reject         — donor legal set mismatch (audit W1 ALARM; must stay 0)
 *   context_reject — structural hit whose cached network/search context
 *                    differed (under the in-tree twofold rule, also a donor
 *                    outside the query's root subtree); routine miss,
 *                    recipient is really evaluated
 * `reset` clears them; without an argument the call is read-only. */
static PyObject *py_tt_stats(PyObject *Py_UNUSED(self), PyObject *args, PyObject *kwargs) {
    static char *kwlist[] = {"reset", NULL};
    int reset = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", kwlist, &reset)) return NULL;
    unsigned long long hits = __atomic_load_n(&g_tt_probe_hits, __ATOMIC_RELAXED);
    unsigned long long reuse = __atomic_load_n(&g_tt_reuse, __ATOMIC_RELAXED);
    unsigned long long rej = __atomic_load_n(&g_tt_reject, __ATOMIC_RELAXED);
    unsigned long long ctx_rej = __atomic_load_n(&g_tt_context_reject, __ATOMIC_RELAXED);
    if (reset) {
        __atomic_store_n(&g_tt_probe_hits, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_tt_reuse, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_tt_reject, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_tt_context_reject, 0, __ATOMIC_RELAXED);
    }
    return Py_BuildValue("{s:K,s:K,s:K,s:K}",
                         "probe_hits", hits, "reuse", reuse, "reject", rej,
                         "context_reject", ctx_rej);
}

/* leaf_cache_counters() -> dict. Process-cumulative LeafEvalCache counters
 * (all zero in a process that never searched with a cache):
 *   leaves         — leaves of Gumbel searches run with a cache
 *   lookups        — cacheable leaves looked up (not tablebase-eligible, not too wide)
 *   hits           — leaves answered by the cache: rows the evaluator never saw
 *   inserts        — entries written from evaluated rows
 *   evictions      — live entries an insert replaced
 *   clears         — net-identity changes that emptied a cache, and clear() calls
 *   digest_rejects — fingerprint and token matched but the encoded row (or the
 *                    legal moves) did not: a fingerprint collision, served as a miss
 *   skipped_tb     — tablebase-eligible leaves, never cached
 *   skipped_wide   — leaves with more than LEAF_CACHE_MAX_LEGAL legal moves
 *   cached_batches — batches answered wholly by the cache (no forward)
 * Read-only: callers bank deltas, as with tt_stats(). */
static PyObject *py_leaf_cache_counters(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(args)) {
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "leaves", (unsigned long long)__atomic_load_n(&g_lec_leaves, __ATOMIC_RELAXED),
        "lookups", (unsigned long long)__atomic_load_n(&g_lec_lookups, __ATOMIC_RELAXED),
        "hits", (unsigned long long)__atomic_load_n(&g_lec_hits, __ATOMIC_RELAXED),
        "inserts", (unsigned long long)__atomic_load_n(&g_lec_inserts, __ATOMIC_RELAXED),
        "evictions", (unsigned long long)__atomic_load_n(&g_lec_evictions, __ATOMIC_RELAXED),
        "clears", (unsigned long long)__atomic_load_n(&g_lec_clears, __ATOMIC_RELAXED),
        "digest_rejects", (unsigned long long)__atomic_load_n(&g_lec_digest_rejects, __ATOMIC_RELAXED),
        "skipped_tb", (unsigned long long)__atomic_load_n(&g_lec_skipped_tb, __ATOMIC_RELAXED),
        "skipped_wide", (unsigned long long)__atomic_load_n(&g_lec_skipped_wide, __ATOMIC_RELAXED),
        "cached_batches", (unsigned long long)__atomic_load_n(&g_lec_cached_batches, __ATOMIC_RELAXED));
}

/* interior_stats(reset=False) -> dict. Process-cumulative selection steps of the
 * Gumbel descent by interior rule (see g_interior_raw_value_selections):
 *   raw_value_selections -- Gumbel-rule steps with interior_raw_value on
 *   puct_selections      -- PUCT-rule steps (full_tree off)
 * `reset` clears them; without an argument the call is read-only. */
static PyObject *py_interior_stats(PyObject *Py_UNUSED(self), PyObject *args, PyObject *kwargs) {
    static char *kwlist[] = {"reset", NULL};
    int reset = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|p", kwlist, &reset)) return NULL;
    unsigned long long raw = __atomic_load_n(&g_interior_raw_value_selections, __ATOMIC_RELAXED);
    unsigned long long puct = __atomic_load_n(&g_interior_puct_selections, __ATOMIC_RELAXED);
    if (reset) {
        __atomic_store_n(&g_interior_raw_value_selections, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_interior_puct_selections, 0, __ATOMIC_RELAXED);
    }
    return Py_BuildValue("{s:K,s:K}", "raw_value_selections", raw, "puct_selections", puct);
}

static PyMethodDef module_methods[] = {
    {"set_forced_collapse_cap", py_set_forced_collapse_cap, METH_VARARGS,
     "set_forced_collapse_cap(cap) -> previous cap. TEST HOOK: the Gumbel leaf "
     "walk's forced-chain depth cap (production 16). Restore it after use."},
    {"tt_stats", (PyCFunction)(void (*)(void))py_tt_stats, METH_VARARGS | METH_KEYWORDS,
     "tt_stats(reset=False) -> dict with probe_hits/reuse/reject/context_reject "
     "counts for the Gumbel transposition table."},
    {"leaf_cache_counters", py_leaf_cache_counters, METH_NOARGS,
     "leaf_cache_counters() -> dict of process-cumulative LeafEvalCache counters "
     "(leaves, lookups, hits, inserts, evictions, clears, digest_rejects, skipped_tb, "
     "skipped_wide, cached_batches)."},
    {"interior_stats", (PyCFunction)(void (*)(void))py_interior_stats, METH_VARARGS | METH_KEYWORDS,
     "interior_stats(reset=False) -> dict with raw_value_selections/puct_selections: selection "
     "steps of the Gumbel descent by interior rule, process-cumulative."},
    {"set_history_rep_fix", py_set_history_rep_fix, METH_O,
     "set_history_rep_fix(enabled) -> None. Toggle the lc0-root per-slot "
     "repetition-plane fix in the batch encoders (gated candidate; default off)."},
    {"batch_process_ply", py_batch_process_ply, METH_VARARGS,
     "batch_process_ply(cboards, pol, wdl, actions, values, probs, "
     "df_enabled, df_q_w, df_pol_s, df_min, df_slope, "
     "[input_history_lc0_root, n_extra, with_relations, "
     "df_norm_scale, df_norm_slope, df_norm_clip, "
     "swdl_draw_mode, swdl_cp_slope, swdl_cp_draw_width, exact_draw]) -> tuple of arrays. "
     "df_norm_scale > 0 divides difficulty by it before the keep clamp and "
     "uses df_norm_slope in place of df_slope; 0 = original arithmetic. "
     "swdl_draw_mode selects the stored search_wdl draw channel: "
     "SWDL_DRAW_NET_RAW (0, default, bit-identical) or SWDL_DRAW_PARAMETRIC_Q "
     "(1), which builds the whole triple from the searched q through the "
     "cp-logistic curve given by swdl_cp_slope/swdl_cp_draw_width. "
     "exact_draw (uint8 per row, or None): a flagged row's search value is a "
     "proven draw and stores search WDL (0, 1, 0) in either mode (#1777)."},
    {"batch_compute_relations", py_batch_compute_relations, METH_VARARGS,
     "batch_compute_relations(cboards, out[N,5,64,64] u8) -> None. "
     "Dynamic board-relation matrices; GIL released."},
    {"batch_encode_146", py_batch_encode_146, METH_VARARGS,
     "batch_encode_146(cboards_list, out_array) -> None. "
     "Encode CBoards into registered plane count float32 array. GIL released."},
    {"batch_encode_146_lc0_root", py_batch_encode_146_lc0_root, METH_VARARGS,
     "batch_encode_146_lc0_root(cboards_list, out_array) -> None. "
     "Encode CBoards with LC0 root-history layout into pre-allocated float32 array."},
    {"batch_encode_146_lc0_root_legacy_meta", py_batch_encode_146_lc0_root_legacy_meta, METH_VARARGS,
     "batch_encode_146_lc0_root_legacy_meta(cboards_list, out_array) -> None. "
     "Encode CBoards with LC0 root-history and legacy EP/rule50 metadata into float32 array."},
    {"batch_encode_packed", py_batch_encode_packed, METH_VARARGS,
     "batch_encode_packed(cboards_list, out_array) -> None. "
     "Encode CBoards (lc0_root_legacy_meta + v2_threats) as packed rows, int64 (>=N, PACKED_ROW_WORDS). GIL released."},
    {"batch_encode_146_bf16", py_batch_encode_146_bf16, METH_VARARGS,
     "batch_encode_146_bf16(cboards_list, out_array) -> None. "
     "Encode CBoards into registered plane count uint16 bf16 array. GIL released."},
    {"batch_encode_146_lc0_root_bf16", py_batch_encode_146_lc0_root_bf16, METH_VARARGS,
     "batch_encode_146_lc0_root_bf16(cboards_list, out_array) -> None. "
     "Encode CBoards with LC0 root-history layout into pre-allocated bf16-bit array."},
    {"batch_encode_146_lc0_root_legacy_meta_bf16", py_batch_encode_146_lc0_root_legacy_meta_bf16, METH_VARARGS,
     "batch_encode_146_lc0_root_legacy_meta_bf16(cboards_list, out_array) -> None. "
     "Encode CBoards with LC0 root-history and legacy EP/rule50 metadata into bf16-bit array."},
    {"classify_games", py_classify_games, METH_VARARGS,
     "classify_games(cboards, net_color, done, finalized, selfplay, starting_ply, "
     "max_plies, check_terminal=True) "
     "-> (net_idxs, selfplay_opp_idxs, curriculum_opp_idxs). GIL released."},
    {"temperature_resample", py_temperature_resample, METH_VARARGS,
     "temperature_resample(probs, temps, actions, rand_vals) -> None. "
     "Apply per-game temperature and resample actions in-place. GIL released."},
    DEEPFIN_SLIDER_PY_METHODS
    {NULL}
};

static struct PyModuleDef mcts_tree_module = {
    PyModuleDef_HEAD_INIT,
    "_mcts_tree",
    "C-accelerated MCTS tree operations",
    -1,
    module_methods,
};

PyMODINIT_FUNC PyInit__mcts_tree(void) {
    import_array();
    cboard_init_all();

    if (PyType_Ready(&MCTSTreeType) < 0)
        return NULL;
    if (PyType_Ready(&LeafEvalCacheType) < 0)
        return NULL;

    PyObject *m = PyModule_Create(&mcts_tree_module);
    if (!m) return NULL;

    Py_INCREF(&MCTSTreeType);
    if (PyModule_AddObject(m, "MCTSTree", (PyObject *)&MCTSTreeType) < 0) {
        Py_DECREF(&MCTSTreeType);
        Py_DECREF(m);
        return NULL;
    }
    Py_INCREF(&LeafEvalCacheType);
    if (PyModule_AddObject(m, "LeafEvalCache", (PyObject *)&LeafEvalCacheType) < 0) {
        Py_DECREF(&LeafEvalCacheType);
        Py_DECREF(m);
        return NULL;
    }
    /* 1 = start_gumbel_sims takes the trailing leaf_cache / leaf_cache_token /
     * leaf_cache_tb_pieces (the cross-ply leaf cache). Python always passes them,
     * (None, 0, 0) without a cache, and ext_check requires this marker (and the
     * cache's other symbols), like GSS_INTERIOR_RAW_VALUE_ARG. */
    if (PyModule_AddIntConstant(m, "GSS_LEAF_CACHE_ARG", 1) < 0 ||
        PyModule_AddIntConstant(m, "LEAF_CACHE_MAX_LEGAL", LEC_MAX_LEGAL) < 0 ||
        PyModule_AddIntConstant(m, "LEAF_CACHE_WAYS", LEC_WAYS) < 0 ||
        PyModule_AddIntConstant(m, "LEAF_CACHE_MAX_CAPACITY", LEC_MAX_CAPACITY) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    /* The width of batch_encode_packed's rows, and the sign that start_gumbel_sims takes an encode buffer of them.
     * ext_check.REQUIRED_SYMBOLS refuses a build without it. */
    if (PyModule_AddIntConstant(m, "PACKED_ROW_WORDS", PACKED_ROW_WORDS) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    /* Capability marker, bumped whenever the C ABI changes in a way Python must
     * detect at import (so an un-rebuilt .so fails fast with a clear rebuild error
     * instead of a cryptic mid-search failure). 1 = node_capacity()/headroom; 2 =
     * start_gumbel_sims c_scale_root/q_visit_exp_root root-scale args; 3 =
     * ep-aware transposition key + donor child-set verification (audit W1) and
     * the tt_stats() counters. 3 is a CORRECTNESS bump, not a signature one:
     * the guard exists so a process that starts on a stale .so dies with the
     * rebuild command instead of silently running the corrupting search.
     * 4 = batch_process_ply's swdl_draw_mode/cp-curve args. Signature bump:
     * selfplay passes them on EVERY ply, so a stale .so raises "takes at most
     * 17 arguments" on the first ply of the first game; the marker turns that
     * into the rebuild command at import instead.
     * 5 = history-safe Gumbel TT evaluation reuse. ABI 4 can still find a
     * structural transposition and silently copy one history's network priors
     * and W/N into another history-sensitive lc0_root_legacy_meta state. No
     * signature changed, but the failure is silent/data-affecting, so stale
     * binaries must fail fast rather than keep the old semantic.
     * 6 = bound root context at allocation + root_context_matches: Python must
     * detect a stale extension before using the new root lifecycle API.
     * 7 = solved-root child witnesses + exact solved-value queries. Stale
     * binaries can discard a tablebase win or report an averaged proven loss.
     * 8 = explicit incomplete survivors for bounded caller witness recovery.
     * 9 = optional PUCT leaf input-history mode (legacy/root/root-legacy-meta).
     * 10 = dense CBoard cache + footprint_bytes()/memory_stats()/
     * set_growth_step()/compact_to_subtree() (UCI Hash accounting).
     * 11 = buffer-full flush-and-resume + gumbel_buffer_full_flushes(). ABI 10
     * backs a leaf that finds the encode buffer full with the ROOT's Q
     * (wrong-signed at every odd depth) whenever an evaluator cap binds: a
     * silent, data-affecting semantic, so stale binaries must fail fast.
     * 12 = batch_process_ply's optional exact_draw flags (#1777): a proven-draw
     * row stores search WDL (0, 1, 0). Selfplay passes them on every ply, so a
     * stale .so would raise "takes at most 20 arguments" mid-collect. */
    if (PyModule_AddIntConstant(m, "ABI_VERSION", 12) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    /* Which root sequential-halving SEMANTIC this .so was built with. NOT an
     * ABI marker and deliberately non-gating: no signature changed, so a stale
     * .so runs fine — it just eliminates candidates by the old rule, and every
     * yardstick that reads a search (regret, arena Elo) would show the step
     * with nothing to attribute it to. ABI_VERSION cannot carry this: bumping
     * it hard-fails every process that has not rebuilt, and this change does
     * not warrant that.
     *
     * 1 = the baseline was `W[root]/N[root]`, the running tree average this
     *     search keeps mutating (absent from the module: an .so predating this
     *     constant IS rev 1, which is why the Python reader defaults to 1
     *     rather than to "unknown").
     * 2 = the baseline is the fresh network root value `root_qs[bi]`, matching
     *     mctx's qtransform_completed_by_mix_value, gumbel.py's reference
     *     `_halve_remaining_for_board`, and this path's own returned policy,
     *     but reused roots can still weight carried Q with carried edge priors.
     * 3 = reused roots refresh every root child's `t->prior` from the CURRENT
     *     search's dense root prior before halving starts, so mixed-value
     *     weighting agrees with the fresh-root reference too.
     *
     * Read and announced once per process by mcts/gumbel_c.py so a running
     * process's elimination rule is observable in its log. */
    if (PyModule_AddIntConstant(m, "GSS_HALVING_REV", 3) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    /* The search_wdl draw-mode encoding, exported so the Python side reads the
     * ints off the extension rather than keeping a second copy that can drift
     * (network_turn.py::_SWDL_DRAW_MODE_TO_C). */
    if (PyModule_AddIntConstant(m, "SWDL_DRAW_NET_RAW", SWDL_DRAW_NET_RAW) < 0 ||
        PyModule_AddIntConstant(m, "SWDL_DRAW_PARAMETRIC_Q", SWDL_DRAW_PARAMETRIC_Q) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    /* ⚑ THE RANKING CEILING, exported because a caller can promise more than it
     * gets. gss_score_and_halve writes into a double scores_buf[GSS_MAX_CANDS]
     * and clamps the candidate count to fit, so on a root with more legal moves
     * than this, only the first GSS_MAX_CANDS are SCORED and the halving keeps
     * the top half of those. Raising the caller-side candidate cap to the
     * 218-move maximum does not change it; the ceiling is this buffer.
     *
     * ⚑ MEASURED, because the obvious reading is wrong. Budget is deducted for
     * every candidate BEFORE the clamp: on a 218-legal-move root every child is
     * still expanded, visited, and carries target mass. What the surplus loses
     * is a place in the halving -- it is never deepened. The cap costs ranking
     * resolution on wide roots, not coverage.
     *
     * A Python-side copy of the number would be a second home for it; this is
     * the first. (Deliberately does not name the caller-side knob: a tripwire in
     * tests/test_gumbel_config_validation.py greps this file for it, to keep the
     * Python MIN_TOPK refusal the single authority on where that knob is
     * clamped. The tripwire is coarse on purpose -- do not weaken it.) */
    /* 1 = start_gumbel_sims takes the optional trailing q_spread_floor (#1582).
     * The Python driver ALWAYS passes it (1e-8 by default), and
     * ext_check.REQUIRED_SYMBOLS refuses a build without this constant. */
    if (PyModule_AddIntConstant(m, "GSS_Q_SPREAD_FLOOR_ARG", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    /* 1 = start_gumbel_sims takes the optional trailing interior_raw_value, which
     * the Python driver always passes. ext_check.REQUIRED_SYMBOLS refuses a build
     * without it. */
    if (PyModule_AddIntConstant(m, "GSS_INTERIOR_RAW_VALUE_ARG", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    /* 1 = start_gumbel_sims takes the optional trailing per_board_rounds after
     * interior_raw_value, which the Python driver always passes.
     * ext_check.REQUIRED_SYMBOLS refuses a build without it. */
    if (PyModule_AddIntConstant(m, "GSS_PER_BOARD_ROUNDS_ARG", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    /* 1 = the leaf encoders read CBoard.hist_fill (the UCI engine's HistoryFill).
     * The field took padding, so sizeof(CBoard) cannot tell an older build, which
     * would leave the leaves' missing history empty while the root's is filled:
     * uci/selfcheck.UCI_EXTRA_SYMBOLS refuses a build without the marker. */
    if (PyModule_AddIntConstant(m, "CBOARD_HISTORY_FILL", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    /* Older trees accepted set_repetition_rule but ignored it in PUCT. */
    if (PyModule_AddIntConstant(m, "PUCT_REPETITION_RULE", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    /* 1 = batch_descend_puct / batch_descend_puct_tb take the optional trailing
     * stop_at_pending. ext_check.REQUIRED_SYMBOLS refuses a build without it. */
    if (PyModule_AddIntConstant(m, "PUCT_STOP_AT_PENDING_ARG", 1) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    if (PyModule_AddIntConstant(m, "GSS_MAX_CANDS", GSS_MAX_CANDS) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    /* Which slider backend THIS binary compiled: "pext", "magic", or "rays".
     * The tree carries its own copy of CBoard's movegen — a provider reaches it
     * through a capsule, never an #include — so this answers only for
     * _mcts_tree.so and must be read per module. */
    if (PyModule_AddStringConstant(m, "SLIDER_BACKEND",
                                   DEEPFIN_SLIDER_BACKEND_NAME) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
