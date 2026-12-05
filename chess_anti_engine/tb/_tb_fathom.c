/* The one translation unit that compiles the vendored Fathom prober.
 *
 * fathom/src/tbprobe.c is included UNMODIFIED (it in turn includes tbchess.c
 * and stdendian.h); including it here rather than compiling it as its own
 * source gives this file access to Fathom's static probe_wdl/probe_dtz, which
 * its public header does not export, without patching the vendored code.
 * Provenance, licence and file hashes: fathom/VENDORED.md.
 *
 * No locking here: _tb_ext.c serialises init against probes and root probes
 * against each other. See _tb_fathom.h.
 */
#include "_tb_fathom.h"

#include <stdlib.h>

/* #1789 diagnostics, counted by the DEEPFIN-LOCAL line in probe_table: the
 * calling thread's table look-ups by kind (Fathom's WDL / DTM / DTZ enum
 * order): every probe_wdl_table / probe_dtz_table, the recursive ones inside
 * probe_dtz included. Thread-local, so a probe's numbers are its own
 * thread's whatever runs beside it. */
static _Thread_local unsigned long long df_table_probes[3];

void df_tb_thread_counters(DfTbCounters *out) {
    out->wdl = df_table_probes[0];
    out->dtz = df_table_probes[2];
}

/* Fathom's own sources trip a few of the project's baseline warnings
 * (-Wshadow, -Wsign-compare, ...). They are upstream code we do not edit, so
 * the warnings are silenced for the included file only. */
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wstrict-prototypes"
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
#endif
#include "fathom/src/tbprobe.c"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static void df_to_pos(const DfTbPos *in, Pos *out) {
    out->white = in->white;
    out->black = in->black;
    out->kings = in->kings;
    out->queens = in->queens;
    out->rooks = in->rooks;
    out->bishops = in->bishops;
    out->knights = in->knights;
    out->pawns = in->pawns;
    out->rule50 = (uint8_t)(in->rule50 > 255u ? 255u : in->rule50);
    out->ep = (uint8_t)in->ep;
    out->turn = in->turn ? true : false;
}

/* En-passant square handed to Fathom: 0 = none, -1 = refuse the position.
 *
 * ⚑ Fathom trusts pos->ep. Its ep capture removes whatever stands on ep∓8, so a
 * bogus square can delete a KING (a segfault inside the probe) or invent a
 * capture that changes the DTZ. Three cases, mirroring python-chess:
 *
 *  - no side-to-move pawn can capture onto the square (python-chess's
 *    generate_pseudo_legal_ep: ep empty, a capturer on rank 5/4 attacking it):
 *    python-chess's probe ignores the square, so it is dropped here too. This
 *    is the normal "double push with no capturer" case, and also any
 *    impossible square nobody can capture onto;
 *  - a capturer exists and an enemy pawn stands on ep∓8: a real ep capture,
 *    passed through (even if ep±8 is occupied, which python-chess's
 *    _valid_ep_square calls invalid: the capture never touches that square);
 *  - a capturer exists but ep∓8 is not an enemy pawn: python-chess would apply
 *    a nonsense capture (removing a knight, or the king, from ep∓8), so the
 *    position is refused as illegal (python-chess's is_valid() agrees:
 *    STATUS_INVALID_EP_SQUARE). */
static int df_ep_square(const DfTbPos *in) {
    unsigned ep = in->ep;
    if (ep == 0) return 0;
    if (ep >= 64u) return -1;
    const uint64_t us = in->turn ? in->white : in->black;
    const uint64_t them = in->turn ? in->black : in->white;
    const uint64_t occ = in->white | in->black;
    const unsigned file = ep % 8;
    if (occ & (1ULL << ep)) return 0;  /* python-chess: no ep move at all */
    /* Squares from which a side-to-move pawn attacks ep, on its capture rank. */
    const uint64_t capture_rank = in->turn ? 0x000000FF00000000ULL : 0x00000000FF000000ULL;
    uint64_t from = 0;
    if (in->turn) {
        if (file > 0 && ep >= 9) from |= 1ULL << (ep - 9);
        if (file < 7 && ep >= 7) from |= 1ULL << (ep - 7);
    } else {
        if (file > 0 && ep + 7 < 64) from |= 1ULL << (ep + 7);
        if (file < 7 && ep + 9 < 64) from |= 1ULL << (ep + 9);
    }
    if (!(from & capture_rank & in->pawns & us)) return 0;
    /* A capturer on the capture rank implies ep is on rank 6/3, so ep∓8 is on
     * the board. The capture removes exactly that square's piece: if it is an
     * enemy pawn the capture is well-formed (whatever stands on ep±8 is never
     * touched -- python-chess and Fathom give the same value), otherwise it is
     * the nonsense capture that deleted a king. */
    const unsigned pushed = in->turn ? ep - 8 : ep + 8;
    if (!(in->pawns & them & (1ULL << pushed))) return -1;
    return (int)ep;
}

/* Common gate: invalid positions are refused before Fathom sees them (its
 * search-time entry points assume a legal position), castling rights and
 * positions above the loaded tables are "unavailable" exactly like
 * python-chess's KeyError. */
static int df_gate(const DfTbPos *in, Pos *pos) {
    df_to_pos(in, pos);
    int ep = df_ep_square(in);
    if (ep < 0) return DF_TB_INVALID;
    pos->ep = (uint8_t)ep;
    if (!is_valid(pos)) return DF_TB_INVALID;
    if (in->castling != 0) return DF_TB_UNAVAILABLE;
    /* Above the loaded tables: None. python-chess (up to 7 men) sometimes
     * still answers through a capture that reaches the tables, and Fathom
     * would sometimes answer through an ep capture python-chess never tries
     * first -- neither is a table answer, so this is a documented difference
     * (docs/tablebase_prober.md), not mirrored. */
    if ((unsigned)popcount(pos->white | pos->black) > TB_LARGEST) return DF_TB_UNAVAILABLE;
    return DF_TB_OK;
}

int df_tb_init(const char *path) {
    int rc = tb_init(path) ? 0 : -1;
    /* Fathom printf()s "info string Incomplete tablebase file ..." for a
     * dropped table; flush it now so it lands next to the load lines. */
    fflush(stdout);
    return rc;
}

int df_tb_num_tables(void) {
    return dfNumTables;
}

const char *df_tb_table_name(int i, int *has_dtz) {
    if (i < 0 || i >= dfNumTables) return NULL;
    *has_dtz = dfTables[i].be->hasDtz ? 1 : 0;
    return dfTables[i].name;
}

static void df_mark_error(struct BaseEntry *be) {
    for (int h = 0; h < (1 << TB_HASHBITS); h++)
        if (tbHash[h].ptr == be)
            atomic_store_explicit(&tbHash[h].error, true, memory_order_relaxed);
}

static int df_has_error(struct BaseEntry *be) {
    for (int h = 0; h < (1 << TB_HASHBITS); h++)
        if (tbHash[h].ptr == be && atomic_load_explicit(&tbHash[h].error, memory_order_relaxed))
            return 1;
    return 0;
}

int df_tb_validate_table(int i, int *failed_dtz) {
    *failed_dtz = 0;
    if (i < 0 || i >= dfNumTables) return DF_TB_UNAVAILABLE;
    struct BaseEntry *be = dfTables[i].be;
    for (int type = WDL; type <= DTZ; type += DTZ - WDL) {
        if (type == DTZ && !be->hasDtz) break;
        int ok = 1;
        LOCK(tbMutex);
        if (df_has_error(be)) {
            ok = 0;
        } else if (!atomic_load_explicit(&be->ready[type], memory_order_relaxed)) {
            if (init_table(be, dfTables[i].name, type))
                atomic_store_explicit(&be->ready[type], true, memory_order_release);
            else {
                df_mark_error(be);
                ok = 0;
            }
        }
        UNLOCK(tbMutex);
        if (!ok) {
            *failed_dtz = type == DTZ;
            return DF_TB_UNAVAILABLE;
        }
    }
    return DF_TB_OK;
}

unsigned df_tb_largest(void) {
    return TB_LARGEST;
}

void df_tb_counts(unsigned *n_wdl, unsigned *n_dtz, unsigned *largest_dtz) {
    unsigned top = 0;
    /* After a clearing init (tb_init("") / tb_free) Fathom zeroes numWdl but
     * leaves tbNumPiece/tbNumPawn stale, and tb_free NULLs the entry arrays:
     * only walk them while a table set is loaded. */
    if (numWdl == 0 || pieceEntry == NULL || pawnEntry == NULL) {
        *n_wdl = 0;
        *n_dtz = 0;
        *largest_dtz = 0;
        return;
    }
    for (int i = 0; i < tbNumPiece; i++)
        if (pieceEntry[i].be.hasDtz && pieceEntry[i].be.num > top) top = pieceEntry[i].be.num;
    for (int i = 0; i < tbNumPawn; i++)
        if (pawnEntry[i].be.hasDtz && pawnEntry[i].be.num > top) top = pawnEntry[i].be.num;
    *n_wdl = (unsigned)numWdl;
    *n_dtz = (unsigned)numDtz;
    *largest_dtz = top;
}

void df_tb_free(void) {
    tb_free();
}

int df_tb_probe_wdl(const DfTbPos *in, int *out) {
    Pos pos;
    int gate = df_gate(in, &pos);
    if (gate != DF_TB_OK) return gate;
    int success = 0;
    int v = probe_wdl(&pos, &success);
    if (success == 0) return DF_TB_UNAVAILABLE;
    *out = v;
    return DF_TB_OK;
}

int df_tb_probe_dtz(const DfTbPos *in, int *out) {
    Pos pos;
    int gate = df_gate(in, &pos);
    if (gate != DF_TB_OK) return gate;
    int success = 0;
    int v = probe_dtz(&pos, &success);
    if (success == 0) return DF_TB_UNAVAILABLE;
    *out = v;
    return DF_TB_OK;
}

int df_tb_probe_root(const DfTbPos *in, int has_repeated, int use_rule50,
                     DfTbRootMove *out, int *n_out) {
    Pos pos;
    int gate = df_gate(in, &pos);
    if (gate != DF_TB_OK) return gate;
    *n_out = 0;

    /* Per-move DTZ from tb_probe_root's results array: |dtz| plus a WDL whose
     * side of 2 gives the sign. Ranks and scores from tb_probe_root_dtz. Both
     * are Fathom's own computations over gen_legal/gen_moves; they are joined
     * by move below, never recomputed here. */
    unsigned results[TB_MAX_MOVES];
    unsigned res = tb_probe_root_impl(pos.white, pos.black, pos.kings, pos.queens,
                                      pos.rooks, pos.bishops, pos.knights, pos.pawns,
                                      pos.rule50, pos.ep, pos.turn, results);
    if (res == TB_RESULT_FAILED) return DF_TB_UNAVAILABLE;

    struct TbRootMoves *rm = (struct TbRootMoves *)malloc(sizeof(struct TbRootMoves));
    if (rm == NULL) return -1;
    if (!root_probe_dtz(&pos, has_repeated != 0, use_rule50 != 0, rm)) {
        free(rm);
        return DF_TB_UNAVAILABLE;
    }
    unsigned n_results = 0;
    while (n_results < TB_MAX_MOVES && results[n_results] != TB_RESULT_FAILED) n_results++;
    if (rm->size != n_results || rm->size > DF_TB_MAX_ROOT_MOVES) {
        free(rm);
        return DF_TB_UNAVAILABLE;
    }
    for (unsigned i = 0; i < rm->size; i++) {
        TbMove mv = rm->moves[i].move;
        unsigned from = TB_MOVE_FROM(mv), to = TB_MOVE_TO(mv), promo = TB_MOVE_PROMOTES(mv);
        int found = -1;
        for (unsigned j = 0; j < n_results; j++) {
            unsigned r = results[j];
            if (TB_GET_FROM(r) == from && TB_GET_TO(r) == to && TB_GET_PROMOTES(r) == promo) {
                found = (int)j;
                break;
            }
        }
        if (found < 0) {
            free(rm);
            return DF_TB_UNAVAILABLE;
        }
        unsigned r = results[found];
        int mag = (int)TB_GET_DTZ(r);
        unsigned wdl = TB_GET_WDL(r);
        out[i].from_sq = (int)from;
        out[i].to_sq = (int)to;
        out[i].promotes = (int)promo;
        out[i].dtz = wdl > TB_DRAW ? mag : (wdl < TB_DRAW ? -mag : 0);
        out[i].rank = rm->moves[i].tbRank;
        out[i].score = rm->moves[i].tbScore;
    }
    *n_out = (int)rm->size;
    free(rm);
    return DF_TB_OK;
}
