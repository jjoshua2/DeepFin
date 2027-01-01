/* The network's input row as 166 64-bit words (1,328 bytes) in place of 175 planes of 64 floats (44,800 bytes).
 *
 * The words hold the same facts as the planes of the layout lc0_root_legacy_meta + v2_threats, and nothing else:
 * model/packed_forward.py makes the planes from them, equal to the float encoder's bit for bit
 * (tests/test_packed_row.py holds the two against each other). Every word is a bitboard as the side to move sees
 * the board (bit 0 = a1 of a board whose mover plays upwards = element 0 of a plane), except the last:
 *
 *     0-95    8 positions x 12 kinds of men (ours P N B R Q K, then theirs); planes 0-103 without the flags
 *    96-123   extra planes 0-23 and 30-33: king zones, pins, pawn structure, outposts and space
 *   124-125   all attacked squares (ours, theirs)                                        extra 34, 35
 *   126-137   attacked squares by kind of man                                            extra 36-47
 *   138-139   hanging                                                                    extra 50, 51
 *   140-141   attacked by a cheaper man                                                  extra 52, 53
 *   142-145   safe checks by N, B, R, Q                                                  extra 54-57
 *   146-147   pawn tension                                                               extra 59, 60
 *   148-153   number of attackers, 3 bits a square (at most 7), ours and theirs          extra 48, 49 and 58
 *   154-159   pawn storm: 7 - ranks to the king, 3 bits a square, ours and theirs        extra 61, 62
 *   160-164   number of moves of the man on the square, 5 bits                           extra 24-29
 *   165       bits: 0-7 repetition flags, 8-11 castling (our Q, our K, their Q, their K), 12 black to move,
 *             13-19 rule 50 (at most 100), 20-23 file of the en passant square (8 = none)
 *
 * EQUAL WORDS ARE EQUAL PLANES, AND THE REVERSE. The planes are a function of the words. Back: words 0-147 and the
 * fields of word 165 are read off planes directly; storm and moves are one value for one number; the attacker counts,
 * of which the planes show no more than 4, follow from the men in words 0-11. So a cache that asks for equal rows
 * (LeafEvalCache) answers for the same leaves with either form.
 *
 * Include after _cboard_impl.h and _features_impl.h, whose tables and definitions it uses. */
#ifndef _PACKED_ROW_IMPL_H
#define _PACKED_ROW_IMPL_H

#define PACKED_ROW_WORDS 166

#define PACKED_NOT_FILE_A UINT64_C(0xfefefefefefefefe)
#define PACKED_NOT_FILE_H UINT64_C(0x7f7f7f7f7f7f7f7f)

/* What several words share: each man's attacks are worked out once. Index 0 = the side to move, 1 = the other. */
typedef struct {
    uint64_t men[2][6], occ[2], all;
    uint64_t by[2][6], any[2];        /* attacked squares, by kind of man and together */
    uint64_t count[2][3];             /* attackers of a square, 3 bits, stops at 7 (feat_accum_add) */
    uint64_t moves[5];                /* moves of the man on a square, 5 bits */
    uint64_t diag[2], straight[2];    /* what a bishop and a rook on the king's square would see */
    uint64_t pinned[2], pin_ray[2], discovers[2];
    int king[2], white;
} PackedFacts;

static inline uint64_t packed_orient(uint64_t b, int white) { return white ? b : __builtin_bswap64(b); }

static inline void packed_count(uint64_t c[3], uint64_t attacks) {
    uint64_t carry0 = c[0] & attacks;
    c[0] ^= attacks;
    uint64_t carry1 = c[1] & carry0;
    c[1] ^= carry0;
    uint64_t overflow = c[2] & carry1;
    c[2] |= carry1;
    c[0] |= overflow;
    c[1] |= overflow;
}

static inline uint64_t packed_sides(uint64_t b) { return ((b & PACKED_NOT_FILE_A) >> 1) | ((b & PACKED_NOT_FILE_H) << 1); }
static inline uint64_t packed_fill_up(uint64_t b) { b |= b << 8; b |= b << 16; return b | b << 32; }
static inline uint64_t packed_fill_down(uint64_t b) { b |= b >> 8; b |= b >> 16; return b | b >> 32; }

/* The men of `own` that stand alone between `king` and one of `sliders` behind them. `seen`: what the king's square
 * sees along these lines. With `line`, the whole lines of the board through the two are added to it. */
static uint64_t packed_screens(int king, uint64_t seen, uint64_t own, uint64_t all, uint64_t sliders, int straight, uint64_t *line) {
    uint64_t first = seen & own, found = 0;
    if (!first || !sliders) return 0;
    uint64_t behind = (straight ? rook_attacks(king, all ^ first) : bishop_attacks(king, all ^ first)) & ~seen & sliders;
    for (; behind; behind &= behind - 1) {
        int s = lsb64(behind);
        uint64_t both = ((uint64_t)1 << king) | ((uint64_t)1 << s);
        uint64_t through = both | (straight ? rook_attacks(king, 0) & rook_attacks(s, 0)
                                            : bishop_attacks(king, 0) & bishop_attacks(s, 0));
        uint64_t man = first & through & (straight ? rook_attacks(s, all) : bishop_attacks(s, all));
        found |= man;
        if (line && man) *line |= through;
    }
    return found;
}

/* All pawns of a side at once: their attacks, and 0 to 4 moves each as three bits. */
static void packed_pawns(PackedFacts *f, int s, uint64_t ep) {
    const int up = (s == 0) == f->white;
    const uint64_t all = f->all, pawns = f->men[s][0], aim = f->occ[1 - s] | ep;
    uint64_t left = up ? (pawns & PACKED_NOT_FILE_A) << 7 : (pawns & PACKED_NOT_FILE_A) >> 9;
    uint64_t right = up ? (pawns & PACKED_NOT_FILE_H) << 9 : (pawns & PACKED_NOT_FILE_H) >> 7;
    packed_count(f->count[s], left);
    packed_count(f->count[s], right);
    f->by[s][0] = left | right;
    uint64_t one = up ? (~all >> 8) & pawns : (~all << 8) & pawns;
    uint64_t two = up ? one & UINT64_C(0xff00) & (~all >> 16) : one & UINT64_C(0xff000000000000) & (~all << 16);
    uint64_t takes_left = up ? (left & aim) >> 7 : (left & aim) << 9;
    uint64_t takes_right = up ? (right & aim) >> 9 : (right & aim) << 7;
    uint64_t push = one ^ two, take = takes_left ^ takes_right, carry = push & take;
    uint64_t pushes = one & two, takes = takes_left & takes_right;
    f->moves[0] |= push ^ take;
    f->moves[1] |= pushes ^ takes ^ carry;
    f->moves[2] |= (pushes & takes) | (carry & (pushes ^ takes));
    if (ep & f->occ[1 - s]) {
        /* No legal board has a man on the en passant square. The planes count such a square twice, so do the words. */
        uint64_t add = PAWN_ATTACKS[1 - up][lsb64(ep)] & pawns;
        for (int b = 0; b < 3; b++) { uint64_t over = f->moves[b] & add; f->moves[b] ^= add; add = over; }
    }
}

static void packed_facts(const CBoard *b, PackedFacts *restrict f) {
    const int us = b->turn, them = 1 - us;
    memset(f, 0, sizeof *f);
    f->white = us == WHITE_C;
    for (int i = 0; i < 6; i++) {
        f->occ[0] |= f->men[0][i] = b->bb[i] & b->occ[us];
        f->occ[1] |= f->men[1][i] = b->bb[i] & b->occ[them];
    }
    const uint64_t all = f->all = f->occ[0] | f->occ[1];
    const uint64_t ep = (b->ep_square >= 0 && b->ep_square < 64) ? (uint64_t)1 << b->ep_square : 0;
    for (int s = 0; s < 2; s++) {
        packed_pawns(f, s, ep);
        for (int kind = 1; kind < 6; kind++) {
            for (uint64_t m = f->men[s][kind]; m; m &= m - 1) {
                int sq = lsb64(m);
                uint64_t a = feat_piece_attacks(sq, kind, all);
                uint64_t n = (uint64_t)popcount64(a & ~f->occ[s]);
                f->by[s][kind] |= a;
                packed_count(f->count[s], a);
                for (int i = 0; i < 5; i++) f->moves[i] |= ((n >> i) & 1) << sq;
            }
        }
        for (int kind = 0; kind < 6; kind++) f->any[s] |= f->by[s][kind];
        f->king[s] = f->men[s][5] ? lsb64(f->men[s][5]) : -1;
        if (f->king[s] >= 0) {
            f->diag[s] = bishop_attacks(f->king[s], all);
            f->straight[s] = rook_attacks(f->king[s], all);
        }
    }
    for (int s = 0; s < 2; s++) {
        const int king = f->king[s], target = f->king[1 - s];
        const uint64_t *own = f->men[s], *enemy = f->men[1 - s];
        if (king >= 0) {
            f->pinned[s] = packed_screens(king, f->diag[s], f->occ[s], all, enemy[2] | enemy[4], 0, &f->pin_ray[s])
                         | packed_screens(king, f->straight[s], f->occ[s], all, enemy[3] | enemy[4], 1, &f->pin_ray[s]);
        }
        if (target >= 0) {
            const int up = (s == 0) == f->white;
            const uint64_t diagonal = own[2] | own[4], straight = own[3] | own[4];
            uint64_t gives_check = (KNIGHT_ATTACKS[target] & own[1]) | (f->diag[1 - s] & diagonal)
                                 | (f->straight[1 - s] & straight) | (PAWN_ATTACKS[1 - up][target] & own[0]);
            if (gives_check)
                f->discovers[s] = feat_discovered_attack_mask(f->men[s], f->occ[s], all, target, up);
            else
                f->discovers[s] = packed_screens(target, f->diag[1 - s], f->occ[s], all, diagonal, 0, NULL)
                                | packed_screens(target, f->straight[1 - s], f->occ[s], all, straight, 1, NULL);
        }
    }
}

/* Writes all PACKED_ROW_WORDS words. */
static void cboard_encode_packed_row(const CBoard *b, uint64_t *restrict w) {
    PackedFacts facts;
    const PackedFacts *f = &facts;
    init_tables_features();
    packed_facts(b, &facts);
    const int white = f->white, us = b->turn, them = 1 - us;
#define PACKED_PUT(i, v) w[i] = packed_orient((v), white)

    /* 0-95: the position and the seven before it. */
    for (int i = 0; i < 6; i++) {
        PACKED_PUT(i, f->men[0][i]);
        PACKED_PUT(6 + i, f->men[1][i]);
    }
    int hist_n = b->hist_len < CBOARD_HISTORY_MAX ? b->hist_len : CBOARD_HISTORY_MAX;
    if (hist_n < 0) hist_n = 0;
    for (int h = 0; h < hist_n; h++) {
        int x = (b->hist_head - 1 - h + CBOARD_HISTORY_MAX) % CBOARD_HISTORY_MAX;
        for (int i = 0; i < 6; i++) {
            PACKED_PUT((h + 1) * 12 + i, b->hist_bb[x][i] & b->hist_occ[x][us]);
            PACKED_PUT((h + 1) * 12 + 6 + i, b->hist_bb[x][i] & b->hist_occ[x][them]);
        }
    }
    for (int h = hist_n; h < CBOARD_HISTORY_MAX; h++) {
        if (b->hist_fill) memcpy(w + (h + 1) * 12, w + hist_n * 12, 12 * sizeof(uint64_t));
        else memset(w + (h + 1) * 12, 0, 12 * sizeof(uint64_t));
    }

    /* 96-164: the facts of each side. */
    for (int s = 0; s < 2; s++) {
        const int up = (s == 0) == white, king = f->king[s];
        const uint64_t own = f->men[s][0], enemy = f->men[1 - s][0], enemy_hits = f->by[1 - s][0];
        const uint64_t zone = feat_king_zone(king, up);
        PACKED_PUT(96 + s * 5, zone);
        for (int kind = 1; kind < 5; kind++) PACKED_PUT(96 + s * 5 + kind, f->by[1 - s][kind] & zone);
        PACKED_PUT(106 + s * 3, f->pinned[s]);
        PACKED_PUT(107 + s * 3, f->pin_ray[s]);
        PACKED_PUT(108 + s * 3, f->discovers[s]);

        /* Pawns: passed, isolated, backward, connected. A backward pawn's support is a friend beside it or AHEAD on the
         * next files, as FEAT_BACKWARD_SUPPORT_MASKS has it. */
        uint64_t three = enemy | packed_sides(enemy), next = packed_sides(own);
        uint64_t met = up ? packed_fill_down(three >> 8) : packed_fill_up(three << 8);
        uint64_t beside = packed_sides(packed_fill_up(own) | packed_fill_down(own));
        uint64_t support = packed_sides(up ? packed_fill_down(own) : packed_fill_up(own));
        uint64_t stop_hit = up ? enemy_hits >> 8 : enemy_hits << 8;
        PACKED_PUT(112 + s * 4, own & ~met);
        PACKED_PUT(113 + s * 4, own & ~beside);
        PACKED_PUT(114 + s * 4, own & beside & stop_hit & ~support);
        PACKED_PUT(115 + s * 4, own & (next | next << 8 | next >> 8));
        uint64_t centre = own & UINT64_C(0x3c3c3c3c3c3c3c3c);
        PACKED_PUT(120 + s * 2, f->by[s][0] & ~enemy_hits);
        PACKED_PUT(121 + s * 2, up ? centre >> 8 | centre >> 16 : centre << 8 | centre << 16);

        PACKED_PUT(124 + s, f->any[s]);
        for (int kind = 0; kind < 6; kind++) PACKED_PUT(126 + s * 6 + kind, f->by[s][kind]);
        PACKED_PUT(138 + s, f->occ[s] & f->any[1 - s] & ~f->any[s]);
        const uint64_t *m = f->men[s], *hit = f->by[1 - s];
        PACKED_PUT(140 + s, ((m[1] | m[2] | m[3] | m[4]) & hit[0]) | ((m[3] | m[4]) & (hit[1] | hit[2])) | (m[4] & hit[3]));
        PACKED_PUT(146 + s, own & (up ? packed_sides(enemy) >> 8 : packed_sides(enemy) << 8));
        for (int i = 0; i < 3; i++) PACKED_PUT(148 + s * 3 + i, f->count[s][i]);

        uint64_t storm[3] = {0, 0, 0};
        if (king >= 0) {
            uint64_t file = UINT64_C(0x0101010101010101) << (king & 7);
            for (uint64_t near = enemy & (file | packed_sides(file)); near; near &= near - 1) {
                int sq = lsb64(near), closeness = 7 - abs((sq >> 3) - (king >> 3));
                for (int i = 0; i < 3; i++) storm[i] |= (uint64_t)((closeness >> i) & 1) << sq;
            }
        }
        for (int i = 0; i < 3; i++) PACKED_PUT(154 + s * 3 + i, storm[i]);
    }
    uint64_t checks_n = f->king[1] >= 0 ? KNIGHT_ATTACKS[f->king[1]] : 0, safe = ~f->any[1] & ~f->occ[0];
    PACKED_PUT(142, checks_n & safe);
    PACKED_PUT(143, f->diag[1] & safe);
    PACKED_PUT(144, f->straight[1] & safe);
    PACKED_PUT(145, (f->diag[1] | f->straight[1]) & safe);
    for (int i = 0; i < 5; i++) PACKED_PUT(160 + i, f->moves[i]);
#undef PACKED_PUT

    /* 165: the planes that hold one value, or one file. */
    int8_t hist_rep[CBOARD_HISTORY_MAX];
    uint64_t bits = (uint64_t)(cboard_root_rep_flags(b, hist_n, hist_rep) != 0);
    for (int h = 0; h < CBOARD_HISTORY_MAX; h++) bits |= (uint64_t)(hist_rep[h] != 0) << (h + 1);
    const int our_k = white ? WK_CASTLE : BK_CASTLE, our_q = white ? WQ_CASTLE : BQ_CASTLE;
    const int their_k = white ? BK_CASTLE : WK_CASTLE, their_q = white ? BQ_CASTLE : WQ_CASTLE;
    bits |= (uint64_t)((b->castling & our_q) != 0) << 8 | (uint64_t)((b->castling & our_k) != 0) << 9
          | (uint64_t)((b->castling & their_q) != 0) << 10 | (uint64_t)((b->castling & their_k) != 0) << 11;
    bits |= (uint64_t)(!white) << 12;
    bits |= (uint64_t)(b->halfmove_clock > 100 ? 100 : b->halfmove_clock) << 13;
    bits |= (uint64_t)((b->ep_square >= 0 && b->ep_square < 64) ? (b->ep_square & 7) : 8) << 20;
    w[165] = bits;
}

#endif  /* _PACKED_ROW_IMPL_H */
