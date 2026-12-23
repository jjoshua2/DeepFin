# 2026-12-23 · Correction: the June test of attack links in the attention was empty

**The verdict "offline ≡ threat planes; shelved" on the dynamic board-relation bias (June 2026) is withdrawn. The option was never
tested.** Its status is *unread*: neither helpful nor useless. The line stands in the
[frozen ledger](../experiment_ledger.md) (table "FAILED / SHELVED"), which is not edited. This record corrects it.

## What the test was

`use_dynamic_relations` adds five matrices of links between squares (attacks, defends, pins, open lines, pawn tension) to every
attention score, with learned weights that start at zero. Two offline runs of 2026-06-15 trained a net from new weights on frozen
rows, once with the threat planes alone (`threat_planes`) and once with the threat planes and this option
(`dynamic_relations`). Both used seed 0 and the same rows.

## What it really compared

One net with itself. The run logs of the two arms agree to the last digit:

| Window | Shards | Updates | Held-out loss without → with the option | Nonzero losses in the logs that are identical |
|---|---:|---:|---|---:|
| `sidecar_sweep_20260615` | 1,463 | 5,775 | 4.864363789558411 → 4.864363789558411 | 116 of 116 |
| `sidecar_sweep_20260615d` | 962 | 3,812 | 5.573234558105469 → 5.573234558105469 | 85 of 85 |

The option adds 660 trained weights (11 blocks × 12 heads × 5 matrices). They cannot leave every loss untouched. "Equal to the threat planes" was read as "adds
nothing to them"; it meant "was not there".

One number does differ, the calibration error (0.03125 and 0.0302734375; 0.0542 and 0.0532). That is no effect of the option. The same number
also differs between other arms of that sweep whose losses are all identical.

## Why

- **The rows held no links.** Their files were written on 2026-05-25 and on 2026-06-01 and 02. The option, and the shard field that stores the links, came on
  2026-06-10. None of the 2,425 shards has the field (counted on 2026-12-23).
- **Nothing said so.** The trainer passes the links on if the batch has them and calls the net without them if not. The net then skipped
  the whole term. Its weights got no gradient and stayed at zero.
- **The self-play of today's scratch loop could not have used the option either:** its shared evaluator refuses inputs with links.

## More empty arms in the same sweeps

- `cat_blend_0p3` and `cat_blend_0p5` in the first window equal `baseline` in all 116 losses. So does `cat_blend_0p7` in the 56 that it logged
  before it was restarted and never finished. The second window ran all three again, and there they did change the training. A verdict on the blend can rest only on the second window.
- `sparse_ce` in the second window equals `baseline` in all 85 losses, because those rows lack its labels too. [The list of ideas](../archive/future_ideas.md)
  already says so, and no document draws a conclusion from it.

## What follows

- "Shelved" was no reason against links between squares in the attention, and must not be quoted as one.
- The old option is not taken up again. A new design computes its links inside the net from the input planes that every row and every search
  already carries, so there is no field that can be missing. It gets its own record before anything trains.
- With the code of the new design (#2141) the net refuses to train with the old option on rows without links.
- **The lesson for reading any test:** two arms whose losses agree to the last digit are one arm. Check that first, before the size of a
  difference.
