# Volunteer readiness — what must be decided before the server admits strangers

Status: design note, 2026-12-01. **Nothing here is implemented.** Each blocker
needs the owner's choice of option first. The server is LAN-only today. Every
in-tree worker dials loopback with an operator-created account, and
`worker_self_register`, `require_worker_lease` and `allow_cleartext_http` are
all off.

This note comes from the server/worker security review of 2026-12-01. That
review's fixes are already merged or in review, and they are not repeated here:

| PR | fix |
|---|---|
| #1599 | sign-in throttle per account, plus a per-address ceiling |
| #1606 | request-body cap before auth |
| #1607 | self-registration username policy |
| #1608 | strict booleans for the two code-execution flags |
| #1609 | account creation logged at WARNING |

The 2026-08 review's ten findings are all fixed with tests, except transport
(finding 3, below).

Effort scale used below:

| label | effort |
|---|---|
| **S** | under a day |
| **M** | 1–3 days |
| **L** | a week or more, or needs infrastructure outside the repo |

Each option lists what it costs and what it breaks.

---

## 1. Transport: no TLS

**Threat:** anyone on the path reads the reusable HTTP Basic credential on every
request. They can also rewrite the manifest, whose sha256 is the only integrity
check on the model and the asset downloads.

Today the worker refuses `http://` to a non-loopback host (see
`docs/operations.md` → *Cleartext transport*). That turns silent exposure into a
loud failure, but it is not a fix.

| option | effort | what it breaks / costs |
|---|---|---|
| A. A TLS-terminating reverse proxy (Caddy or nginx with a real certificate) in front of uvicorn. The worker already accepts `https://`. | S (repo) + host setup | `_client_ip` must then trust the proxy's forwarded header from an **allowlisted proxy address only**. Otherwise IP bans and throttles collapse onto the proxy's IP (see its docstring). One-line config plus a test. |
| B. uvicorn serves TLS itself (`ssl_keyfile`/`ssl_certfile` keys in the schema). | S–M | Certificate renewal becomes a server restart, and the server is restart-gated mid-run. |
| C. A WireGuard/Tailscale overlay; volunteers join the network and the server stays HTTP. | M (ops) | Every volunteer must install and trust a VPN client. That is heavy for casual volunteers, and the overlay operator then holds the trust root. |

**Recommendation: A.** It changes the least code, renews certificates
independently of training restarts, and the proxy can also impose request-rate
limits. The `_client_ip` allowlist must land in the **same** PR as any proxy
deployment.

## 2. Model, Stockfish, worker wheel and opening books download without auth

**Threat:** the asset download routes in `chess_anti_engine/server/app.py`
(`_get_model_impl`, `_get_best_model_impl` and their siblings for Stockfish,
the worker wheel and the opening books) carry no auth dependency. Anyone who
can reach the port can fetch the published weights. Under the "weights private"
licence direction, that is the product leaking.

| option | effort | what it breaks / costs |
|---|---|---|
| A. Require `_auth_existing_user` on every asset GET, with a worker change to send `auth=` on downloads. Roll out the worker first, then flip a server flag (`require_auth_for_assets`, schema-validated, default off). | M | Old workers fail downloads after the flip, so the flip must wait until the fleet is upgraded. Any volunteer still gets the weights, by design. |
| B. A, plus short-lived signed download URLs: the manifest carries an HMAC token bound to user, asset sha and expiry. | M–L | More moving parts. It only helps if assets are later served from a CDN or object store. |
| C. Do not distribute weights: volunteers run an inference client against a server-side broker. | L | Defeats the purpose of distributed GPUs, because volunteers would contribute only Stockfish CPU. |

**Recommendation: A.** It is the minimum that matches "weights private from the
public". Be explicit that a volunteer **can** copy the weights: anyone who runs
the net holds it. If that is unacceptable, the answer is C or not admitting
volunteers, and no auth scheme changes that.

## 3. Worker-authored `priority` is unbounded

**Threat:** `priority` is a worker-authored shard field with no upper bound,
and it weights replay sampling. One uploader can therefore claim an outsized
share of the priority-weighted half of training draws. The upload path
validates finiteness of other fields but not the range of this one, and the
sampler (`chess_anti_engine/replay/sampling.py::priority_probabilities`,
`replay/disk_buffer.py::_append_shuffle_arrays`) drops only non-finite and
negative values.

| option | effort | what it breaks / costs |
|---|---|---|
| A. Server-side cap at ingest: reject a shard whose `priority` exceeds a configured `upload_max_row_priority` (schema key, default off; yaml failure category (b), i.e. validated `> 0`). | S | The right cap depends on the diff-focus settings (`df_norm_clip` etc.) and must be measured on banked shards before it is set, or legitimate shards get rejected. |
| B. The server recomputes priority itself from shard columns it already validates (`priority_policy_kl`, `priority_q_delta`) and the published config, ignoring the worker's value. | M | Those columns are worker-authored too, but they are bounded by construction: the KL of two validated distributions, and a q-delta in [−2, 2]. Duplicating the formula means it must be kept in step with `network_turn.py` and the C path. |
| C. The trainer clips each sampled row's priority at a quantile of the window, e.g. p99.9 × 10. | S–M | Changes the sampling of honest data slightly. Bounds the damage without trusting anyone. |

**Recommendation: B, with C as a cheap backstop now.** A cap without
recomputation still lets an attacker sit just under it on every row; B removes
the free parameter. C protects a run immediately, and it is *expected*
(not measured) to change little on honest data. Measure that on banked shards
before relying on it.

## 4. Bans and provenance never reach the trainer; no purge, no quota, no lease

**Threat:** a volunteer who uploads poisoned but well-formed data (legal-looking
positions with flipped `wdl_target`, policy mass on bad moves) keeps training
the net after they are banned. Four separate gaps cause this:

- **A ban is not retroactive.** Rows already pending, compacted or in the replay
  window stay. The documented procedure (`docs/operations.md` → *Quarantining a
  banned volunteer's shards*) builds a manifest. `build_era_probe_set.py`
  honours it, but **the trainer's replay ingest does not**. The procedure is
  also shard-level: one bad contributor costs every honest row compacted with
  them.
- **No per-account upload quota.** Rate and volume are bounded only by
  `max_upload_mb` per request and the compaction buffer, whose
  `upload_compact_buffer_bytes` defaults to 0, i.e. unbounded.
- **`require_worker_lease` is off.** Without it, any account may upload to any
  trial id. It cannot be turned on for the in-tree fleet (driver workers never
  lease; see *Requiring a lease for uploads*).
- **No content check beyond schema.** Shapes, finiteness, ranges and action-id
  ranges are checked. Move legality against the board and outcome plausibility
  are not.

| option | effort | what it breaks / costs |
|---|---|---|
| A. Ban-aware ingest: the trainer reads `bans.json` plus `provenance_migration.json` and drops rows by `contributors` range at ingest. A row-exact excision tool rewrites already-banked shards. | M | Rows already trained on stay trained on: the window ages them out. Needs `provenance_verified` handling exactly as documented. |
| B. Per-account quotas: positions per hour and bytes per day, enforced in `_upload_shard_impl` against `user_stats` (429 with Retry-After). Plus volunteer-only lease enforcement: require a lease for self-registered accounts and exempt operator accounts, so the in-tree fleet keeps working. | M | New schema keys (category (b)). Volunteers who burst get throttled. |
| C. Trust tiers: a new volunteer's rows go to a holdout pool and enter training only after an audit (e.g. a per-contributor agreement rate with Stockfish on a sample, or a per-contributor arena of a net trained with vs without their rows) or a probation period. | L | Delays volunteer data, and needs an audit yardstick per `docs/eval_protocol.md`. It is the only option that addresses well-formed poison. |

**Recommendation: A + B before admitting anyone. C before trusting volunteer
data at scale.** A and B make a ban mean something and bound the blast radius.
Schema validation cannot detect a competent poisoner; only C can. Until C
exists, keep volunteer data a minority of the window, so that one contributor's
share is bounded by quota as a fraction of total ingest.

## 5. `self_update` and `stockfish_from_server` run unsigned server code

**Threat:** a compromised server, or anyone who can rewrite the manifest (see
1), gets code execution on every worker with either flag on. `self_update`
pip-installs the server's wheel and `os.execv`s; `stockfish_from_server`
executes the server's binary. Both are verified only by a sha256 delivered in
the same manifest, so the check is integrity, not authenticity.

Both flags are opt-in. Since #1608, a quoted `"false"` no longer enables them.

| option | effort | what it breaks / costs |
|---|---|---|
| A. Sign artifacts offline: an ed25519 key held by the owner, off the server. The worker ships with the public key and refuses an unsigned or mis-signed wheel or binary. | M | A release step for every wheel/Stockfish publish, and key management (loss means re-issuing workers). A compromised server can still serve an *old* signed artifact unless versions are monotonic, so also check the version. |
| B. Remove both features for volunteers: they install the worker from a tagged release (pip/PyPI or GitHub release with checksums) and their own Stockfish build. The server only advertises the minimum version. | S | Updates rely on volunteers acting; stale workers get the existing compat 426 instead of auto-updating. |
| C. Keep both, behind TLS (1A) with certificate pinning in the worker. | S–M | Protects against the path, not against server compromise. |

**Recommendation: B for volunteers now, A if auto-update proves necessary.** A
volunteer's machine should not be one server compromise away from remote code
execution. The LAN fleet can keep using both flags, since the operator owns
both ends.

---

## Smaller items (should-fix, not blockers)

- **Upload replay window.** The duplicate-upload check is time-bounded and
  partly in memory (`recent_upload_shas` in `chess_anti_engine/server/app.py`),
  so it does not stop a resubmission indefinitely. Under quota (4B) this is
  bounded. Consider persisting receipts per account.
- **Security events an operator cannot see.** Version-gate-open, throttle
  trips, banned-identity refusals and invalid-shard quarantines are either at
  INFO (discarded under uvicorn) or not logged. A rate-limited WARNING follow-up
  is in progress.
- **Duplicate worker on one broker slot.** It retries forever, with a backoff of
  the poll interval plus the request timeout and a loud warning each cycle. It
  is not a spin, but it never escalates.
- **Assets with no sha256 in the manifest** download unverified, and any cached
  copy is reused (`worker_assets._download_opening_book`, `_existing_asset_is_valid`
  with no expected digest). The manifest always carries one today; refusing an
  empty digest would make that a rule.
