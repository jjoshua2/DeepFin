"""One bounded, gated GPU timing panel. No training, game play or estimator selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts import width_panel as panel  # noqa: E402 (direct script bootstrap)

Record = dict[str, Any]
Pair = tuple[np.ndarray, np.ndarray]


def require(ok: Any, message: str) -> None:
    if not ok:
        raise ValueError(message)


def write(path: Path, obj: Any) -> None:
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True)
        f.write("\n")


def check(a: argparse.Namespace) -> None:
    require(time.time() < min(a.until, panel.END), "stop time")
    for path in (a.pause, a.stop_all):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        raise RuntimeError("pause or stop requested")


def raw_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.tobytes(order="C"))
    return h.hexdigest()


def save_arrays(path: Path, arrays: Record) -> None:
    require("allow_pickle" not in arrays and all(not x.dtype.hasobject for x in arrays.values()), "unsafe archive")
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def serve(ev: Any, waves: list[list[Record]], x: np.ndarray, save: bool) -> list[Pair]:
    """Issue all slots in a wave before the first completion wait. Archive only off-clock."""
    results: list[Pair] = []
    for wave in waves:
        pending = []
        for req in wave:
            n, begin, slot = req["n"], req["start"], req["slot"]
            np.copyto(ev.get_input_buffer(n, slot=slot), x[begin:begin + n], casting="no")
            if req["kind"] == "root_sync":
                pair = ev.evaluate_inplace(n, copy_out=True, slot=slot)
                if save:
                    results.append(pair)
            else:
                pending.append(ev.evaluate_inplace_async(n, slot=slot))
        for p, w, done in pending:
            require(done is not None, "missing asynchronous completion")
            done.synchronize()
            if save:
                results.append((p.numpy().copy(), w.numpy().copy()))
    return results


def counts(ev: Any, mode: str) -> list[int]:
    if mode != "route":
        return []
    ff = ev.model.blocks[5].ffn
    ff.check()
    return list(ff.counts())


def graph_stats(ev: Any, waves: list[list[Record]]) -> Record:
    stats = ev.cuda_graph_stats
    shapes = sorted({n for wave in waves for req in wave for n in req["chunks"]})
    require(stats and ev.cuda_graphs and ev.forward_chunk_rows == 512 and ev.model._inference_only is True
            and not ev.pads_to_compiled_buckets and ev._max_batch == 4096 and not ev._legal_bf16
            and not ev._input_bf16 and ev._use_amp and ev._use_cuda
            and ev.n_slots == max(map(len, waves)) and list(ev.cuda_graph_shapes) == shapes
            and stats["graphs"] == stats["captures"] == len(shapes) and stats["max_rows"] == 512
            and not any(stats[k] for k in ("recaptures", "eager_over_max_rows", "eager_over_max_graphs",
                                           "eager_relations")), "graph proof failed")
    return stats


def check_delta(before: Record, after: Record, waves: list[list[Record]], reps: int) -> None:
    calls = [req["chunks"] for wave in waves for req in wave]
    split = [chunks for chunks in calls if len(chunks) > 1]
    for key, each in (("replays", sum(map(len, calls))), ("chunked_forwards", len(split)),
                      ("forward_chunks", sum(map(len, split)))):
        require(after[key] - before[key] == reps * each, f"wrong {key}")


def build(path: str, model: Any) -> Any:
    if path == "collect":
        from chess_anti_engine.simple_rl.collect import CollectSettings, _evaluator

        return _evaluator(model, CollectSettings(games=3840, device="cuda", sims=100, concurrency=128,
                                                topk=16, eval_max_batch=4096, eval_chunk_rows=512,
                                                search_heads_only=True))
    from scripts.arena_standard import build_arena_evaluator

    return build_arena_evaluator(model, device="cuda", max_batch=4096, n_slots=2, cuda_graphs=True)


def features(actor: Any, x: np.ndarray, amp: bool) -> np.ndarray:
    import torch

    from chess_anti_engine.inference import _forward_no_grad

    observed = []

    def capture(_module: Any, inputs: Any) -> None:
        observed.append(inputs[0].float().mean(1))

    handle = actor.blocks[5].ffn.register_forward_pre_hook(capture)
    try:
        _forward_no_grad(actor, torch.from_numpy(x).to("cuda"), device="cuda", use_amp=amp, amp_dtype="bfloat16")
    finally:
        handle.remove()
    require(len(observed) == 1, "feature hook")
    return observed[0].cpu().numpy()


def eager(model: Any, device_input: Any) -> Pair:
    from chess_anti_engine.inference import _forward_no_grad, _policy_output_full

    out = _forward_no_grad(model, device_input, device="cuda", use_amp=True, amp_dtype="bfloat16")
    require(set(out) == {"policy_own", "wdl"}, "extra heads")
    return _policy_output_full(out).float().cpu().numpy(), out["wdl"].float().cpu().numpy()


def capture_proof(ev: Any, mode: str, waves: list[list[Record]], x: np.ndarray) -> Record:
    """Witness the physical FFN projections during actual capture, then remove all hooks."""
    import torch

    from scripts.optional_width import capacity

    seen: dict[str, list[tuple[int, ...]]] = {}
    handles = []

    def witness(name: str, module: Any) -> None:
        def hook(_layer: Any, inp: Any, out: Any) -> None:
            require(out.dtype == torch.bfloat16, "projection did not run BF16")
            if torch.cuda.is_current_stream_capturing():
                seen.setdefault(name, []).append((len(out), *inp[0].shape[1:], out.shape[-1]))

        handles.append(module.register_forward_hook(hook))

    ff = ev.model.blocks[5].ffn
    base = ff.base if mode in ("route", "split") else ff
    witness("base_in", base[0])
    witness("base_out", base[2])
    if mode in ("route", "split"):
        witness("extra_in", ff.extra[0])
        witness("extra_out", ff.extra[2])
    try:
        for _ in range(2):
            serve(ev, waves, x, False)
    finally:
        for h in handles:
            h.remove()
    counts(ev, mode)
    shapes = list(ev.cuda_graph_shapes)
    for group, rows, width in (("base", shapes, 768 if mode == "concat" else 384),
                               ("extra", [capacity(n) if mode == "route" else n for n in shapes], 384)):
        if group == "extra" and mode not in ("route", "split"):
            continue
        require(sorted(seen[group + "_in"]) == sorted((n, 64, 256, width) for n in rows)
                and sorted(seen[group + "_out"]) == sorted((n, 64, width, 256) for n in rows),
                "wrong FFN schedule")
    return {"layers": seen, "stats": graph_stats(ev, waves), "shapes": shapes, "counts": counts(ev, mode)}


def jobs(waves: list[list[Record]]):
    for i, req in enumerate(req for wave in waves for req in wave):
        off = 0
        for n, bill in zip(req["chunks"], req["capacity"], strict=True):
            yield i, off, req["start"] + off, n, bill
            off += n
        require(off == req["n"], "incomplete chunks")


def verify_delta(pre: list[int], post: list[int], expected: list[int], repeats: int) -> None:
    require(len(pre) == len(post) == len(expected)
            and all(b - a == repeats * k for a, b, k in zip(pre, post, expected, strict=True)),
            "wrong selected count, extra capacity or live rows")


def tail_hashes(ev: Any, waves: list[list[Record]]) -> dict[str, str]:
    """Digest each slot's last live response only after all completions."""
    last = {req["slot"]: req["n"] for wave in waves for req in wave}
    return {str(i): raw_hash(ev._pinned_pols[i][:n].numpy(), ev._pinned_wdls[i][:n].numpy())
            for i, n in last.items()}


def audit(ctx: Any, before: bool) -> Record:
    """Reconstruct every request from its physical chunks and compare independent eager outputs."""
    import torch

    from scripts.width_numerics import Auditor

    auditor = Auditor(ctx.fit, ctx.cut, ctx.indices)
    checks: Record = {}
    for path, waves in ctx.paths.items():
        evaluators = ctx.evs[path]
        router = evaluators["route"]
        for b, (x, legal) in enumerate(ctx.blocks):
            check(ctx.args)
            key = f"{path}_{b}"
            start_counts = counts(router, "route")
            responses = {m: serve(ev, waves, x, True) for m, ev in evaluators.items()}
            tail = {m: tail_hashes(ev, waves) for m, ev in evaluators.items()}
            served_counts = counts(router, "route")
            rows = []
            selected_total = extra_total = 0
            for i, off, lo, n, capacity in jobs(waves):
                sl = slice(lo, lo + n)
                batch = x[sl]
                device_input = torch.from_numpy(batch).to("cuda")
                actual: dict[str, Pair] = {}
                materials = {"fp32": ctx.fp32[path, b, lo], "bf16": features(ctx.refs["short"], batch, True)}
                first = counts(router, "route")
                for mode, ev in evaluators.items():
                    packed = tuple(out[off:off + n] for out in responses[mode][i])
                    np.copyto(ev.get_input_buffer(n), batch, casting="no")
                    pair = ev.evaluate_inplace(n, copy_out=True)
                    ref = eager(ctx.refs[mode], device_input)
                    require(raw_hash(*packed) == raw_hash(*pair) == raw_hash(*ref), "same-shape output drift")
                    actual[mode] = pair
                    materials[mode + "_policy"] = pair[0][:, ctx.indices]
                    materials[mode + "_wdl"] = pair[1]
                score, selected = (t.numpy() for t in router.model.blocks[5].ffn.audit(n))
                materials.update(score=score, selected=selected)
                chosen = int(selected.sum())
                verify_delta(first, counts(router, "route"), [chosen, capacity, n], 1)
                selected_total += chosen
                extra_total += capacity
                auditor.observe(path, b, legal[sl], materials["fp32"], materials["bf16"], score, selected, actual)
                rows.append({"start": lo, "n": n, "capacity": capacity, "selected": chosen,
                             "inputs": raw_hash(batch, legal[sl]), "evidence": raw_hash(*materials.values()),
                             "full_outputs": {m: raw_hash(*pair) for m, pair in actual.items()}})
                if before:
                    save_arrays(ctx.args.out / f"chunk_{key}_{lo}.npz", materials)
            expected = [selected_total, extra_total, len(x)]
            verify_delta(start_counts, served_counts, expected, 1)
            verify_delta(served_counts, counts(router, "route"), expected, 1)
            ctx.refs["route"].blocks[5].ffn.check()
            checks[key] = {"expected": expected, "tail": tail, "chunks": rows}
    result = {"blocks": checks, "numerics": auditor.finish()}
    if before:
        save_arrays(ctx.args.out / "numerics.npz", auditor.arrays())
    return result


def measure(ctx: Any, proof: Record) -> None:
    intervals = []
    stamps = []
    for spec in panel.plan()["slots"]:
        check(ctx.args)
        mode, path, b = spec["mode"], spec["path"], spec["block"]
        rows, waves = ctx.blocks[b][0], ctx.paths[path]
        ev = ctx.evs[path][mode]
        truth = proof["blocks"][f"{path}_{b}"]
        expected = truth["expected"] if mode == "route" else []
        pre = graph_stats(ev, waves)
        old = counts(ev, mode)
        reps = spec["repeats"]
        start = time.perf_counter_ns()
        for _ in range(reps):
            serve(ev, waves, rows, False)
        end = time.perf_counter_ns()
        post = graph_stats(ev, waves)
        new = counts(ev, mode)
        check_delta(pre, post, waves, reps)
        verify_delta(old, new, expected, reps)
        tail = tail_hashes(ev, waves)
        require(tail == truth["tail"][mode], "service response drift")
        stamps.append({"id": spec["id"], "before": pre, "after": post, "counts": [old, new], "tail": tail})
        intervals.append({"id": spec["id"], "start_ns": start, "end_ns": end})
    write(ctx.args.out / "slots.json", stamps)
    write(ctx.args.out / "intervals.json", {"plan_sha": panel.digest(), "slots": intervals})


def run(a: argparse.Namespace, journal: Record) -> None:
    import torch

    from chess_anti_engine.moves.torch_maps import compact_to_full_index
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint
    from scripts.optional_width import make

    blocks, fit, cut = panel.load_inputs(a.study)
    paths = panel.plan()["paths"]
    write(a.out / "inputs.json", {"plan": panel.plan(), "plan_sha": panel.digest(),
                                  "blocks": [raw_hash(x, legal) for x, legal in blocks]})
    check(a)
    torch.set_num_threads(1)
    require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    require(not torch.backends.cuda.matmul.allow_tf32, "TF32 active")
    journal.update(torch=str(torch.__version__), python=sys.version.split()[0], numpy=np.__version__,
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
                   capability=torch.cuda.get_device_capability(), memory_start=torch.cuda.mem_get_info())
    journal["sources"] = {name: panel.file_sha(ROOT / "scripts" / name) for name in
                          ("bench_optional_width.py", "optional_width.py", "width_numerics.py", "width_panel.py")}
    journal["models"] = {name: panel.file_sha(a.study / name) for name in ("actor.pt", "branch.pt")}
    actor = load_model_from_checkpoint(a.study / "actor.pt", device="cpu", require_complete=True)
    extra = torch.load(a.study / "branch.pt", map_location="cpu", weights_only=True)
    indices = compact_to_full_index(torch.device("cpu")).numpy().astype(np.int64)
    require(indices.shape == (1858,) and len(np.unique(indices)) == 1858, "policy map")
    np.save(a.out / "indices.npy", indices)

    def candidate(mode: str) -> Any:
        return make(actor, extra, fit, cut, mode).to("cuda")

    def mark(label: str) -> None:
        torch.cuda.synchronize()
        check(a)
        journal["phases"].append([label, time.time_ns(), time.perf_counter_ns(),
                                  torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()])

    refs = {m: candidate(m) for m in panel.MODES}
    fp32 = {}
    for path, waves in paths.items():
        for b, (x, _legal) in enumerate(blocks):
            check(a)
            for _, _, lo, n, _ in jobs(waves):
                fp32[path, b, lo] = features(refs["short"], x[lo:lo + n], False)
    mark("reference")
    evs = {p: {m: build(p, candidate(m)) for m in panel.MODES} for p in paths}
    ctx = argparse.Namespace(args=a, blocks=blocks, fit=fit, cut=cut, indices=indices, refs=refs,
                             fp32=fp32, evs=evs, paths=paths)
    captures = {}
    for p in paths:
        for m in panel.MODES:
            check(a)
            captures[p + "_" + m] = capture_proof(evs[p][m], m, paths[p], blocks[0][0])
    write(a.out / "captures.json", captures)
    mark("capture")
    pre = audit(ctx, True)
    write(a.out / "pre.json", pre)
    mark("validated")
    measure(ctx, pre)
    mark("timed")
    post = audit(ctx, False)
    write(a.out / "post.json", post)
    require(pre == post, "pre/post audit disagreement")
    journal["final"] = {
        f"{p}_{m}": {"stats": graph_stats(ev, paths[p]), "counts": counts(ev, m)}
        for p in paths for m, ev in evs[p].items()
    }
    mark("rechecked")
    panel.check_study(a.study)
    mark("complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "out", "stop-all", "pause", "permit"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--until", type=int, required=True)
    a = parser.parse_args()
    from chess_anti_engine.utils.gpu_gate import ENV_ALLOW, ENV_PASSED, ENV_TEST, require_gpu_idle

    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "gate override or inheritance")
    require("torch" not in sys.modules and Path.cwd() == ROOT, "uncontrolled runtime")
    check(a)
    panel.require_permit(a.permit, a.study, a.out, a.stop_all, a.pause, a.revision, a.until)
    panel.check_study(a.study)
    check(a)
    gate = require_gpu_idle("bench_optional_width", device="cuda")
    require(gate.status == "OK", "fresh GPU admission required")
    check(a)
    a.out.mkdir()
    journal: Record = {"revision": a.revision, "gate": gate.status, "notes": gate.notes,
                       "phases": [["admitted", time.time_ns(), time.perf_counter_ns()]]}
    run(a, journal)
    write(a.out / "child.json", journal)
    files = sorted(a.out.iterdir())
    with (a.out / "SHA256SUMS").open("x") as stream:
        for f in files:
            check(a)
            require(f.is_file() and not f.is_symlink(), "invalid output")
            print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name, sep="  ", file=stream)
    check(a)
    print("complete", hashlib.sha256((a.out / "SHA256SUMS").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
