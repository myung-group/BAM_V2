"""Export a trained RACEv2 model as StableHLO for a C++ (LAMMPS) runtime -- step 1 of the LAMMPS plan
(docs/RACEv2_lammps_export_plan_2026-11-06.md).

Exported function, one per padded shape bucket (n_pad atoms, e_pad edges), float64:

    (species i32[n_pad], receivers i32[e_pad], senders i32[e_pad], rvec f64[e_pad, 3], n_real i32[], e_real i32[],
     n_local i32[]) -> (e_local f64[], e_atom f64[n_pad], dE_local_drvec f64[e_pad, 3])

  * e_local = sum of the atomic energies of nodes 0 .. n_local-1 (the atoms owned by this MPI rank; ghosts follow
    them as nodes n_local .. n_real-1).  One rank with ghosts mapped to their owners: n_local = n_real.

  * receivers = centre atom i, senders = neighbour j (owned index of the image), rvec = x_j(image) - x_i, i.e. the
    edge vector of the training graphs (data.xyz_graphs.preprocess_graph: r = x_sender - (x_receiver + Sij . cell)).
    The model is evaluated with zero positions, identity cell and Sij = -rvec, so its edge vectors are exactly rvec;
    nothing else in RACEv2 depends on absolute positions.
  * padding: atoms n_real.. are padding (species 0, or that of atom 0 for a species-present export); edges e_real.. must
    have rvec = 0 and both ends in the padding rows n_real..n_pad-1, e.g. all (n_real, n_real), or spread over those rows
    as dsMD does (no atomics pile-up on one row) -- r = 0 edges carry no message (models.race, 2026-11-06) and
    padding-atom energies are masked out.
  * shared radial rows (--buckets n_pad:e_pad:k_pad:u_pad with u_pad > 0; k_pad 0 = none): two more inputs after n_local,
    uidx i32[e_pad] (the row of every edge) and urep i32[u_pad] (the edge whose radial input a row takes); the radial MLP
    runs on u_pad rows instead of e_pad edges (models.race HALF_EDGE).  Exact only when the edges of a row have the same
    radial input: an edge i <- j and its reverse j <- i (vector -r; with periodic images the reverse of shift S is -S) of
    ONE species (the shell channels and the core exclusion depend on the ordered species pair).  Every other edge keeps
    a row of its own.  Padding: padding edges may use any row, padding rows any edge (r = 0 edges carry no message and
    give zero gradients); dsMD spreads both (PjrtDeviceIo.h PjrtEdgePairs).  The per-edge dE_drvec then carries the
    radial part of a pair's gradient on the representative edge; the atom forces and the virial are those of the
    unshared model.  The metadata bucket lines are "bucket n_pad e_pad file k_pad u_pad".
  * energies exclude the isolated-atom / regression E0 (l_train); the per-species E0 table is in the metadata, add it
    in the caller.  Forces and virial follow from dE_drvec: F_i += g_e, F_j -= g_e (F = -dE/dx, r_e = x_j - x_i),
    virial W = -sum_e r_e (x) g_e.

    python -m race_v2.export.lammps <config.json> --ckpt <ckpt.pkl> --out <dir> [--backend e3nn|cue]
        [--buckets 128:4096 256:8192 ...] [--check <extxyz>]

--check compares, for every frame of the extxyz, the exported function (deserialised and run by JAX) against the
normal model call (energy, forces, stress); run it on a GPU node (no JAX on the login nodes).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def parse_buckets(items):
    return [tuple(int(v) for v in s.split(':')) for s in items]


def build(cfg_path, ckpt, backend, dtype='float64', core_exclusion=True):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from race_v2.training import train as T
    from race_v2.training.utils import load_checkpoint
    cfg = json.load(open(cfg_path))
    cfg['x64'] = True
    cfg['periodic'] = True                       # the weights do not depend on it; periodic path takes Sij / cell
    cfg['tp_backend'] = backend
    jax.config.update('jax_enable_x64', True)
    # core exclusion as the ASE calculators (inference.predict.resolve_core_exclusion): on by default
    from race_v2.inference.predict import resolve_core_exclusion
    cfg['core_exclusion'], ce_source = resolve_core_exclusion(cfg, core_exclusion)
    print(f"core exclusion: {'on' if cfg['core_exclusion'] else 'off'} ({ce_source})", file=sys.stderr)
    if cfg.get('atom_energies') is not None:
        # the config lists the elements and E0 (as inference.predict.Predictor): no data set is read
        zs, e0 = [int(z) for z in cfg['atomic_numbers']], [float(x) for x in cfg['atom_energies']]
        stats = {'shift_raw': 0.0, 'scale': 1.0, 'avg_n_neighbors': float(cfg.get('avg_n_neighbors', 25.0)),
                 'n_graphs': 1, 'n_atoms': 1}
        cfg.setdefault('learning_rate', 1e-3)
    else:
        (zs, e0, tr, va, te, stats) = T.build_datasets(cfg, sys.stderr)
    graphdef, _p, *_ = T.build_model(cfg, len(zs), e0, stats, sys.stderr)
    fdt = jnp.dtype(dtype)
    params = jax.tree.map(lambda x: jnp.asarray(x, fdt) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)
                          else jnp.asarray(x), load_checkpoint(ckpt)['ema_params'])
    model = nnx.merge(graphdef, params)
    return cfg, model, [int(z) for z in zs], [float(x) for x in e0]


def node_order() -> str:
    """BAM_NODE_ORDER (read at trace time by make_fn; impl_jax5 93): 'edge' (default) the node rows renumbered inside the
    program by their first received edge (see make_fn), '0' the caller's node numbering.
    Measured in dsMD (job 22448): with the benchmark files' atom order water 12,000 -1.0 %, LPSC 17,836 +0.3 %; with the
    same atoms in random order (what diffusion or an arbitrary input file gives) the unrenumbered program is 10.6 % / 7.2 %
    slower, the renumbered one keeps its speed."""
    m = (os.environ.get('BAM_NODE_ORDER', NODE_ORDER_DEFAULT) or NODE_ORDER_DEFAULT).strip().lower()
    if m not in ('0', 'edge'):
        raise ValueError(f"BAM_NODE_ORDER must be 0 or edge, got {m!r}")
    return m


NODE_ORDER_DEFAULT = 'edge'


def make_fn(model, cutoff, n_pad, e_pad, k_pad=None, u_pad=None):
    """k_pad (halo-exchange export, BAM_HALO_FFI=1): node-wise work on the first k_pad rows only (n_local <= k_pad)."""
    import jax
    import jax.numpy as jnp
    import jraph
    from race_v2.models import race as R

    relabel = node_order() == 'edge' and k_pad is None

    def fn(species, receivers, senders, rvec, n_real, e_real, n_local, uidx=None, urep=None):
        # u_pad (half-edge radial weights): uidx (e_pad,) = unique-edge row of every edge, urep (u_pad,) = one edge of
        # every unique row (padding: any padded edge); the edges i<-j and j<-i share a row
        inv = None
        if relabel:
            # BAM_NODE_ORDER=edge (impl_jax5 93): the whole model runs on node rows renumbered by the position of the
            # first edge each row receives (dsMD's cellpair edge order groups the edges by the cell of the center, so
            # this is "cell order": consecutive rows -- the consecutive blocks of the receiver-run edge kernels -- are
            # spatial neighbours and gather the same sender rows).  The classes [0, n_local) / [n_local, n_real) /
            # padding keep their index ranges (the masks below), the edge arrays keep their order (rvec, uidx, urep and
            # dE/drvec untouched); the per-node energies go back to the caller's numbering.  A pure relabelling.
            i32 = jnp.int32
            ee = jnp.arange(e_pad, dtype=i32)
            a = jnp.arange(n_pad, dtype=i32)
            r = receivers.astype(i32)
            ok = (ee < e_real) & (r >= 0) & (r < n_pad)
            first = jax.ops.segment_min(jnp.where(ok, ee, e_pad), jnp.where(ok, r, 0), num_segments=n_pad)
            first = jnp.clip(first, 0, (1 << 29) - 1)                    # rows without a real edge: last in their class
            cls = (a >= n_local).astype(i32) + (a >= n_real).astype(i32)
            order = jnp.argsort(cls * (1 << 29) + first, stable=True).astype(i32)      # new row p = old row order[p]
            inv = jnp.zeros((n_pad,), i32).at[order].set(a, unique_indices=True)        # old row -> new row
            species = species[order]
            receivers = inv[r]
            senders = inv[senders.astype(i32)]
        n_node = jnp.stack([n_real, n_pad - n_real]).astype(jnp.int32)
        n_edge = jnp.stack([e_real, e_pad - e_real]).astype(jnp.int32)
        node_mask = jnp.arange(n_pad) < n_real
        local_mask = jnp.arange(n_pad) < n_local
        cell = jnp.broadcast_to(jnp.eye(3, dtype=rvec.dtype), (2, 3, 3))
        cut = jnp.array([cutoff, 0.0], dtype=rvec.dtype)
        pos0 = jnp.zeros((n_pad, 3), rvec.dtype)

        def etot(rv):
            g = jraph.GraphsTuple(
                nodes={'species': species, 'positions': pos0}, edges={'Sij': -rv},
                senders=senders, receivers=receivers, n_node=n_node, n_edge=n_edge,
                globals={'cell': cell, 'cutoff': cut, 'volume': jnp.ones((2,), rv.dtype)})
            # edge_real: edges e_real.. are padding (BAM_EDGE_TP=csr leaves them out of its receiver segments)
            with R.half_edge(uidx, urep) if u_pad is not None else contextlib.nullcontext(), R.edge_real(e_real):
                if k_pad is None:
                    ne = model.node_energies(pos0, cell, cut, g)['node_energies'].reshape(-1)
                else:
                    with R.node_limit(k_pad):
                        ne = model.node_energies(pos0, cell, cut, g)['node_energies'].reshape(-1)
            ne = jnp.where(node_mask, ne, 0.0)
            return jnp.sum(jnp.where(local_mask, ne, 0.0)), ne
        (e, ne), g = jax.value_and_grad(etot, has_aux=True)(rvec)
        if inv is not None:
            ne = ne[inv]
        # outputs in the model dtype (with x64 on at export, Python-float constants can promote sums to float64)
        return e.astype(rvec.dtype), ne.astype(rvec.dtype), g.astype(rvec.dtype)
    return fn


class CueRecorder:
    """Records every cuequivariance-ops compile_uniform_1d_ctypes call of this process (arguments and returned
    handle), so a C++ process can recompile the same kernels in the same order and get the same handles that the
    exported HLO refers to (backend_config `handle`).  Text format, one call per block:
        call <handle> <n_args> <name>
        s <int>                (scalar int64 argument)
        a <len> <v0> <v1> ...  (int64 array argument followed by its length argument)"""

    def __init__(self):
        import ctypes
        import cuequivariance_ops_jax._uniform_1d as u
        self.lib = u.library
        self.orig = self.lib.compile_uniform_1d_ctypes
        self.calls = []
        rec = self

        def wrapped(*a):
            h = rec.orig(*a)
            items = []
            k = 1
            while k < len(a):
                x = a[k]
                if isinstance(x, ctypes._Pointer) or hasattr(x, 'contents'):
                    n = int(a[k + 1])
                    arr = np.ctypeslib.as_array(x, shape=(n,)).astype(np.int64).tolist() if n else []
                    items.append(('a', n, arr)); k += 2
                else:
                    items.append(('s', int(x))); k += 1
            rec.calls.append((int(h), len(a), a[0].decode() if isinstance(a[0], bytes) else str(a[0]), items))
            return h
        wrapped.argtypes = self.orig.argtypes
        wrapped.restype = self.orig.restype
        u.library.compile_uniform_1d_ctypes = wrapped

    def write(self, path):
        with open(path, 'w') as fh:
            for h, nargs, name, items in self.calls:
                fh.write(f"call {h} {nargs} {name}\n")
                for it in items:
                    if it[0] == 's':
                        fh.write(f"s {it[1]}\n")
                    else:
                        fh.write("a " + str(it[1]) + ("" if not it[2] else " " + " ".join(str(v) for v in it[2])) + "\n")


def export(args):
    import jax
    import jax.numpy as jnp
    recorder = CueRecorder() if args.backend == 'cue' else None
    cfg, model, zs, e0 = build(args.config, args.ckpt, args.backend, args.dtype,
                               core_exclusion=not args.no_core_exclusion)
    fdt = jnp.dtype(args.dtype)
    cutoff = float(cfg.get('cutoff', 5.0))
    _require_csr_exportable(model)               # BAM_EDGE_TP=csr: say why it cannot be exported, before any tracing
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = {'config': str(args.config), 'ckpt': str(args.ckpt), 'backend': args.backend, 'dtype': args.dtype,
            'matmul_precision': args.matmul_precision,
            'cutoff': cutoff, 'n_layers': int(cfg.get('n_layers', 5)), 'atomic_numbers': zs, 'e0': e0,
            'signature': 'species,receivers,senders,rvec,n_real,e_real,n_local -> e_local,e_atom,dE_local_drvec',
            'buckets': []}
    fns = {}
    for bk in parse_buckets(args.buckets):                       # n_pad:e_pad[:k_pad[:u_pad]]  (k_pad 0 = none)
        n_pad, e_pad = bk[0], bk[1]
        k_pad = (bk[2] or None) if len(bk) > 2 else None
        # u_pad: shared radial weights. Two more inputs, uidx (e_pad,) = row of every edge and urep (u_pad,) = one edge of every
        # row: the edges i <- j and j <- i of one species have the same radial input and share a row (the MD side pairs them)
        u_pad = (bk[3] or None) if len(bk) > 3 else None
        fn = jax.jit(make_fn(model, cutoff, n_pad, e_pad, k_pad=k_pad, u_pad=u_pad))
        sds = (jax.ShapeDtypeStruct((n_pad,), jnp.int32), jax.ShapeDtypeStruct((e_pad,), jnp.int32),
               jax.ShapeDtypeStruct((e_pad,), jnp.int32), jax.ShapeDtypeStruct((e_pad, 3), fdt),
               jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32),
               jax.ShapeDtypeStruct((), jnp.int32))
        if u_pad:
            sds = sds + (jax.ShapeDtypeStruct((e_pad,), jnp.int32), jax.ShapeDtypeStruct((u_pad,), jnp.int32))
        # cue kernels are custom calls without a cross-version compatibility guarantee: allow them explicitly
        # (the artifact then only runs with the same cuequivariance-ops build; recorded in the metadata)
        b0 = _segment_builds()
        with jax.default_matmul_precision(args.matmul_precision):   # float32: no TF32 unless asked
            lowered_txt = fn.lower(*sds).as_text()
        _check_segment_builds(f'bucket {n_pad}:{e_pad}', b0, 1)
        cc_targets = sorted({l.split('custom_call @')[1].split('(')[0] for l in lowered_txt.splitlines()
                             if 'custom_call @' in l})
        checks = [jax.export.DisabledSafetyCheck.custom_call(t) for t in cc_targets]
        with jax.default_matmul_precision(args.matmul_precision):
            exp = jax.export.export(fn, platforms=['cuda'], disabled_checks=checks)(*sds)
        stem = f'racev2_N{n_pad}_E{e_pad}' + (f'_K{k_pad}' if k_pad else '') + (f'_U{u_pad}' if u_pad else '')
        (out / f'{stem}.mlirbc').write_bytes(exp.mlir_module_serialized)        # StableHLO bytecode for PJRT
        entry = {'n_pad': n_pad, 'e_pad': e_pad, 'k_pad': k_pad or n_pad, 'u_pad': u_pad or 0, 'file': f'{stem}.mlirbc'}
        try:                                                                    # needs the flatbuffers package
            (out / f'{stem}.jaxexport').write_bytes(exp.serialize())
            entry['jaxexport'] = f'{stem}.jaxexport'
        except ImportError as ex:
            print('  (no .jaxexport:', ex, ')')
        meta['buckets'].append(entry)
        txt = exp.mlir_module()
        n_cc = txt.count('custom_call')
        print(f'exported {stem}: {len(exp.mlir_module_serialized) / 1e6:.1f} MB, custom_call ops {n_cc}', flush=True)
        if cc_targets:
            print('  custom_call targets:', cc_targets)
            meta['buckets'][-1]['custom_calls'] = cc_targets
            meta['custom_call_note'] = 'cuequivariance-ops custom calls: run only with the same cue ops build'
        fns[(n_pad, e_pad)] = exp
    staged = []
    for b in parse_buckets(args.staged_buckets or []):          # n_pad:e_pad[:k_pad]  (k_pad: owned-row bucket)
        n_pad, e_pad = b[0], b[1]
        k_pad = b[2] if len(b) > 2 else None
        staged.append(export_staged(model, cutoff, n_pad, e_pad, fdt, out, args.matmul_precision,
                                    residuals=args.staged_residuals, k_pad=k_pad))
    if staged:
        meta['staged'] = {'dims': staged[0]['dims'], 'dim_a': staged[0]['dim_a'], 'cheb': staged[0]['cheb'],
                          'buckets': [{k: b[k] for k in ('n_pad', 'e_pad', 'k_pad', 'stem')} for b in staged]}
        if any(b['custom_calls'] for b in staged):
            meta['custom_call_note'] = 'cuequivariance-ops custom calls: run only with the same cue ops build'
    if recorder is not None:
        recorder.write(out / 'cue_kernels.txt')
        import cuequivariance_ops_jax, cuequivariance_ops
        meta['cue_kernels'] = 'cue_kernels.txt'
        meta['cue_lib'] = os.path.join(os.path.dirname(cuequivariance_ops_jax.__file__), 'lib', 'libcue_ops_jax.so')
        meta['cue_dep'] = os.path.join(os.path.dirname(cuequivariance_ops.__file__), 'lib', 'libcue_ops.so')
        print(f"recorded {len(recorder.calls)} cue kernel compilations (handles {[c[0] for c in recorder.calls]})")
    if os.environ.get('BAM_INDEXED_LINEAR', 'gather') in ('present', 'tiles'):      # tiles (impl_jax4 91): the same bound
        # species-indexed linears use the weights of the species present only: right for at most this many species
        meta['max_species'] = int(os.environ['BAM_INDEXED_MAX_PRESENT'])
    if os.environ.get('BAM_HALO_FFI', '0') == '1':      # halo exchange inside the program (models.race._halo_ffi)
        meta['halo_ffi'] = 1
    from race_v2.models import race as R
    if R._edge_tp_method() == 'csr':
        # BAM_EDGE_TP=csr: the custom edge kernels are FFI custom calls of these libraries (copied next to the exports);
        # the C++ runtime must dlopen them and register every target before compiling
        import shutil
        from race_v2.kernels.edge_tp import jax_op as ETPJ
        libs = []
        for key, (_lib, spec, so) in sorted(ETPJ._LIBS.items()):
            shutil.copy2(so, out / os.path.basename(so))
            libs.append({'key': list(key), 'file': os.path.basename(so), 'hash': spec['hash'],
                         'gen_version': spec.get('gen_version'), 'descriptor_digest': spec.get('descriptor_digest'),
                         'targets': sorted(t for v in spec['targets'].values() for tg in v.values() for t in tg.values())})
        # impl_jax4 91: the node-product kernel libraries (race_v2.kernels.node_tp, BAM_NODE_PROD=ffi) go the same way:
        # one more edge_tp_lib line each (the runtime dlopens the file and registers every target it lists)
        import sys as _sys
        _ntp = _sys.modules.get('race_v2.kernels.node_tp')
        for key, spec, so in (_ntp.export_libs() if _ntp is not None else []):
            shutil.copy2(so, out / os.path.basename(so))
            libs.append({'key': list(key), 'file': os.path.basename(so), 'hash': spec['hash'],
                         'gen_version': spec.get('gen_version'), 'descriptor_digest': None,
                         'targets': sorted(t for v in spec['targets'].values() for t in v.values())})
        from race_v2.kernels.edge_tp import u_bwd as _u_bwd
        from race_v2.kernels.edge_tp import u_bwd_for as _u_bwd_for
        for _b in meta['buckets']:                    # impl_jax4 91: the J2 backward of every bucket ('auto' resolved)
            if _b.get('u_pad'):
                _b['u_bwd'] = _u_bwd_for(_b['u_pad'], _b['e_pad'])
        meta['edge_tp'] = {'method': 'csr', 'libs': libs, 'u_bwd': _u_bwd(),            # impl_jax2 86: informational
                           'node_split': os.environ.get('BAM_NODE_SPLIT', '1'),
                           'node_path': R.node_path_info(),                             # impl_jax4 91: informational
                           'node_order': node_order()}                                  # impl_jax5 93: informational
    else:
        import sys as _sys
        _ntp = _sys.modules.get('race_v2.kernels.node_tp')
        if _ntp is not None and _ntp.export_libs():
            raise RuntimeError('BAM_NODE_PROD=ffi (node_tp kernels) is exported with BAM_EDGE_TP=csr only: the runtime '
                               'loads kernel libraries through the edge_tp metadata; set BAM_NODE_PROD=cue or BAM_EDGE_TP=csr')
    json.dump(meta, open(out / 'racev2_lammps_meta.json', 'w'), indent=1)
    # plain-text copy for the C++ runtime (no JSON parser there)
    with open(out / 'racev2_lammps_meta.txt', 'w') as fh:
        fh.write(f"cutoff {cutoff!r}\nn_layers {meta['n_layers']}\nsignature 7\ndtype {args.dtype}\n")
        fh.write('atomic_numbers ' + ' '.join(str(z) for z in zs) + '\n')
        fh.write('e0 ' + ' '.join(repr(float(x)) for x in e0) + '\n')
        for b in meta['buckets']:
            fh.write(f"bucket {b['n_pad']} {b['e_pad']} {b['file']} {b.get('k_pad', b['n_pad'])} {b.get('u_pad', 0)}\n")
        if 'cue_kernels' in meta:
            fh.write(f"cue_kernels {meta['cue_kernels']}\ncue_lib {meta['cue_lib']}\ncue_dep {meta['cue_dep']}\n")
        if meta.get('halo_ffi'):
            fh.write('halo_ffi 1\n')
        if meta.get('max_species'):
            fh.write(f"max_species {meta['max_species']}\n")
        if meta.get('edge_tp'):
            fh.write("edge_tp csr\n")
            for lb in meta['edge_tp']['libs']:
                fh.write(f"edge_tp_lib {lb['file']} " + " ".join(lb['targets']) + "\n")
        if 'staged' in meta:
            st = meta['staged']
            fh.write('staged_dims ' + ' '.join(str(d) for d in st['dims']) + '\n')
            fh.write(f"staged_dim_a {st['dim_a']}\nstaged_cheb {int(st['cheb'])}\n")
            fh.write(f"staged_signature {3 if meta.get('edge_tp') else 2}\n")   # 3: + perm, seg_start, seg_cnt (csr)
            rc = staged[0]['res_counts']
            if rc:
                assert all(b['res_counts'] == rc for b in staged), 'residual counts differ between buckets'
                fh.write('staged_res_counts ' + ' '.join(str(c) for c in rc) + '\n')
            for b in st['buckets']:
                fh.write(f"staged_bucket {b['n_pad']} {b['e_pad']} {b['stem']} {b['k_pad']}\n")
    # serialized xla::CompileOptionsProto for PJRT_Client_Compile (defaults: 1 replica, 1 partition)
    from jax._src.lib import xla_client
    (out / 'compile_options.pb').write_bytes(xla_client.CompileOptions().SerializeAsString())
    print('written', out / 'racev2_lammps_meta.json', out / 'racev2_lammps_meta.txt', out / 'compile_options.pb')
    if args.cases:
        write_cases(args, meta, fns, zs)
    if args.check:
        check(args, cfg, model, zs, e0, meta, fns)


def graph_inputs(atoms, zs, cutoff, n_pad, e_pad):
    from ase.neighborlist import neighbor_list
    idx = {z: i for i, z in enumerate(sorted(zs))}
    i, j, D = neighbor_list('ijD', atoms, cutoff)        # D = x_j(image) - x_i
    n, e = len(atoms), len(i)
    if n >= n_pad or e > e_pad:
        return None
    species = np.zeros(n_pad, np.int32); species[:n] = [idx[int(z)] for z in atoms.numbers]
    rec = np.full(e_pad, n, np.int32); snd = np.full(e_pad, n, np.int32); rv = np.zeros((e_pad, 3))
    rec[:e], snd[:e], rv[:e] = i, j, D
    return species, rec, snd, rv, np.int32(n), np.int32(e), np.int32(n)


def write_cases(args, meta, fns, zs):
    """Binary test cases for the C++ runtime: int32 n_pad e_pad n e n_local, int32 species[n_pad], receivers[e_pad],
    senders[e_pad], float64 rvec[e_pad*3], then the expected outputs of the exported function: float64 e_total,
    e_atom[n_pad], dE_drvec[e_pad*3]."""
    import ase.io
    import jax.numpy as jnp
    out = Path(args.out)
    frames = ase.io.read(args.cases, index=':3')
    for k, a in enumerate(frames):
        key = next(((n, e) for (n, e) in sorted(fns) if len(a) < n), None)
        ins = graph_inputs(a, zs, meta['cutoff'], *key)
        e, ne, g = fns[key].call(*[jnp.asarray(x, jnp.dtype(meta['dtype'])) if np.asarray(x).dtype == np.float64
                                    else jnp.asarray(x) for x in ins])
        with open(out / f'case_{k}.bin', 'wb') as fh:
            np.array([key[0], key[1], int(ins[4]), int(ins[5]), int(ins[6])], np.int32).tofile(fh)
            for x in ins[:3]:
                np.asarray(x, np.int32).tofile(fh)
            np.asarray(ins[3], np.float64).tofile(fh)
            np.array([float(e)], np.float64).tofile(fh)
            np.asarray(ne, np.float64).tofile(fh); np.asarray(g, np.float64).tofile(fh)
        print('written', out / f'case_{k}.bin', 'atoms', len(a), 'edges', int(ins[5]), 'E', float(e))


def check(args, cfg, model, zs, e0, meta, fns):
    import ase.io
    import jax
    import jax.numpy as jnp
    from race_v2.data.xyz_graphs import preprocess_graph, atomic_numbers_to_indices
    from race_v2.training import train as T
    from race_v2.data.loaders import default_collate_fn
    cutoff = meta['cutoff']
    frames = ase.io.read(args.check, index=':%d' % args.n_check)
    worst = {'E': 0.0, 'F': 0.0, 'S': 0.0}
    for a in frames:
        a.pbc = True if a.cell.rank == 3 else a.pbc
        key = next(((n, e) for (n, e) in sorted(fns) if len(a) < n), None)
        ins = graph_inputs(a, zs, cutoff, *key) if key else None
        if ins is None:
            print('frame does not fit any bucket', len(a)); continue
        e, ne, g = fns[key].call(*[jnp.asarray(x, jnp.dtype(meta['dtype'])) if np.asarray(x).dtype == np.float64
                                    else jnp.asarray(x) for x in ins])
        n, ne_ = int(ins[4]), int(ins[5])
        rec, snd, rv, g = ins[1][:ne_], ins[2][:ne_], ins[3][:ne_], np.asarray(g)[:ne_]
        F = np.zeros((n, 3)); np.add.at(F, rec, g); np.add.at(F, snd, -g)
        W = -(rv[:, :, None] * g[:, None, :]).sum(0)
        stress = W / a.get_volume() * -1.0          # ASE stress = (1/V) dE/d(strain) = -W / V
        # reference: the normal model call (training graph path)
        gr = preprocess_graph(a, atomic_numbers_to_indices(zs), e0, cutoff, targets=False)
        if meta['dtype'] == 'float64':
            gr = T._cast_graphs([gr], np.float64)[0]
        b = default_collate_fn([gr], batch_size=1, node_bucket_size=64, edge_bucket_size=1024)
        r = model(jax.tree.map(jnp.asarray, b))
        Er, Fr, Sr = float(np.asarray(r['energy'])[0]), np.asarray(r['forces'])[:n], np.asarray(r['stress'])[0]
        S6 = stress[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        worst['E'] = max(worst['E'], abs(float(e) - Er)); worst['F'] = max(worst['F'], np.abs(F - Fr).max())
        worst['S'] = max(worst['S'], np.abs(S6 - Sr).max())
    print(f"check on {len(frames)} frames of {args.check}: max |dE| {worst['E']:.2e} eV, max |dF| {worst['F']:.2e} eV/A, "
          f"max |dS| {worst['S']:.2e} eV/A^3", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('config'); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--backend', choices=['e3nn', 'cue'], default='e3nn')
    ap.add_argument('--dtype', choices=['float64', 'float32'], default='float64')
    ap.add_argument('--matmul-precision', default='highest', help='jax default_matmul_precision at export (float32)')
    ap.add_argument('--buckets', nargs='+', default=['128:4096', '256:8192', '512:16384', '1024:32768'])
    ap.add_argument('--check', default=None); ap.add_argument('--n-check', type=int, default=5)
    ap.add_argument('--cases', default=None, help='extxyz: write case_<k>.bin test cases (3 frames) for the C++ runtime')
    ap.add_argument('--staged-buckets', nargs='*', default=None,
                    help='n_pad:e_pad[:k_pad] buckets of the per-layer (halo exchange) functions for multi-rank LAMMPS; '
                         'k_pad = owned-row bucket (node-wise work on k_pad rows only, needs n_local <= k_pad)')
    ap.add_argument('--no-core-exclusion', action='store_true',
                    help='export without the core exclusion (default: on, as the ASE calculators)')
    ap.add_argument('--staged-residuals', action='store_true',
                    help='also export forward-with-residuals / backward-from-residuals layer functions (no recompute '
                         'in the backward pass; more device memory)')
    export(ap.parse_args())



# ----------------------------------------------------------------------------- BAM_EDGE_TP=csr segment builds
def _segment_builds():
    """trace-time count of receiver-segment builds (race_v2.kernels.edge_tp.STATS); None when csr is not selected"""
    from race_v2.models import race as R
    if R._edge_tp_method() != 'csr':
        return None
    from race_v2.kernels.edge_tp import STATS
    return STATS['segment_builds']


def _check_segment_builds(name, before, expected):
    """M5 guard at export: with csr every traced program builds the receiver segments exactly `expected` times (the
    whole-model function and the staged prelude once, the other staged functions never: they take the prelude's);
    a silent rebuild (segments not reaching a layer) fails the export instead of costing a sort per layer.  (A model the
    csr kernels cannot serve at all -- edge chunks, no cue layer -- is refused before tracing: _require_csr_exportable.)"""
    now = _segment_builds()
    if before is None or now is None:      # cue: nothing to check
        return
    delta = now - before
    if delta != expected:
        what = ('the segments of the prelude do not reach every layer' if delta > expected else
                'the csr kernel is not used by this program')
        raise RuntimeError(f'BAM_EDGE_TP=csr: {name} built the receiver segments {delta} times while tracing '
                           f'(expected {expected}); {what}')


def _require_csr_exportable(model):
    """BAM_EDGE_TP=csr export of a model the csr kernels cannot serve (BAM_EDGE_CHUNKS > 1, or no layer with the cue
    tensor-product backend): RuntimeError with the reason (models.race.edge_tp_csr_blocker) before anything is traced.
    Nothing to check with cue."""
    from race_v2.models import race as R
    if R._edge_tp_method() != 'csr':
        return
    reason = R.edge_tp_csr_blocker(model)
    if reason is not None:
        raise RuntimeError(f'BAM_EDGE_TP=csr cannot be exported for this model: {reason}.  Unset BAM_EDGE_TP (cue, the '
                           'default) or remove the cause.')


# ----------------------------------------------------------------------------- staged (per-layer halo exchange)
def _graph(species, receivers, senders, rvec, n_real, e_real, n_pad, e_pad, cutoff):
    import jax.numpy as jnp
    import jraph
    n_node = jnp.stack([n_real, n_pad - n_real]).astype(jnp.int32)
    n_edge = jnp.stack([e_real, e_pad - e_real]).astype(jnp.int32)
    cell = jnp.broadcast_to(jnp.eye(3, dtype=rvec.dtype), (2, 3, 3))
    cut = jnp.array([cutoff, 0.0], dtype=rvec.dtype)
    pos0 = jnp.zeros((n_pad, 3), rvec.dtype)
    g = jraph.GraphsTuple(nodes={'species': species, 'positions': pos0}, edges={'Sij': -rvec}, senders=senders,
                          receivers=receivers, n_node=n_node, n_edge=n_edge,
                          globals={'cell': cell, 'cutoff': cut, 'volume': jnp.ones((2,), rvec.dtype)})
    return g, pos0, cell, cut


def stage_irreps(model, cutoff):
    """Irreps of the dense node arrays exchanged between stages: [h0, h1, ..., hL], A (traced on a tiny graph with
    jax.eval_shape: the irreps are static, no kernel runs -- so also with BAM_EDGE_TP=csr and on a CPU-only host)."""
    import jax
    import jax.numpy as jnp
    import numpy as np_
    from race_v2.models.race import _dense
    n_pad, e_pad = 4, 8
    sp = jnp.zeros((n_pad,), jnp.int32)
    rec = jnp.array([0, 1, 0, 2, 3, 3, 3, 3], jnp.int32); snd = jnp.array([1, 0, 2, 0, 3, 3, 3, 3], jnp.int32)
    dt = jnp.asarray(model.scale[...]).dtype
    rv = jnp.asarray(np_.array([[1.5, 0, 0], [-1.5, 0, 0], [0, 1.6, 0], [0, -1.6, 0]] + [[0, 0, 0]] * 4), dt)
    box = {}

    def probe(sp, rec, snd, rv):
        g, pos0, cell, cut = _graph(sp, rec, snd, rv, jnp.int32(3), jnp.int32(4), n_pad, e_pad, cutoff)
        ctx = model._prelude(pos0, cell, cut, g)
        hs = [_dense(ctx['features']).irreps]
        f = ctx['features']; hist = []
        for i in range(len(model.layers)):
            hist.append(f)
            pf = hist[i - 1] if (model.residual == "chebyshev" and i >= 2) else None
            f, _ = model._layer_step(ctx, i, f, pf)
            hs.append(_dense(f).irreps)
        box['hs'] = hs
        box['ia'] = _dense(ctx['atomic_basis']).irreps if ctx['atomic_basis'] is not None else None
        return jnp.zeros((), dt)
    jax.eval_shape(probe, sp, rec, snd, rv)
    return box['hs'], box['ia']


def make_stage_fns(model, cutoff, n_pad, e_pad, k_pad=None):
    """Per-layer functions for the halo-exchange LAMMPS mode (nodes 0..n_local-1 owned, then ghosts, then padding;
    edges only for owned receivers).  Dense float arrays between stages:
      prelude(sp, rec, snd, rv, n_real, e_real, n_local) -> (h0[N, d0], A[N, dA], e_pre)       e_pre includes shift
      layer_i(h_prev, h_pp, A, sp, rec, snd, rv, n_real, e_real, n_local) -> (h_new[N, d_{i+1}], e_i)
      layer_i_vjp(..., ct_h_new[, ct_add, ct_A_acc, ct_rv_acc]) -> (ct_h_prev [+ ct_add], ct_h_pp, ct_A [+ acc],
                  ct_rv [+ acc])                                                  (cotangent 1 for e_i)
      prelude_vjp(sp, rec, snd, rv, n_real, e_real, n_local, ct_A[, ct_rv_acc]) -> ct_rv [+ acc]   (1 for e_pre)
    The exported (C++) versions take the optional accumulator arguments.
    e_* are sums over the owned nodes of scale * stratum.  h_pp is the layer i-2 array (Chebyshev), a (N, 1)
    dummy when unused.
    BAM_EDGE_TP=csr (staged signature 3): the receiver segments of the edge list are built ONCE, by the prelude, which
    returns them as three more outputs (perm i32[e_pad], seg_start i32[n_pad], seg_cnt i32[n_pad]); every other function
    takes them as three more inputs right after n_local (graph inputs, then the segments, then the rest).  The kernels
    check them on the device against the receivers input of the same call (receivers[perm[i]] == row, contiguous
    segments, real edges only; EDGE_TP_API.md), so segments of another or an older edge list stop the kernel
    ('racev2 edge_tp guard', cudaErrorAssert) instead of writing out of range.  (Stage 1 had a fourth array seg_row =
    arange(n_pad); it was dropped in stage 1b: segment s is output row s.)"""
    import jax
    import jax.numpy as jnp
    import e3nn_jax as e3nn
    from race_v2.models.race import _dense
    from race_v2.models import race as R
    _require_csr_exportable(model)
    hs, ia = stage_irreps(model, cutoff)
    L = len(model.layers)
    cheb = model.residual == "chebyshev"
    if model.residual not in ("chebyshev", "none") or model.strata_resum or model.bond_order is not None:
        raise NotImplementedError("staged export supports residual chebyshev/none without strata_resum / bond_order")
    csr = R._edge_tp_method() == "csr"
    n_seg_args = 3 if csr else 0                 # perm, seg_start, seg_cnt

    def local_sum(x, n_local):
        return jnp.sum(jnp.where(jnp.arange(n_pad) < n_local, x, 0.0))

    def seg_ctx(rec, e_real, seg):
        """the prelude's segments as the edge_segments(...) context of a stage function (csr), else no context"""
        if not csr:
            return R.edge_segments(None)
        from race_v2.kernels import edge_tp as ETP
        assert len(seg) == 3, len(seg)
        er = jnp.clip(jnp.asarray(e_real, jnp.int32), 0, e_pad).reshape((1,))
        return R.edge_segments(ETP.Segments(*seg, e_real=er, receivers=rec))

    def check_csr():
        if (R._edge_tp_method() == "csr") != csr:
            raise RuntimeError("BAM_EDGE_TP changed between make_stage_fns and tracing")

    def prelude(sp, rec, snd, rv, n_real, e_real, n_local):
        check_csr()
        g, pos0, cell, cut = _graph(sp, rec, snd, rv, n_real, e_real, n_pad, e_pad, cutoff)
        with R.edge_real(e_real):
            ctx = model._prelude(pos0, cell, cut, g)
        pre = sum(ctx['outputs']) if ctx['outputs'] else jnp.zeros((n_pad,), rv.dtype)
        e_node = pre * model.scale[...] + model.shift[...]
        a = _dense(ctx['atomic_basis']).array if ctx['atomic_basis'] is not None else jnp.zeros((n_pad, 1), rv.dtype)
        out = (_dense(ctx['features']).array.astype(rv.dtype), a.astype(rv.dtype), local_sum(e_node.reshape(-1), n_local))
        if csr:
            sg = ctx['edge_segs']
            assert sg is not None, "BAM_EDGE_TP=csr but the prelude built no segments"
            out = out + (sg.perm, sg.start, sg.cnt)
        return out

    def layer(i):
        def f(h_prev, h_pp, a, sp, rec, snd, rv, n_real, e_real, n_local, *seg):
            check_csr()
            g, pos0, cell, cut = _graph(sp, rec, snd, rv, n_real, e_real, n_pad, e_pad, cutoff)
            ab = e3nn.IrrepsArray(ia, a) if ia is not None else None
            with R.edge_real(e_real), seg_ctx(rec, e_real, seg):
                ctx = model._prelude(pos0, cell, cut, g, atomic_basis=ab, with_pre_strata=False)
                feats = e3nn.IrrepsArray(hs[i], h_prev)
                pf = e3nn.IrrepsArray(hs[i - 1], h_pp) if (cheb and i >= 2) else None   # input of layer i-1
                if k_pad is None:
                    out, stratum = model._layer_step(ctx, i, feats, pf)
                    return _dense(out).array.astype(rv.dtype), local_sum(stratum.reshape(-1) * model.scale[...], n_local)
                # owned rows only (n_local <= k_pad): node-wise work on k_pad rows, output padded back to n_pad rows
                # (the ghost rows are filled by forward communication)
                with R.node_limit(k_pad):
                    out, stratum = model._layer_step(ctx, i, feats, pf)
            h = _dense(out).array.astype(rv.dtype)
            h = jnp.zeros((n_pad, h.shape[1]), h.dtype).at[:k_pad].set(h)
            e = jnp.sum(jnp.where(jnp.arange(k_pad) < n_local, stratum.reshape(-1) * model.scale[...], 0.0))
            return h, e
        return f

    def layer_vjp(i):
        f = layer(i)

        def fv(h_prev, h_pp, a, sp, rec, snd, rv, n_real, e_real, n_local, *rest):
            seg, rest = rest[:n_seg_args], rest[n_seg_args:]
            ct_h = rest[0]
            ct_add, ct_a_acc, ct_rv_acc = (tuple(rest[1:4]) + (None,) * 3)[:3]
            (h_new, e), pull = jax.vjp(lambda hp, hpp, aa, r: f(hp, hpp, aa, sp, rec, snd, r, n_real, e_real, n_local,
                                                                *seg), h_prev, h_pp, a, rv)
            c_hp, c_hpp, c_a, c_rv = pull((ct_h, jnp.ones_like(e)))
            if ct_add is None:
                return c_hp, c_hpp, c_a, c_rv
            # device-side accumulation (C++ runtime): ct_add = Chebyshev cotangent of h_prev from layer i+1
            return c_hp + ct_add, c_hpp, c_a + ct_a_acc, c_rv + ct_rv_acc
        return fv

    def layer_res(i):
        """Saved-residual variant (2026-11-06): the forward returns the VJP residuals of the layer as extra outputs, the
        backward consumes them, so the backward pass does not recompute the layer.  The residual pytree structure is
        recorded while the forward is traced (holder['treedef']), so the forward must be traced first."""
        f = layer(i)
        holder = {}

        def fwd(h_prev, h_pp, a, sp, rec, snd, rv, n_real, e_real, n_local, *seg):
            (h_new, e), pull = jax.vjp(lambda hp, hpp, aa, r: f(hp, hpp, aa, sp, rec, snd, r, n_real, e_real, n_local,
                                                                *seg), h_prev, h_pp, a, rv)
            leaves, treedef = jax.tree.flatten(pull)
            holder['treedef'], holder['e_dtype'], holder['n_res'] = treedef, e.dtype, len(leaves)
            return (h_new, e) + tuple(leaves)

        def bwd(*args):
            *res, ct_h, ct_add, ct_a_acc, ct_rv_acc = args
            pull = jax.tree.unflatten(holder['treedef'], list(res))
            c_hp, c_hpp, c_a, c_rv = pull((ct_h, jnp.ones((), holder['e_dtype'])))
            return c_hp + ct_add, c_hpp, c_a + ct_a_acc, c_rv + ct_rv_acc
        return fwd, bwd, holder

    def prelude_vjp(sp, rec, snd, rv, n_real, e_real, n_local, *rest):
        seg, rest = rest[:n_seg_args], rest[n_seg_args:]
        ct_a = rest[0]
        ct_rv_acc = rest[1] if len(rest) > 1 else None
        with seg_ctx(rec, e_real, seg):       # csr: the prelude's segments, not built again
            (h0, a, e), pull = jax.vjp(lambda r: prelude(sp, rec, snd, r, n_real, e_real, n_local)[:3], rv)
        g = pull((jnp.zeros_like(h0), ct_a, jnp.ones_like(e)))[0]
        return g if ct_rv_acc is None else g + ct_rv_acc

    return {'prelude': prelude, 'prelude_vjp': prelude_vjp, 'layers': [layer(i) for i in range(L)],
            'layers_vjp': [layer_vjp(i) for i in range(L)], 'layers_res': [layer_res(i) for i in range(L)],
            'dims': [ir.dim for ir in hs],
            'dim_a': (ia.dim if ia is not None else 1), 'cheb': cheb, 'n_layers': L, 'csr': csr}


def staged_energy_forces(fns, species, receivers, senders, rvec, n_real, e_real, n_local, ghost_owner,
                         residuals=False):
    """Reference orchestration of the staged functions as LAMMPS does it with halo exchange on one rank:
    ghost node k (n_local <= k < n_real) is a copy of owned node ghost_owner[k - n_local].  Returns
    (e_local, dE/drvec[e_pad, 3]).  Forward: after every stage the ghost rows of h are overwritten by their owners;
    backward: ghost-row cotangents are added to the owners (reverse communication)."""
    import jax.numpy as jnp
    import numpy as np_
    own = np_.asarray(ghost_owner)
    gidx = np_.arange(n_local, n_real)

    def fwd_comm(h):
        h = np_.array(h)
        h[gidx] = h[own]
        return jnp.asarray(h)

    def rev_comm(ct):
        ct = np_.array(ct)
        np_.add.at(ct, own, ct[gidx])
        ct[gidx] = 0.0
        return jnp.asarray(ct)

    args = (species, receivers, senders, rvec, n_real, e_real, n_local)
    pre = fns['prelude'](*args)
    h0, a, e = pre[:3]
    if fns.get('csr'):
        args = args + tuple(pre[3:6])        # staged signature 3: the prelude's receiver segments go to every stage
    hs = [fwd_comm(h0)]
    L = fns['n_layers']
    dummy = jnp.zeros((species.shape[0], 1), rvec.dtype)
    res = [None] * L
    for i in range(L):
        hpp = hs[i - 1] if (fns['cheb'] and i >= 2) else dummy
        if residuals:
            out = fns['layers_res'][i][0](hs[i], hpp, a, *args)
            h, ei, res[i] = out[0], out[1], out[2:]
        else:
            h, ei = fns['layers'][i](hs[i], hpp, a, *args)
        e = e + ei
        hs.append(fwd_comm(h))
    ct_h = [jnp.zeros_like(x) for x in hs]
    ct_a = jnp.zeros_like(a)
    ct_rv = jnp.zeros_like(rvec)
    for i in reversed(range(L)):
        hpp = hs[i - 1] if (fns['cheb'] and i >= 2) else dummy
        if residuals:
            z_add = jnp.zeros_like(hs[i])
            c_hp, c_hpp, c_a, c_rv = fns['layers_res'][i][1](*res[i], ct_h[i + 1], z_add, jnp.zeros_like(a),
                                                               jnp.zeros_like(rvec))
        else:
            c_hp, c_hpp, c_a, c_rv = fns['layers_vjp'][i](hs[i], hpp, a, *args, ct_h[i + 1])
        ct_h[i] = rev_comm(ct_h[i] + c_hp)
        if fns['cheb'] and i >= 2:
            ct_h[i - 1] = ct_h[i - 1] + c_hpp       # reverse-communicated when layer i-2 is processed
        ct_a = ct_a + c_a
        ct_rv = ct_rv + c_rv
    ct_rv = ct_rv + fns['prelude_vjp'](*args, ct_a)
    return e, ct_rv


def export_staged(model, cutoff, n_pad, e_pad, fdt, out, matmul_precision, residuals=False, k_pad=None):
    """Export the per-layer functions of one bucket: <stem>_prelude, <stem>_prelude_vjp, <stem>_layer<i>,
    <stem>_layer<i>_vjp (.mlirbc).  Argument order as in make_stage_fns; all float arrays in fdt."""
    import jax
    import jax.numpy as jnp
    fns = make_stage_fns(model, cutoff, n_pad, e_pad, k_pad=k_pad)
    dims, da, cheb, L = fns['dims'], fns['dim_a'], fns['cheb'], fns['n_layers']
    i32 = lambda *sh: jax.ShapeDtypeStruct(sh, jnp.int32)
    fl = lambda *sh: jax.ShapeDtypeStruct(sh, fdt)
    graph = (i32(n_pad), i32(e_pad), i32(e_pad), fl(e_pad, 3), i32(), i32(), i32())
    if fns['csr']:
        # BAM_EDGE_TP=csr (staged signature 3): + perm, seg_start, seg_cnt from the prelude
        graph_s = graph + (i32(e_pad), i32(n_pad), i32(n_pad))
    else:
        graph_s = graph
    a_sd = fl(n_pad, da)

    def cast(f):          # float outputs to fdt (the int32 segment outputs of the csr prelude stay int32)
        return lambda *a: jax.tree.map(lambda x: x.astype(fdt) if jnp.issubdtype(x.dtype, jnp.floating) else x, f(*a))
    rv_sd = fl(e_pad, 3)
    jobs = [('prelude', fns['prelude'], graph), ('prelude_vjp', fns['prelude_vjp'], graph_s + (a_sd, rv_sd))]
    for i in range(L):
        hpp = fl(n_pad, dims[i - 1]) if (cheb and i >= 2) else fl(n_pad, 1)
        base = (fl(n_pad, dims[i]), hpp, a_sd) + graph_s
        jobs.append((f'layer{i}', fns['layers'][i], base))
        # vjp: ..., ct_h_new, ct_add (cotangent of h_prev from the Chebyshev term of layer i+1), ct_A acc, ct_rv acc
        jobs.append((f'layer{i}_vjp', fns['layers_vjp'][i],
                     base + (fl(n_pad, dims[i + 1]), fl(n_pad, dims[i]), a_sd, rv_sd)))
    res_counts = []
    if residuals:
        # forward with residual outputs (only h_new and e cast; residuals keep their dtypes), then the backward
        for i in range(L):
            fwd, bwd, holder = fns['layers_res'][i]
            hpp = fl(n_pad, dims[i - 1]) if (cheb and i >= 2) else fl(n_pad, 1)
            base = (fl(n_pad, dims[i]), hpp, a_sd) + graph_s
            outs = jax.eval_shape(fwd, *base)                     # traces fwd -> holder['treedef']
            res_sds = tuple(jax.ShapeDtypeStruct(o.shape, o.dtype) for o in outs[2:])
            res_counts.append(len(res_sds))

            def fwd_cast(*a, _f=fwd):
                o = _f(*a)
                return (o[0].astype(fdt), o[1].astype(fdt)) + tuple(o[2:])
            jobs.append((f'layer{i}_fwdres', fwd_cast, base, False))
            jobs.append((f'layer{i}_bwdres', bwd, res_sds + (fl(n_pad, dims[i + 1]), fl(n_pad, dims[i]), a_sd, rv_sd),
                         True))
    stem = f'racev2_staged_N{n_pad}_E{e_pad}' + (f'_K{k_pad}' if k_pad else '')
    cc_all = set()
    for job in jobs:
        name, f, sds = job[:3]
        do_cast = job[3] if len(job) > 3 else True
        fj = jax.jit(cast(f) if do_cast else f, keep_unused=True)          # the C++ runtime passes every argument
        b0 = _segment_builds()
        with jax.default_matmul_precision(matmul_precision):
            txt = fj.lower(*sds).as_text()
        # csr: the prelude builds the segments once, every other stage function takes them as arguments
        _check_segment_builds(f'{stem}_{name}', b0, 1 if name == 'prelude' else 0)
        cc = sorted({l.split('custom_call @')[1].split('(')[0] for l in txt.splitlines() if 'custom_call @' in l})
        cc_all |= set(cc)
        with jax.default_matmul_precision(matmul_precision):
            exp = jax.export.export(fj, platforms=['cuda'],
                                    disabled_checks=[jax.export.DisabledSafetyCheck.custom_call(t) for t in cc])(*sds)
        (out / f'{stem}_{name}.mlirbc').write_bytes(exp.mlir_module_serialized)
    print(f'exported {stem}: {len(jobs)} stage functions, dims {dims}, dim_a {da}, chebyshev {cheb}', flush=True)
    return {'n_pad': n_pad, 'e_pad': e_pad, 'k_pad': k_pad or n_pad, 'stem': stem, 'dims': dims, 'dim_a': da,
            'cheb': cheb, 'custom_calls': sorted(cc_all), 'res_counts': res_counts}


if __name__ == '__main__':
    main()
