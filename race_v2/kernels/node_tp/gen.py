"""Kernel generator of the node products (impl_jax4 91): the channelwise product a_i (x) b_i of two node arrays with the
same irreps (every CG path l1 (x) l2 -> l3 inside the irreps; race.py _cue_node_product) as straight-line CUDA, with the
operands and the result in the layout the node linears multiply:

    a_l, b_l  [N, 2l+1, CA]   one array per degree l (what a node linear's matrix product writes: [N (2l+1), CA])
    out_l3    [N, 2l3+1, k_l3 * C]   one array per output degree; K index = path * C + channel, the k_l3 paths that end
                                     in l3 in the order of the product's output segments
    out_l3[n, k, p*C + c] = sum_{i,j} coeff_p[i, j, k] a_l1(p)[n, i, c] b_l2(p)[n, j, c]

so that the next linear is ONE matrix product [N (2l3+1), k C] @ [k C, r] per degree with no slice / concatenate /
transpose between the producer and the product (the cue polynomial writes [N, sum_p (2l3+1) C] path-major, which the
J5 node path cut into 23 pieces and concatenated again per degree, forward and backward).

Two operand modes of the same kernels (runtime arguments, no second instance):
    pair    a_l, b_l separate arrays [N, 2l+1, C]
    halves  one array z_l [N, 2l+1, 2C] per degree, a = its channels [0, C), b = its channels [C, 2C) (the bilinear update's
            two channel halves): no split copies forward, the backward writes da | db into one array [N, 2l+1, 2C]

Thread map, forward: one thread = one node x one vector of channels (float4 / double2), C / VN consecutive threads = one
node (coalesced loads and stores); no shared memory, no atomics, no index arrays (a pure per-node map).  FP32 / FP64 FMA.
Backward (node_tp-2): one thread = one node x ONE channel (scalars: the 32 operand values + 32 cotangent accumulators of a
channel fit in registers), every cotangent block read once, per coefficient t = c g_k; da_i += t b_j; db_j += t a_i.
(node_tp-1 kept float4 lanes and ran two phases -- da with b live, then db with a live --, reading the cotangent blocks
twice: 1.3 TB/s in the 91 profile against 3.4 TB/s of the forward.)
First derivatives only (the JAX op raises on a second derivative, as the edge kernels).

paths (generator input, from the cue polynomial; no cue import here): list of dict(i1, i2, i3, nz=[(i, j, k, c)]) in
output-segment order, dims = [2l+1 of every operand irrep]; i1 / i2 / i3 index the irreps."""
import hashlib
import json
import os

import numpy as np

GEN_VERSION = "node_tp-2"         # 2: backward = one thread per channel, ONE pass over the cotangent blocks
NT = 256
HERE = os.path.dirname(os.path.abspath(__file__))
ETP = os.path.join(os.path.dirname(HERE), "edge_tp")


def lit(v, dt):
    if dt == "f32":
        return repr(float(np.float32(v))) + "f"
    return repr(float(v))


def layout(dims, paths):
    """-> dict(L, D, k: paths per output irrep, j: index of every path inside its output block)"""
    L = len(dims)
    k = [0] * L
    j = []
    for p in paths:
        j.append(k[p["i3"]])
        k[p["i3"]] += 1
    if min(k) < 1:
        raise NotImplementedError(f"node_tp: an output irrep without a path ({k})")
    return dict(L=L, D=[int(d) for d in dims], k=k, j=j)


def source_hash(dims, paths, toolchain=""):
    h = hashlib.sha1()
    h.update(json.dumps({"dims": [int(d) for d in dims], "paths": paths, "NT": NT, "v": GEN_VERSION,
                         "toolchain": toolchain}, sort_keys=True).encode())
    h.update(open(os.path.join(HERE, "gen.py"), "rb").read())
    for f in ("common.cuh", "ffi_shim.h"):
        h.update(open(os.path.join(ETP, f), "rb").read())
    return h.hexdigest()[:12]


VN_FWD = {"f32": 4, "f64": 2}        # channels per thread, forward
VN_BWD = {"f32": 1, "f64": 1}        # backward: scalar threads

SCALAR_HELPERS = """
// scalar "vectors" of the backward kernels (one channel per thread)
__device__ __forceinline__ float vld(const float* p) { return __ldg(p); }
__device__ __forceinline__ float vscale(float a, float s) { return a * s; }
__device__ __forceinline__ float vfmadd(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double vld(const double* p) { return __ldg(p); }
__device__ __forceinline__ double vscale(double a, double s) { return a * s; }
__device__ __forceinline__ double vfmadd(double a, double b, double c) { return fma(a, b, c); }
"""


class K:
    def __init__(self, dims, paths, dt, vn=None):
        self.lay = layout(dims, paths)
        self.P, self.dt = paths, dt
        self.S = "float" if dt == "f32" else "double"
        self.VN = VN_FWD[dt] if vn is None else int(vn)
        if self.VN == 1:
            self.V = self.S
            self.Z = "0.0f" if dt == "f32" else "0.0"
        else:
            assert self.VN == VN_FWD[dt]
            self.V = "float4" if dt == "f32" else "double2"
            self.Z = "vzero4()" if dt == "f32" else "vzero2()"

    def ptrs(self, name, const, restrict=False):
        c = "const " if const else ""
        r = " __restrict__" if restrict else ""
        return ", ".join(f"{c}{self.S}*{r} {name}{l}" for l in range(self.lay["L"]))

    def head(self, name, sig):
        S, VN = self.S, self.VN
        return [f'extern "C" __global__ void __launch_bounds__({NT}) {name}({sig}, long long N, int C, int CA, int aoff, '
                f"int CB, int boff) {{",
                f"  const int CV = C / {VN}, SA = CA / {VN}, SB = CB / {VN};",
                "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;",
                "  const long long n = gid / CV;",
                "  const int q = (int)(gid - n * CV);",
                "  if (n >= N) return;"]

    def in_rows(self, name, big, width, offv):
        """row pointers of the operand arrays: {big}{l} = &name_l[n, 0, off] + q (vectors)"""
        V, D = self.V, self.lay["D"]
        return [f"  const {V}* {big}{l} = reinterpret_cast<const {V}*>({name}{l} + (size_t)n * {D[l]} * {width} + {offv}) + q;"
                for l in range(self.lay["L"])]

    def out_rows(self, name, big):
        V, D, k = self.V, self.lay["D"], self.lay["k"]
        return [f"  {V}* {big}{b} = reinterpret_cast<{V}*>({name}{b} + (size_t)n * {D[b] * k[b]} * C) + q;"
                for b in range(self.lay["L"])]

    def g_rows(self, name, big):
        V, D, k = self.V, self.lay["D"], self.lay["k"]
        return [f"  const {V}* {big}{b} = reinterpret_cast<const {V}*>({name}{b} + (size_t)n * {D[b] * k[b]} * C) + q;"
                for b in range(self.lay["L"])]

    def load_all(self, big, low, stride):
        V, D = self.V, self.lay["D"]
        return [f"  const {V} {low}{l}_{i} = vld({big}{l} + {i} * {stride});" for l in range(self.lay["L"]) for i in range(D[l])]

    def m_sum(self, terms, low, l):
        """sum_t c_t * {low}{l}_{t}: -> (statements, name m)"""
        (t0, c0), rest = terms[0], terms[1:]
        L = [f"{self.V} m = vscale({low}{l}_{t0}, {lit(c0, self.dt)});"]
        L += [f"vfma(m, {lit(c, self.dt)}, {low}{l}_{t});" for t, c in rest]
        return " ".join(L)

    def o_idx(self, q, k):
        return f"{k * self.lay['k'][self.P[q]['i3']] + self.lay['j'][q]} * CV"

    # ------------------------------------------------------------------------------------------------ forward
    def fwd(self, name):
        V = self.V
        sig = f"{self.ptrs('a', True)}, {self.ptrs('b', True)}, {self.ptrs('o', False, True)}"
        L = self.head(name, sig)
        L += self.in_rows("a", "A", "CA", "aoff") + self.in_rows("b", "B", "CB", "boff") + self.out_rows("o", "O")
        L += self.load_all("A", "a", "SA") + self.load_all("B", "b", "SB")
        for q, p in enumerate(self.P):
            l1, l2, b = p["i1"], p["i2"], p["i3"]
            for k in sorted({k for _, _, k, _ in p["nz"]}):
                L.append(f"  {{ {V} acc = {self.Z};")
                for i in sorted({i for i, _, kk, _ in p["nz"] if kk == k}):
                    terms = [(j, c) for (ii, j, kk, c) in p["nz"] if ii == i and kk == k]
                    L.append(f"    {{ {self.m_sum(terms, 'b', l2)} acc = vfmadd(a{l1}_{i}, m, acc); }}")
                L.append(f"    O{b}[{self.o_idx(q, k)}] = acc; }}")
            for k in sorted(set(range(self.lay["D"][b])) - {k for _, _, k, _ in p["nz"]}):
                L.append(f"  O{b}[{self.o_idx(q, k)}] = {self.Z};")        # a component no coefficient reaches
        L.append("}")
        return "\n".join(L)

    # ------------------------------------------------------------------------------------------------ backward
    def bwd(self, name):
        """one pass: per path load its cotangent components once, per coefficient t = c g_k, da_i += t b_j, db_j += t a_i
        (all 2 x 16 accumulators live: scalar threads, self.VN == 1)"""
        V, D = self.V, self.lay["D"]
        Lr = range(self.lay["L"])
        sig = (f"{self.ptrs('a', True)}, {self.ptrs('b', True)}, {self.ptrs('g', True)}, {self.ptrs('da', False)}, "
               f"{self.ptrs('db', False)}")
        L = self.head(name, sig)
        L += self.in_rows("a", "A", "CA", "aoff") + self.in_rows("b", "B", "CB", "boff") + self.g_rows("g", "G")
        L += [f"  {V}* DA{l} = reinterpret_cast<{V}*>(da{l} + (size_t)n * {D[l]} * CA + aoff) + q;" for l in Lr]
        L += [f"  {V}* DB{l} = reinterpret_cast<{V}*>(db{l} + (size_t)n * {D[l]} * CB + boff) + q;" for l in Lr]
        L += self.load_all("A", "a", "SA") + self.load_all("B", "b", "SB")
        L.append(f"  {V} " + ", ".join(f"da{l}_{i} = {self.Z}" for l in Lr for i in range(D[l])) + ";")
        L.append(f"  {V} " + ", ".join(f"db{l}_{i} = {self.Z}" for l in Lr for i in range(D[l])) + ";")
        for q, p in enumerate(self.P):
            l1, l2, b = p["i1"], p["i2"], p["i3"]
            ks = sorted({k for _, _, k, _ in p["nz"]})
            L.append("  { " + " ".join(f"const {V} g{k}_ = vld(G{b} + {self.o_idx(q, k)});" for k in ks))
            for (i, j, k, c) in p["nz"]:
                L.append(f"    {{ const {V} t = vscale(g{k}_, {lit(c, self.dt)}); da{l1}_{i} = vfmadd(t, b{l2}_{j}, da{l1}_{i}); "
                         f"db{l2}_{j} = vfmadd(t, a{l1}_{i}, db{l2}_{j}); }}")
            L.append("  }")
        L += [f"  DA{l}[{i} * SA] = da{l}_{i};" for l in Lr for i in range(D[l])]
        L += [f"  DB{l}[{i} * SB] = db{l}_{i};" for l in Lr for i in range(D[l])]
        L.append("}")
        return "\n".join(L)


# ---------------------------------------------------------------------------------------------------- launchers / FFI
def launchers(h, dt, lay):
    S = "float" if dt == "f32" else "double"
    VN, VB = VN_FWD[dt], VN_BWD[dt]
    L_ = lay["L"]
    pa = lambda nm, c: ", ".join(f"{'const ' if c else ''}{S}* {nm}{l}" for l in range(L_))
    na = lambda nm: ", ".join(f"{nm}{l}" for l in range(L_))
    chk = (f"  if (N < 0 || N >= (long long)INT_MAX || C <= 0 || C % {VN} || CA % {VN} || CB % {VN} || aoff % {VN} || boff % {VN} ||\n"
           "      aoff < 0 || boff < 0 || aoff + C > CA || boff + C > CB) return RV2C_ESIZE;\n"
           "  if (N == 0) return RV2C_OK;\n"
           "  const long long nth = N * (C / VNK);\n"
           f"  if ((nth + {NT} - 1) / {NT} >= (long long)INT_MAX) return RV2C_ESIZE;\n"
           f"  const unsigned grid = (unsigned)((nth + {NT} - 1) / {NT});")
    chk_f, chk_b = chk.replace("VNK", str(VN)), chk.replace("VNK", str(VB))
    return f"""
extern "C" int rv2nc_fwd_{dt}_{h}(cudaStream_t st, {pa('a', True)}, {pa('b', True)}, {pa('o', False)},
    long long N, int C, int CA, int aoff, int CB, int boff) {{
{chk_f}
  rv2n_fwd_{dt}_{h}<<<grid, {NT}, 0, st>>>({na('a')}, {na('b')}, {na('o')}, N, C, CA, aoff, CB, boff);
  return (int)cudaGetLastError();
}}
extern "C" int rv2nc_bwd_{dt}_{h}(cudaStream_t st, {pa('a', True)}, {pa('b', True)}, {pa('g', True)}, {pa('da', False)},
    {pa('db', False)}, long long N, int C, int CA, int aoff, int CB, int boff) {{
{chk_b}
  rv2n_bwd_{dt}_{h}<<<grid, {NT}, 0, st>>>({na('a')}, {na('b')}, {na('g')}, {na('da')}, {na('db')}, N, C, CA, aoff, CB, boff);
  return (int)cudaGetLastError();
}}
"""


def ffi_handlers(h, dt, lay):
    """targets: racev2_np_{fwd,bwd}_{dt}_{h} (pair), racev2_np_{fwdh,bwdh}_{dt}_{h} (halves)"""
    DT, S = ("ffi::F32", "float") if dt == "f32" else ("ffi::F64", "double")
    L_, D, k = lay["L"], lay["D"], lay["k"]
    ab = lambda nm: ", ".join(f"ffi::Buffer<{DT}> {nm}{l}" for l in range(L_))
    rb = lambda nm: ", ".join(f"ffi::ResultBuffer<{DT}> {nm}{l}" for l in range(L_))
    td = lambda nm: ", ".join(f"{nm}{l}.typed_data()" for l in range(L_))
    tr = lambda nm: ", ".join(f"{nm}{l}->typed_data()" for l in range(L_))
    arg = "".join(f".Arg<ffi::Buffer<{DT}>>()" for _ in range(L_))
    ret = "".join(f".Ret<ffi::Buffer<{DT}>>()" for _ in range(L_))

    def in_chk(nm, width):      # [N, D_l, width], 16-byte aligned
        return "\n".join(
            f'  RV2_REQUIRE(rv2n_shape3({nm}{l}, N, {D[l]}, {width}) && rv2_aligned16({nm}{l}.typed_data(), {nm}{l}.element_count()), '
            f'"{nm}{l} must be [N, {D[l]}, {width}] and 16-byte aligned");' for l in range(L_))

    def res_chk(nm, width):
        return "\n".join(
            f'  RV2_REQUIRE(rv2n_shape3(*{nm}{l}, N, {D[l]}, {width}) && rv2_aligned16({nm}{l}->typed_data(), {nm}{l}->element_count()), '
            f'"{nm}{l} must be [N, {D[l]}, {width}] and 16-byte aligned");' for l in range(L_))

    def blk_chk(nm, res):
        d = "*" if res else ""
        acc = "->" if res else "."
        return "\n".join(
            f'  RV2_REQUIRE(rv2n_shape3({d}{nm}{b}, N, {D[b]}, {k[b]} * C) && rv2_aligned16({nm}{b}{acc}typed_data(), {nm}{b}{acc}element_count()), '
            f'"{nm}{b} must be [N, {D[b]}, {k[b]} C] and 16-byte aligned");' for b in range(L_))
    head = ('  RV2_REQUIRE({0}0.dimensions().size() == 3, "{0}0 must be [N, 2l+1, channels]");\n'
            "  const int64_t N = {0}0.dimensions()[0];\n"
            "  const int64_t W = {0}0.dimensions()[2];\n"
            '  RV2_REQUIRE(N < INT_MAX && W > 0 && W < INT_MAX, "sizes beyond the int32 range");\n')
    return f"""
static ffi::Error racev2_np_fwd_{dt}_{h}_impl(cudaStream_t st, {ab('a')}, {ab('b')}, {rb('o')}) {{
{head.format('a')}  const int C = (int)W;
{in_chk('a', 'C')}
{in_chk('b', 'C')}
{blk_chk('o', True)}
  return rv2_ffi_status(rv2nc_fwd_{dt}_{h}(st, {td('a')}, {td('b')}, {tr('o')}, N, C, C, 0, C, 0), "racev2_np_fwd_{dt}_{h}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_np_fwd_{dt}_{h}, racev2_np_fwd_{dt}_{h}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>(){arg}{arg}{ret},
    {{ffi::Traits::kCmdBufferCompatible}});

static ffi::Error racev2_np_bwd_{dt}_{h}_impl(cudaStream_t st, {ab('a')}, {ab('b')}, {ab('g')}, {rb('da')}, {rb('db')}) {{
{head.format('a')}  const int C = (int)W;
{in_chk('a', 'C')}
{in_chk('b', 'C')}
{blk_chk('g', False)}
{res_chk('da', 'C')}
{res_chk('db', 'C')}
  return rv2_ffi_status(rv2nc_bwd_{dt}_{h}(st, {td('a')}, {td('b')}, {td('g')}, {tr('da')}, {tr('db')}, N, C, C, 0, C, 0),
                        "racev2_np_bwd_{dt}_{h}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_np_bwd_{dt}_{h}, racev2_np_bwd_{dt}_{h}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>(){arg}{arg}{arg}{ret}{ret},
    {{ffi::Traits::kCmdBufferCompatible}});

static ffi::Error racev2_np_fwdh_{dt}_{h}_impl(cudaStream_t st, {ab('z')}, {rb('o')}) {{
{head.format('z')}  RV2_REQUIRE(W % 2 == 0, "halves: an even number of channels");
  const int C = (int)(W / 2), C2 = (int)W;
{in_chk('z', 'C2')}
{blk_chk('o', True)}
  return rv2_ffi_status(rv2nc_fwd_{dt}_{h}(st, {td('z')}, {td('z')}, {tr('o')}, N, C, C2, 0, C2, C), "racev2_np_fwdh_{dt}_{h}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_np_fwdh_{dt}_{h}, racev2_np_fwdh_{dt}_{h}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>(){arg}{ret},
    {{ffi::Traits::kCmdBufferCompatible}});

static ffi::Error racev2_np_bwdh_{dt}_{h}_impl(cudaStream_t st, {ab('z')}, {ab('g')}, {rb('dz')}) {{
{head.format('z')}  RV2_REQUIRE(W % 2 == 0, "halves: an even number of channels");
  const int C = (int)(W / 2), C2 = (int)W;
{in_chk('z', 'C2')}
{blk_chk('g', False)}
{res_chk('dz', 'C2')}
  return rv2_ffi_status(rv2nc_bwd_{dt}_{h}(st, {td('z')}, {td('z')}, {td('g')}, {tr('dz')}, {tr('dz')}, N, C, C2, 0, C2, C),
                        "racev2_np_bwdh_{dt}_{h}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_np_bwdh_{dt}_{h}, racev2_np_bwdh_{dt}_{h}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>(){arg}{arg}{ret},
    {{ffi::Traits::kCmdBufferCompatible}});
"""


def generate(dims, paths, out_dir, toolchain=""):
    """-> (path of node_tp_<hash>.cu, spec).  spec['targets'][dt] = {fwd, bwd, fwdh, bwdh: XLA FFI target}."""
    lay = layout(dims, paths)
    h = source_hash(dims, paths, toolchain)
    src = ["// generated by race_v2/kernels/node_tp/gen.py -- do not edit",
           f"// node product, operand dims {lay['D']}, {len(paths)} paths, paths per output irrep {lay['k']}, {GEN_VERSION}",
           '#include "common.cuh"', SCALAR_HELPERS]
    spec = {"hash": h, "dims": lay["D"], "k": lay["k"], "n_paths": len(paths), "gen_version": GEN_VERSION,
            "toolchain": toolchain, "nnz": sum(len(p["nz"]) for p in paths), "targets": {}, "kernels": {}}
    ffi_src = []
    for dt in ("f32", "f64"):
        src.append(K(dims, paths, dt).fwd(f"rv2n_fwd_{dt}_{h}"))
        src.append(K(dims, paths, dt, vn=VN_BWD[dt]).bwd(f"rv2n_bwd_{dt}_{h}"))
        src.append("#ifndef RV2N_NO_LAUNCH\n" + launchers(h, dt, lay) + "#endif")
        ffi_src.append(ffi_handlers(h, dt, lay))
        spec["targets"][dt] = {t: f"racev2_np_{t}_{dt}_{h}" for t in ("fwd", "bwd", "fwdh", "bwdh")}
        spec["kernels"][f"rv2n_fwd_{dt}_{h}"] = {"kind": "fwd", "dt": dt}
        spec["kernels"][f"rv2n_bwd_{dt}_{h}"] = {"kind": "bwd", "dt": dt}
    shape3 = ("template <typename B> static inline bool rv2n_shape3(const B& b, int64_t n, int64_t d, int64_t w) {\n"
              "  return b.dimensions().size() == 3 && b.dimensions()[0] == n && b.dimensions()[1] == d && "
              "b.dimensions()[2] == w;\n}")
    src += ["#ifndef RV2_NO_XLA_FFI", '#include "ffi_shim.h"', shape3] + ffi_src + ["#endif  // RV2_NO_XLA_FFI"]
    os.makedirs(out_dir, exist_ok=True)
    cu = os.path.join(out_dir, f"node_tp_{h}.cu")
    tmp = cu + f".tmp{os.getpid()}"
    open(tmp, "w").write("\n\n".join(src) + "\n")
    os.replace(tmp, cu)
    return cu, spec


def reference(dims, paths, a, b):
    """numpy reference: a, b lists of [N, D_l, C] -> list of [N, D_b, k_b * C] (tests)"""
    lay = layout(dims, paths)
    N, C = a[0].shape[0], a[0].shape[2]
    out = [np.zeros((N, lay["D"][b_], lay["k"][b_] * C), a[0].dtype) for b_ in range(lay["L"])]
    for q, p in enumerate(paths):
        j = lay["j"][q]
        for (i, jj, k, c) in p["nz"]:
            out[p["i3"]][:, k, j * C:(j + 1) * C] += c * a[p["i1"]][:, i, :] * b[p["i2"]][:, jj, :]
    return out
