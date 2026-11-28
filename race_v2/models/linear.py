from typing import Optional, Union, Tuple, Dict, Callable, Any

import jax
import jax.numpy as jnp
from flax import nnx

import e3nn_jax as e3nn
from e3nn_jax._src.utils.dtype import get_pytree_dtype

from e3nn_jax import (
    FunctionalLinear,
)
from e3nn_jax.legacy import FunctionalFullyConnectedTensorProduct

def _get_gradient_normalization(
    gradient_normalization: Optional[Union[float, str]]
) -> float:
    """Get the gradient normalization from the config or from the argument."""
    if gradient_normalization is None:
        gradient_normalization = e3nn.config("gradient_normalization")
    if isinstance(gradient_normalization, str):
        return {"element": 0.0, "path": 1.0}[gradient_normalization]
    return gradient_normalization

def _linear_vanilla(
    input: e3nn.IrrepsArray,
    linear: FunctionalLinear,
    get_parameter: Callable[[str, Tuple[int, ...], float, Any], jax.Array],
) -> e3nn.IrrepsArray:
    """Vanilla linear layer."""
    w = [
        get_parameter(
            (
                f"b[{ins.i_out}] {linear.irreps_out[ins.i_out]}"
                if ins.i_in == -1
                else f"w[{ins.i_in},{ins.i_out}] {linear.irreps_in[ins.i_in]},{linear.irreps_out[ins.i_out]}"
            ),
            ins.path_shape,
            ins.weight_std,
            input.dtype,
        )
        for ins in linear.instructions
    ]
    f = lambda x: linear(w, x)
    for _ in range(input.ndim - 1):
        f = e3nn.utils.vmap(f)

    return f(input)


def _linear_indexed(
    input: e3nn.IrrepsArray,
    lin: FunctionalLinear,
    get_parameter: Callable[[str, Tuple[int, ...], float, Any], jax.Array],
    indices: jax.Array,
    num_indexed_weights: int,
) -> e3nn.IrrepsArray:
    """Linear layer with indexed weights.

    Each input get an index, and the weights are indexed by these indices.
    """
    shape = jnp.broadcast_shapes(input.shape[:-1], indices.shape)
    input = input.broadcast_to(shape + (-1,))
    indices = jnp.broadcast_to(indices, shape)

    w = [
        get_parameter(
            (
                f"b[{ins.i_out}] {lin.irreps_out[ins.i_out]}"
                if ins.i_in == -1
                else f"w[{ins.i_in},{ins.i_out}] {lin.irreps_in[ins.i_in]},{lin.irreps_out[ins.i_out]}"
            ),
            (num_indexed_weights,) + ins.path_shape,
            ins.weight_std,
            input.dtype,
        )
        for ins in lin.instructions
    ]  # List of shape (num_weights, *path_shape)
    w = [wi[indices] for wi in w]  # List of shape (..., *path_shape)

    f = lin
    for _ in range(input.ndim - 1):
        f = e3nn.utils.vmap(f)
    return f(w, input)


def _linear_indexed_ragged(
    input: e3nn.IrrepsArray,
    lin: FunctionalLinear,
    get_parameter: Callable[[str, Tuple[int, ...], float, Any], jax.Array],
    indices: jax.Array,
    num_indexed_weights: int,
) -> e3nn.IrrepsArray:
    """Same result as _linear_indexed for input (N, dim) and indices (N,), without materialising the per-node
    weights (N, mul_in, mul_out): nodes are sorted by index and every weight block is applied once per index group
    with jax.lax.ragged_dot.  Memory O(N * dim) instead of O(N * mul_in * mul_out) (2026-11-06: a 32k-atom graph
    of the 89-element model needed ~200 GB with the gather)."""
    input = input.rechunk(lin.irreps_in)
    n = input.shape[0]
    perm = jnp.argsort(indices, stable=True)
    counts = jnp.bincount(indices, length=num_indexed_weights).astype(jnp.int32)
    paths = []
    for ins in lin.instructions:
        name = (f"b[{ins.i_out}] {lin.irreps_out[ins.i_out]}" if ins.i_in == -1
                else f"w[{ins.i_in},{ins.i_out}] {lin.irreps_in[ins.i_in]},{lin.irreps_out[ins.i_out]}")
        w = get_parameter(name, (num_indexed_weights,) + ins.path_shape, ins.weight_std, input.dtype)
        if ins.i_in == -1:                                   # bias of a scalar output: (S, mul) -> (N, mul, 1)
            paths.append(ins.path_weight * w[indices].reshape(n, -1, 1))
            continue
        x = input.chunks[ins.i_in]                           # (N, mul_in, d) or None
        if x is None:
            paths.append(None)
            continue
        mul_in, d = x.shape[1], x.shape[2]
        lhs = jnp.swapaxes(x[perm], 1, 2).reshape(n * d, mul_in)
        y = jax.lax.ragged_dot(lhs, w.astype(lhs.dtype), counts * d)          # (N*d, mul_out), sorted order
        y = jnp.swapaxes(y.reshape(n, d, -1), 1, 2)                           # (N, mul_out, d)
        y = jnp.zeros_like(y).at[perm].set(y)                                 # back to the input order
        paths.append(ins.path_weight * y)
    return lin.aggregate_paths(paths, (n,), input.dtype)


def _linear_indexed_present(
    input: e3nn.IrrepsArray,
    lin: FunctionalLinear,
    get_parameter: Callable[[str, Tuple[int, ...], float, Any], jax.Array],
    indices: jax.Array,
    num_indexed_weights: int,
    max_present: int,
) -> e3nn.IrrepsArray:
    """Same result as _linear_indexed for input (N, dim) and indices (N,) when at most `max_present` different indices
    occur: only the weights of the indices present are used,
        y_n = W[index_n]^T x_n = sum_s [index_n == present_s] W[present_s]^T x_n,
    as ONE matrix product per block, (N * d, max_present * mul_in) @ (max_present * mul_in, mul_out), the rows being
    x_n placed in the slot of its index.  No per-node weights (N, mul_in, mul_out) as the gather, no sorted groups as
    ragged_dot (slow on the GPU).  With MORE than max_present different indices the result is WRONG (the extra ones
    are dropped by jnp.unique): the caller has to guarantee the bound (the LAMMPS / dsMD export records it)."""
    input = input.rechunk(lin.irreps_in)
    n = input.shape[0]
    s_max = int(max_present)
    present = jnp.unique(indices, size=s_max, fill_value=num_indexed_weights - 1)      # sorted, padded with the largest index
    slot = jnp.searchsorted(present, indices)                                         # (N,) in [0, s_max)
    onehot = jax.nn.one_hot(slot, s_max, dtype=input.dtype)                           # (N, s_max)
    paths = []
    for ins in lin.instructions:
        name = (f"b[{ins.i_out}] {lin.irreps_out[ins.i_out]}" if ins.i_in == -1
                else f"w[{ins.i_in},{ins.i_out}] {lin.irreps_in[ins.i_in]},{lin.irreps_out[ins.i_out]}")
        w = get_parameter(name, (num_indexed_weights,) + ins.path_shape, ins.weight_std, input.dtype)
        if ins.i_in == -1:
            paths.append(ins.path_weight * w[indices].reshape(n, -1, 1))
            continue
        x = input.chunks[ins.i_in]                           # (N, mul_in, d) or None
        if x is None:
            paths.append(None)
            continue
        mul_in, d = x.shape[1], x.shape[2]
        wp = w.astype(x.dtype)[present].reshape(s_max * mul_in, -1)                   # (s_max * mul_in, mul_out)
        rows = jnp.swapaxes(x, 1, 2)                                                  # (N, d, mul_in)
        rows = (onehot[:, None, :, None] * rows[:, :, None, :]).reshape(n * d, s_max * mul_in)
        y = jnp.swapaxes((rows @ wp).reshape(n, d, -1), 1, 2)                         # (N, mul_out, d)
        paths.append(ins.path_weight * y)
    return lin.aggregate_paths(paths, (n,), input.dtype)


def _indexed_tile() -> int:
    """BAM_INDEXED_TILE (default 256): nodes per tile of BAM_INDEXED_LINEAR=tiles."""
    import os
    return max(1, int(os.environ.get("BAM_INDEXED_TILE", "256") or 256))


def _tile_plan(slot, n: int, s_max: int, B: int):
    """Species-aligned row tiles for BAM_INDEXED_LINEAR=tiles (static shapes, no host synchronisation): the n rows sorted
    by species slot (stable) and laid out so that every species starts at a tile boundary -- T = ceil(n / B) + s_max
    tiles of B rows, each holding rows of ONE species (the tail of a species' last tile and the unused tiles are zero
    rows).  -> (src [T*B]: source row of every tile row, n for a zero row; pos [n]: tile row of every source row;
    tile_slot [T]: the species slot of every tile; T)."""
    i32 = jnp.int32
    T = -(-n // B) + s_max
    slot = slot.astype(i32)
    perm = jnp.argsort(slot, stable=True).astype(i32)                    # sorted position -> row
    cnt = jnp.zeros((s_max,), i32).at[slot].add(1)                       # rows per slot
    off = jnp.cumsum(cnt) - cnt                                          # first sorted position of every slot
    tiles = (cnt + (B - 1)) // B                                         # tiles per slot
    toff = jnp.cumsum(tiles) - tiles                                     # first tile of every slot
    rank = jnp.zeros((n,), i32).at[perm].set(jnp.arange(n, dtype=i32))   # row -> sorted position
    pos = toff[slot] * B + (rank - off[slot])                            # row -> tile row
    t_ar = jnp.arange(T, dtype=i32)
    tile_slot = jnp.clip(jnp.searchsorted(jnp.cumsum(tiles), t_ar, side="right"), 0, s_max - 1).astype(i32)
    p_ar = jnp.arange(T * B, dtype=i32)
    ts = jnp.repeat(tile_slot, B)
    k = p_ar - toff[ts] * B                                              # rank inside the slot
    valid = (k >= 0) & (k < cnt[ts]) & (p_ar // B < jnp.sum(tiles))
    src = jnp.where(valid, perm[jnp.clip(off[ts] + k, 0, n - 1)], n)
    return src, pos, tile_slot, T


def _rows_take(x, idx, back, n_back: int):
    """x_ext[idx] (x_ext = x with one zero row appended; idx may be the row count of x = that zero row), with the
    transpose written as a GATHER: when idx / back are inverse to each other on the rows that matter (back[r] = the
    position p with idx[p] = r, or n_back for 'no position': zero), the cotangent of x is g_ext[back].  Both directions
    are row gathers (no scatter-add)."""
    @jax.custom_vjp
    def take(x_):
        z = jnp.concatenate([x_, jnp.zeros((1,) + x_.shape[1:], x_.dtype)], axis=0)
        return z[idx]

    def fwd(x_):
        return take(x_), None

    def bwd(_, g):
        z = jnp.concatenate([g, jnp.zeros((1,) + g.shape[1:], g.dtype)], axis=0)
        return (z[back],)
    take.defvjp(fwd, bwd)
    return take(x)


def _linear_indexed_tiles(
    input: e3nn.IrrepsArray,
    lin: FunctionalLinear,
    get_parameter: Callable[[str, Tuple[int, ...], float, Any], jax.Array],
    indices: jax.Array,
    num_indexed_weights: int,
    max_present: int,
) -> e3nn.IrrepsArray:
    """_linear_indexed_present with the product on species-aligned row tiles (BAM_INDEXED_LINEAR=tiles, impl_jax4 91):
    the rows gathered into tiles of one species each (_tile_plan), ONE batched product [T, B d, mul_in] @ W[species of
    the tile] per block (the multiplications of the indexed linear itself instead of max_present times as many), the
    result gathered back.  Same y_n = W[index_n]^T x_n per row; same bound on the number of different indices."""
    input = input.rechunk(lin.irreps_in)
    n = input.shape[0]
    s_max = int(max_present)
    present = jnp.unique(indices, size=s_max, fill_value=num_indexed_weights - 1)
    slot = jnp.searchsorted(present, indices)
    B = _indexed_tile()
    src, pos, tile_slot, T = _tile_plan(slot, n, s_max, B)
    paths = []
    for ins in lin.instructions:
        name = (f"b[{ins.i_out}] {lin.irreps_out[ins.i_out]}" if ins.i_in == -1
                else f"w[{ins.i_in},{ins.i_out}] {lin.irreps_in[ins.i_in]},{lin.irreps_out[ins.i_out]}")
        w = get_parameter(name, (num_indexed_weights,) + ins.path_shape, ins.weight_std, input.dtype)
        if ins.i_in == -1:
            paths.append(ins.path_weight * w[indices].reshape(n, -1, 1))
            continue
        x = input.chunks[ins.i_in]                           # (N, mul_in, d) or None
        if x is None:
            paths.append(None)
            continue
        mul_in, d = x.shape[1], x.shape[2]
        wt = w.astype(x.dtype)[present][tile_slot]                                    # (T, mul_in, mul_out)
        rows = jnp.swapaxes(x, 1, 2)                                                  # (N, d, mul_in)
        xt = _rows_take(rows, src, pos, T * B).reshape(T, B * d, mul_in)
        yt = jnp.matmul(xt, wt).reshape(T * B, d, -1)
        y = jnp.swapaxes(_rows_take(yt, pos, src, n), 1, 2)                           # (N, mul_out, d)
        paths.append(ins.path_weight * y)
    return lin.aggregate_paths(paths, (n,), input.dtype)


def _linear_vanilla_factored(input: e3nn.IrrepsArray, lin: FunctionalLinear, get_factors) -> e3nn.IrrepsArray:
    """_linear_vanilla for input (N, dim) with the low-rank blocks applied as two products, x -> (x U) V, instead of with
    the folded matrix W = r**-0.5 U V: N d (mul_in r + r mul_out) multiplications instead of N d mul_in mul_out (linear_2
    of nx1r: 12,672 -> 2,048 components with r = 32, 3.4 times fewer).  get_factors(name) -> (U or W or bias, V or None)."""
    input = input.rechunk(lin.irreps_in)
    n = input.shape[0]
    paths = []
    for ins in lin.instructions:
        name = (f"b[{ins.i_out}] {lin.irreps_out[ins.i_out]}" if ins.i_in == -1
                else f"w[{ins.i_in},{ins.i_out}] {lin.irreps_in[ins.i_in]},{lin.irreps_out[ins.i_out]}")
        u, v = get_factors(name)
        if ins.i_in == -1:
            paths.append(ins.path_weight * jnp.broadcast_to(u.astype(input.dtype).reshape(1, -1, 1), (n, u.shape[0], 1)))
            continue
        x = input.chunks[ins.i_in]                           # (N, mul_in, d) or None
        if x is None:
            paths.append(None)
            continue
        if v is None:
            y = jnp.einsum("uw,nui->nwi", u.astype(x.dtype), x)
        else:
            y = jnp.einsum("rw,nri->nwi", v.astype(x.dtype), jnp.einsum("ur,nui->nri", u.astype(x.dtype), x)) * (v.shape[0] ** -0.5)
        paths.append(ins.path_weight * y)
    return lin.aggregate_paths(paths, (n,), input.dtype)


def lowrank_linear_impl() -> str:
    """'folded' (default: W = U V formed, one product) or 'factored' (environment BAM_LINEAR_LOWRANK, read at trace time)."""
    import os
    return os.environ.get("BAM_LINEAR_LOWRANK", "folded")


def indexed_linear_impl() -> str:
    """'gather' (default, original), 'ragged', 'present' or 'tiles' (environment BAM_INDEXED_LINEAR, read at trace time);
    'present' needs BAM_INDEXED_MAX_PRESENT = the largest number of different species in one graph.
    'tiles' (impl_jax4 91) = 'present' here; the fast node path of race.py (BAM_NODE_LAYOUT=kernel) then applies the
    species-indexed linear of the layer input on species-aligned row tiles (race._indexed_on_segments: one batched
    product with the weights of each tile's species, 1x the multiplications instead of max_present x)."""
    import os
    return os.environ.get("BAM_INDEXED_LINEAR", "gather")


def _tiles_everywhere() -> bool:
    """BAM_INDEXED_TILES_ALL=1 (default 0, read at trace time): BAM_INDEXED_LINEAR=tiles also for the species-indexed
    linears outside the fast node path's segments (the readouts' first layers, layer 0's skip): _linear_indexed_tiles
    instead of the one-hot product.  0: only race._indexed_on_segments uses tiles (the configuration measured in 91)."""
    import os
    return os.environ.get("BAM_INDEXED_TILES_ALL", "0") == "1"


def indexed_max_present() -> int:
    import os
    v = int(os.environ.get("BAM_INDEXED_MAX_PRESENT", "0") or 0)
    if v < 1:
        raise ValueError("BAM_INDEXED_LINEAR=present needs BAM_INDEXED_MAX_PRESENT=<largest number of species in a graph>")
    return v


class Linear(nnx.Module):
    r"""Equivariant Linear Flax NNX module

    Args:
        irreps_out (`Irreps`): output representations, if allowed bu Schur's lemma.
        channel_out (optional int): if specified, the last axis before the irreps
            is assumed to be the channel axis and is mixed with the irreps.
        irreps_in (`Irreps`): input representations. If not specified,
            the input representations is obtained when calling the module.
        channel_in (optional int): required when using 'mixed_per_channel' linear_type,
            indicating the size of the last axis before the irreps in the input.
        biases (bool): whether to add a bias to the output.
        path_normalization (str or float): Normalization of the paths, ``element`` or ``path``.
            0/1 corresponds to a normalization where each element/path has an equal contribution to the forward.
        gradient_normalization (str or float): Normalization of the gradients, ``element`` or ``path``.
            0/1 corresponds to a normalization where each element/path has an equal contribution to the learning.
        num_indexed_weights (optional int): number of indexed weights. See example below.
        weights_per_channel (bool): whether to have one set of weights per channel.
        force_irreps_out (bool): whether to force the output irreps to be the one specified in ``irreps_out``.

    Due to how Flax NNX is implemented, the rngs, irreps_in and irreps_out must be supplied at initialization.
    The type of the linear layer must also be supplied at initialization:
    'vanilla', 'indexed', 'mixed', 'mixed_per_channel'
    Also, depending on what type of linear layer is used, additional options
    (eg. 'num_indexed_weights', 'weights_per_channel', 'weights_dim', 'channel_in')
    must be supplied.

    Examples:
        Vanilla::

            >>> import e3nn_jax as e3nn
            >>> from flax import nnx

            >>> x = e3nn.normal("0e + 1o")
            >>> linear = Linear(
                    irreps_out="2x0e + 1o + 2e",
                    irreps_in=x.irreps,
                    rngs=nnx.Rngs(0),
                )
            >>> linear(x).irreps  # Note that the 2e is discarded. Avoid this by setting force_irreps_out=True.
            2x0e+1x1o
            >>> linear(x).shape
            (5,)

        External weights::

            >>> linear = Linear(
                    irreps_out="2x0e + 1o",
                    irreps_in=x.irreps,
                    linear_type="mixed",
                    weights_dim=4,
                    rngs=nnx.Rngs(0),
                )
            >>> e = jnp.array([1., 2., 3., 4.])
            >>> linear(e, x).irreps
                2x0e+1x1o
            >>> linear(e, x).shape
            (5,)

        Indexed weights::

            >>> linear = Linear(
                    irreps_out="2x0e + 1o + 2e",
                    irreps_in=x.irreps,
                    linear_type="indexed",
                    num_indexed_weights=3,
                    rngs=nnx.Rngs(0),
                )
            >>> i = jnp.array(2)
            >>> linear(i, x).irreps
                2x0e+1x1o
            >>> linear(i, x).shape
            (5,)
    """

    def __init__(
        self,
        *,
        irreps_out: e3nn.Irreps,
        irreps_in: e3nn.Irreps,
        channel_out: Optional[int] = None,
        channel_in: Optional[int] = None,
        biases: bool = False,
        path_normalization: Optional[Union[str, float]] = None,
        gradient_normalization: Optional[Union[str, float]] = None,
        num_indexed_weights: Optional[int] = None,
        weights_per_channel: bool = False,
        force_irreps_out: bool = False,
        weights_dim: Optional[int] = None,
        input_dtype: jnp.dtype = jnp.float32,
        linear_type: str = "vanilla",
        index_rank: Optional[int] = None,
        index_rank_lpos: Optional[int] = None,
        weight_rank: Optional[int] = None,
        rngs: nnx.Rngs,
    ):
        # weight_rank r (linear_type "vanilla" only): every weight block (mul_in, mul_out) with min(mul_in, mul_out) > r
        # is a low-rank product W = r**-0.5 * U V, U (mul_in, r), V (r, mul_out), both drawn like the free weight
        # (U with its weight_std, V unit normal), so W has the variance of the free weight.  None: free blocks.
        if weight_rank is not None and linear_type != "vanilla":
            raise ValueError("weight_rank needs linear_type='vanilla'")
        self.weight_rank: Optional[int] = None if weight_rank is None else int(weight_rank)
        # index_rank K (linear_type "indexed" only): the indexed weight blocks W[z] (num_indexed_weights, in, out)
        # are not free but a rank-K factorisation along the index axis,
        #     W[z] = K**-0.5 * sum_k coeff[z, k] * basis[k],
        # with basis (K, in, out) shared by all indices and coeff (num_indexed_weights, K) one row per index (both
        # unit normal, so every W[z] has the same variance as the free weight).  K = num_indexed_weights with
        # coeff = identity is the free table.  index_rank_lpos: rank of the blocks whose output has l > 0 (default
        # index_rank).  Biases stay free tables.  None (default): free table, unchanged behaviour.
        if index_rank is not None and linear_type != "indexed":
            raise ValueError("index_rank needs linear_type='indexed'")
        self.index_rank: Optional[int] = None if index_rank is None else int(index_rank)
        self.index_rank_lpos: Optional[int] = (self.index_rank if index_rank_lpos is None or index_rank is None
                                               else int(index_rank_lpos))
        irreps_in_regrouped = e3nn.Irreps(irreps_in).regroup()
        irreps_out = e3nn.Irreps(irreps_out)

        # Store configuration as regular attributes (static in Flax NNX)
        self.irreps_in: e3nn.Irreps = irreps_in_regrouped
        self.channel_in: Optional[int] = channel_in
        self.channel_out: Optional[int] = channel_out
        self.biases: bool = biases
        self.path_normalization: Optional[Union[str, float]] = path_normalization
        self.num_indexed_weights: Optional[int] = num_indexed_weights
        self.weights_per_channel: bool = weights_per_channel
        self.force_irreps_out: bool = force_irreps_out
        self.linear_type: str = linear_type
        self.weights_dim: Optional[int] = weights_dim
        self._input_dtype: jnp.dtype = input_dtype

        self.gradient_normalization: float = _get_gradient_normalization(
            gradient_normalization
        )

        channel_irrep_multiplier = 1
        if self.channel_out is not None:
            assert not self.weights_per_channel
            channel_irrep_multiplier = self.channel_out

        if not self.force_irreps_out:
            irreps_out = irreps_out.filter(keep=irreps_in_regrouped)
            irreps_out = irreps_out.simplify()
        self.irreps_out: e3nn.Irreps = irreps_out

        self._linear: FunctionalLinear = FunctionalLinear(
            irreps_in_regrouped,
            channel_irrep_multiplier * irreps_out,
            biases=self.biases,
            path_normalization=self.path_normalization,
            gradient_normalization=self.gradient_normalization,
        )

        # Initialize weights using rngs
        key = rngs.params()
        self._init_weights(key)

    def _init_weights(self, key: jax.Array):
        """Constructs the weights for the linear module as nnx.Param."""
        irreps_in = self._linear.irreps_in
        irreps_out = self._linear.irreps_out

        for ins in self._linear.instructions:
            weight_key, key = jax.random.split(key)
            if ins.i_in == -1:
                name = f"b[{ins.i_out}] {irreps_out[ins.i_out]}"
            else:
                name = f"w[{ins.i_in},{ins.i_out}] {irreps_in[ins.i_in]},{irreps_out[ins.i_out]}"

            # Sanitize name for use as attribute name
            attr_name = self._sanitize_name(name)
            weight_std = ins.weight_std

            #if self.linear_type == "valilla":
            weight_shape = ins.path_shape

            if self.linear_type == "indexed":
                if self.num_indexed_weights is None:
                    raise ValueError(
                        "num_indexed_weights must be provided when 'linear_type' is 'indexed'"
                    )

                weight_shape = (self.num_indexed_weights,) + ins.path_shape
                rank = self._block_rank(ins)
                if rank is not None:
                    weight_shape = (rank,) + ins.path_shape           # the shared basis; coefficients below
                    coeff = jax.random.normal(jax.random.fold_in(weight_key, 1),
                                              (self.num_indexed_weights, rank), self._input_dtype)
                    setattr(self, self._coeff_name(attr_name), nnx.Param(coeff))

            if self._low_rank(ins):
                r = self.weight_rank
                weight_shape = (ins.path_shape[0], r)                  # U; V below
                v = jax.random.normal(jax.random.fold_in(weight_key, 2), (r, ins.path_shape[1]), self._input_dtype)
                setattr(self, self._lowv_name(attr_name), nnx.Param(v))

            weight_value = weight_std * jax.random.normal(
                weight_key,
                weight_shape,
                self._input_dtype,
            )

            # Store as nnx.Param with sanitized attribute name
            setattr(self, attr_name, nnx.Param(weight_value))

        # Store mapping from original names to sanitized names
        self._weight_name_mapping: Dict[str, str] = self._build_name_mapping()

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Convert weight name to valid Python attribute name."""
        # Replace problematic characters with underscores
        sanitized = name.replace("[", "_").replace("]", "_")
        sanitized = sanitized.replace(",", "_").replace(" ", "_")
        sanitized = sanitized.replace(".", "_")
        # Remove consecutive underscores
        while "__" in sanitized:
            sanitized = sanitized.replace("__", "_")
        # Remove trailing underscores
        sanitized = sanitized.strip("_")
        return f"weight_{sanitized}"

    def _build_name_mapping(self) -> Dict[str, str]:
        """Build mapping from original weight names to sanitized attribute names."""
        irreps_in = self._linear.irreps_in
        irreps_out = self._linear.irreps_out

        mapping = {}
        for ins in self._linear.instructions:
            if ins.i_in == -1:
                name = f"b[{ins.i_out}] {irreps_out[ins.i_out]}"
            else:
                name = f"w[{ins.i_in},{ins.i_out}] {irreps_in[ins.i_in]},{irreps_out[ins.i_out]}"
            mapping[name] = self._sanitize_name(name)
        return mapping

    def _block_rank(self, ins) -> Optional[int]:
        """Index rank of one weight block (None: free table)."""
        if self.index_rank is None or ins.i_in == -1:
            return None
        return self.index_rank_lpos if self._linear.irreps_out[ins.i_out].ir.l > 0 else self.index_rank

    def _low_rank(self, ins) -> bool:
        """Whether one weight block is stored as the low-rank product U V (weight_rank)."""
        return (getattr(self, 'weight_rank', None) is not None and ins.i_in != -1 and len(ins.path_shape) == 2
                and min(ins.path_shape) > self.weight_rank)

    @staticmethod
    def _lowv_name(attr_name: str) -> str:
        return "lowv_" + attr_name[len("weight_"):]

    @staticmethod
    def _coeff_name(attr_name: str) -> str:
        return "coeff_" + attr_name[len("weight_"):]

    def _get_weight(self, name: str) -> jax.Array:
        """Get weight array by original name."""
        attr_name = self._weight_name_mapping[name]
        param = getattr(self, attr_name)
        w = param.value
        lv = self._lowv_name(attr_name)
        if not name.startswith("b[") and hasattr(self, lv):
            v = getattr(self, lv).value                                   # (r, mul_out)
            w = (w @ v) * (v.shape[0] ** -0.5)                            # (mul_in, mul_out)
        if self.index_rank is not None and not name.startswith("b["):
            c = getattr(self, self._coeff_name(attr_name)).value        # (num_indexed_weights, K)
            w = jnp.tensordot(c, w, axes=1) * (w.shape[0] ** -0.5)      # -> (num_indexed_weights, in, out)
        return w

    def __call__(self, weights_or_input, input_or_none=None) -> e3nn.IrrepsArray:
        """Apply the linear operator.

        Args:
            weights (optional IrrepsArray or jax.Array): scalar weights that are contracted with free parameters.
                An array of shape ``(..., contracted_axis)``. Broadcasting with `input` is supported.
            input (IrrepsArray): input irreps-array of shape ``(..., [channel_in,] irreps_in.dim)``.
                Broadcasting with `weights` is supported.

        Returns:
            IrrepsArray: output irreps-array of shape ``(..., [channel_out,] irreps_out.dim)``.
                Properly normalized assuming that the weights and input are properly normalized.
        """
        if input_or_none is None:
            weights = None
            input: e3nn.IrrepsArray = weights_or_input
        else:
            weights: jax.Array = weights_or_input
            input: e3nn.IrrepsArray = input_or_none
        del weights_or_input, input_or_none

        input = e3nn.as_irreps_array(input)

        dtype = get_pytree_dtype(weights, input)
        if dtype.kind == "i":
            dtype = jnp.float32
        input = input.astype(dtype)

        if self.irreps_in != input.irreps.regroup():
            raise ValueError(
                f"e3nn.nnx.Linear: The input irreps ({input.irreps}) "
                f"do not match the expected irreps ({self.irreps_in})."
            )

        if self.channel_in is not None:
            if self.channel_in != input.shape[-2]:
                raise ValueError(
                    f"e3nn.nnx.Linear: The input channel ({input.shape[-2]}) "
                    f"does not match the expected channel ({self.channel_in})."
                )

        input = input.remove_zero_chunks().regroup()

        def get_parameter(
            name: str,
            path_shape: Tuple[int, ...],
            weight_std: float,
            dtype: jnp.dtype = jnp.float32,
        ):
            del path_shape, weight_std, dtype
            return self._get_weight(name)

        assertion_message = (
            "Weights cannot be provided when 'linear_type' is 'vanilla'."
            "Otherwise, weights must be provided."
            "If weights are provided, they must be either: \n"
            "* integers and num_indexed_weights must be provided, or \n"
            "* floats and num_indexed_weights must not be provided.\n"
            f"weights.dtype={weights.dtype if weights is not None else None}, "
            f"num_indexed_weights={self.num_indexed_weights}"
        )

        if self.linear_type == "vanilla":
            assert weights is None, assertion_message
            if self.weight_rank is not None and input.ndim == 2 and lowrank_linear_impl() == "factored":
                def get_factors(name: str):
                    attr_name = self._weight_name_mapping[name]
                    lv = self._lowv_name(attr_name)
                    u = getattr(self, attr_name).value
                    v = getattr(self, lv).value if (not name.startswith("b[") and hasattr(self, lv)) else None
                    return u, v
                output = _linear_vanilla_factored(input, self._linear, get_factors)
            else:
                output = _linear_vanilla(input, self._linear, get_parameter)

        if self.linear_type == "indexed":
            assert weights is not None, assertion_message
            if isinstance(weights, e3nn.IrrepsArray):
                if not weights.irreps.is_scalar():
                    raise ValueError("weights must be scalar")
                weights = weights.array
            if indexed_linear_impl() == "tiles" and input.ndim == 2 and weights.ndim == 1 and _tiles_everywhere():
                output = _linear_indexed_tiles(
                    input, self._linear, get_parameter, weights, self.num_indexed_weights, indexed_max_present()
                )
            elif indexed_linear_impl() in ("present", "tiles") and input.ndim == 2 and weights.ndim == 1:
                output = _linear_indexed_present(
                    input, self._linear, get_parameter, weights, self.num_indexed_weights, indexed_max_present()
                )
            elif indexed_linear_impl() == "ragged" and input.ndim == 2 and weights.ndim == 1:
                output = _linear_indexed_ragged(
                    input, self._linear, get_parameter, weights, self.num_indexed_weights
                )
            else:
                output = _linear_indexed(
                    input, self._linear, get_parameter, weights, self.num_indexed_weights
                )

        if self.channel_out is not None:
            output = output.mul_to_axis(self.channel_out)

        return output.rechunk(self.irreps_out)


class FullyConnectedTensorProduct(nnx.Module):
    r"""Equivariant Fully Connected Tensor Product Flax NNX module.

    This module wraps ``e3nn_jax.legacy.FunctionalFullyConnectedTensorProduct``
    for use with Flax NNX, automatically managing the weights as ``nnx.Param``.

    Args:
        irreps_in1 (`Irreps`): Irreps for the first input.
        irreps_in2 (`Irreps`): Irreps for the second input.
        irreps_out (`Irreps`): Output representations.
        irrep_normalization (str): Normalization of the irreps, ``component`` or ``norm``.
        path_normalization (str or float): Normalization of the paths, ``element`` or ``path``.
            0/1 corresponds to a normalization where each element/path has an equal contribution to the forward.
        gradient_normalization (str or float): Normalization of the gradients, ``element`` or ``path``.
            0/1 corresponds to a normalization where each element/path has an equal contribution to the learning.
        num_indexed_weights (optional int): Number of indexed weights for per-element tensor products.
        input_dtype (jnp.dtype): Data type for weights initialization.
        rngs (nnx.Rngs): Random number generators for initialization.

    Examples:
        Basic usage::

            >>> import e3nn_jax as e3nn
            >>> from flax import nnx

            >>> x1 = e3nn.normal("1x0e + 1x1o")
            >>> x2 = e3nn.normal("1x0e + 1x1e")
            >>> tp = FullyConnectedTensorProduct(
                    irreps_in1="1x0e + 1x1o",
                    irreps_in2="1x0e + 1x1e",
                    irreps_out="1x0e + 1x1o + 1x1e",
                    rngs=nnx.Rngs(0),
                )
            >>> output = tp(x1, x2)
            >>> output.irreps
            1x0e+1x1o+1x1e

        Indexed weights (per-species)::

            >>> tp = FullyConnectedTensorProduct(
                    irreps_in1="1x0e + 1x1o",
                    irreps_in2="1x0e + 1x1e",
                    irreps_out="1x0e + 1x1o",
                    num_indexed_weights=4,  # e.g., 4 species
                    rngs=nnx.Rngs(0),
                )
            >>> species_idx = jnp.array([0, 1, 2, 0])  # shape (4,)
            >>> x1_batch = e3nn.normal("1x0e + 1x1o", (4,))  # shape (4, irreps_dim)
            >>> x2_batch = e3nn.normal("1x0e + 1x1e", (4,))
            >>> output = tp(species_idx, x1_batch, x2_batch)
    """

    def __init__(
        self,
        *,
        irreps_in1: e3nn.Irreps,
        irreps_in2: e3nn.Irreps,
        irreps_out: e3nn.Irreps,
        irrep_normalization: Optional[str] = None,
        path_normalization: Optional[Union[str, float]] = None,
        gradient_normalization: Optional[Union[str, float]] = None,
        num_indexed_weights: Optional[int] = None,
        input_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.irreps_in1: e3nn.Irreps = e3nn.Irreps(irreps_in1)
        self.irreps_in2: e3nn.Irreps = e3nn.Irreps(irreps_in2)
        self.irreps_out: e3nn.Irreps = e3nn.Irreps(irreps_out)
        self.num_indexed_weights: Optional[int] = num_indexed_weights
        self._input_dtype: jnp.dtype = input_dtype

        self.gradient_normalization: float = _get_gradient_normalization(
            gradient_normalization
        )

        # Create the functional tensor product
        self._tp: FunctionalFullyConnectedTensorProduct = FunctionalFullyConnectedTensorProduct(
            self.irreps_in1,
            self.irreps_in2,
            self.irreps_out,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            gradient_normalization=gradient_normalization,
        )

        # Initialize weights
        key = rngs.params()
        self._init_weights(key)

    def _init_weights(self, key: jax.Array):
        """Initialize weights for the tensor product as nnx.Param."""
        for idx, ins in enumerate(self._tp.instructions):
            weight_key, key = jax.random.split(key)

            # Build descriptive name based on instruction
            name = (
                f"w[{ins.i_in1},{ins.i_in2},{ins.i_out}] "
                f"{self.irreps_in1[ins.i_in1]},"
                f"{self.irreps_in2[ins.i_in2]},"
                f"{self.irreps_out[ins.i_out]}"
            )

            # Sanitize name for attribute
            attr_name = self._sanitize_name(name, idx)

            # Determine weight shape
            weight_shape = ins.path_shape
            if self.num_indexed_weights is not None:
                weight_shape = (self.num_indexed_weights,) + ins.path_shape

            # Initialize with proper scaling
            weight_std = ins.weight_std if hasattr(ins, 'weight_std') else 1.0
            weight_value = weight_std * jax.random.normal(
                weight_key,
                weight_shape,
                self._input_dtype,
            )

            # Store as nnx.Param
            setattr(self, attr_name, nnx.Param(weight_value))

        # Store mapping from indices to attribute names
        self._weight_attr_names: list = self._build_attr_name_list()

    @staticmethod
    def _sanitize_name(name: str, idx: int) -> str:
        """Convert weight name to valid Python attribute name."""
        sanitized = name.replace("[", "_").replace("]", "_")
        sanitized = sanitized.replace(",", "_").replace(" ", "_")
        sanitized = sanitized.replace(".", "_")
        while "__" in sanitized:
            sanitized = sanitized.replace("__", "_")
        sanitized = sanitized.strip("_")
        return f"tp_weight_{idx}_{sanitized}"

    def _build_attr_name_list(self) -> list:
        """Build list of attribute names for weights in instruction order."""
        attr_names = []
        for idx, ins in enumerate(self._tp.instructions):
            name = (
                f"w[{ins.i_in1},{ins.i_in2},{ins.i_out}] "
                f"{self.irreps_in1[ins.i_in1]},"
                f"{self.irreps_in2[ins.i_in2]},"
                f"{self.irreps_out[ins.i_out]}"
            )
            attr_names.append(self._sanitize_name(name, idx))
        return attr_names

    def _get_weights(self) -> list:
        """Get list of weight arrays in instruction order."""
        return [getattr(self, attr_name).value for attr_name in self._weight_attr_names]

    def __call__(
        self,
        input1_or_indices: Union[e3nn.IrrepsArray, jax.Array],
        input2_or_input1: Union[e3nn.IrrepsArray, jax.Array],
        input2_or_none: Optional[e3nn.IrrepsArray] = None,
    ) -> e3nn.IrrepsArray:
        """Apply the tensor product.

        Args:
            For vanilla mode (num_indexed_weights is None):
                input1 (IrrepsArray): First input irreps-array.
                input2 (IrrepsArray): Second input irreps-array.

            For indexed mode (num_indexed_weights is set):
                indices (jax.Array): Integer indices for selecting weights.
                input1 (IrrepsArray): First input irreps-array.
                input2 (IrrepsArray): Second input irreps-array.

        Returns:
            IrrepsArray: Output irreps-array from the tensor product.
        """
        if input2_or_none is None:
            # Vanilla mode: (input1, input2)
            indices = None
            input1 = e3nn.as_irreps_array(input1_or_indices)
            input2 = e3nn.as_irreps_array(input2_or_input1)
        else:
            # Indexed mode: (indices, input1, input2)
            indices = input1_or_indices
            input1 = e3nn.as_irreps_array(input2_or_input1)
            input2 = e3nn.as_irreps_array(input2_or_none)

        # Get weights
        weights = self._get_weights()

        if self.num_indexed_weights is not None:
            if indices is None:
                raise ValueError(
                    "Indices must be provided when num_indexed_weights is set."
                )
            # Index into weights: each weight has shape (num_indexed, *path_shape)
            # After indexing: shape becomes (..., *path_shape)
            weights = [w[indices] for w in weights]

            # Apply tensor product with vmap for batched inputs
            f = self._tp.left_right
            for _ in range(input1.ndim - 1):
                f = e3nn.utils.vmap(f)
            return f(weights, input1, input2)
        else:
            if indices is not None:
                raise ValueError(
                    "Indices should not be provided when num_indexed_weights is None."
                )
            # Vanilla mode: apply tensor product with vmap for batched inputs
            f = lambda x1, x2: self._tp.left_right(weights, x1, x2)
            for _ in range(input1.ndim - 1):
                f = e3nn.utils.vmap(f)
            return f(input1, input2)
