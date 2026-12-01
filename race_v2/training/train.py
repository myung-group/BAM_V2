"""Training script for the 3BPA benchmark with the ``race_v2`` RACE model.

Molecular (non-periodic) systems, single-node (one or more GPUs via JAX sharding).

Usage:
    python -m race_v2.training.train configs/base/race_v2_base_recipe.json

Config keys (in addition to the model hyper-parameters, see README):
    train_path, test_path | test_paths, valid_frac | valid_path (fixed validation file), atomic_numbers, atom_energies
    hidden_size (-> ``hidden_size * s2_irreps(lmax)``) or hidden_irreps
    loss_type        : "huber" | "nll" | "gauss_nll"          (default "huber")
    cov_mode         : "scalar6" | "irreps"                   (default "scalar6")
    x_mode           : "species" | "node_scalar" | "node_irreps" | "basis" (default "species");
                       "basis": x_i = Linear_t(A_i), A_i = layer-0 atomic basis, channelwise m (x) x per layer (review §11 C)
    update           : "gate" (default) | "linear"  (ungated body-ordered features, needs readout_mode "gated"; review §11 A)
                       | "bilinear" (linear update + channelwise bilinear term of the two channel halves, gain init 0.1)
                       | "bigate" / "bigate:<C>" (linear update + EquFlashV2 bilinear gate, C channels per operand, default 64)
    tp_channels      : null (default) | C_b: channel bottleneck, h_j contracted to C_b channels per irrep before the
                       edge tensor product of every layer (linear_2 expands back); stream.train.parts[i] may carry
                       "max_structures": N and "subset_seed": s for a fixed seeded subset of that part
    linear_rank      : null (default) | r: channel-mixing linears of every layer (linear_1/_m/_2) as rank-r products U V
    stress_split     : null (default, Huber per Voigt component) | {"w_p": 3, "w_s": 1}: w_p Huber(dp) + w_s Huber(|ds|_F)
    core_exclusion   : null (default) | {"table": [mindist JSONs] or {"Z1-Z2": A}, "cap": 0.5, "width": 0.1}: ML edges off inside
                       min(training min distance, cap (R_i+R_j)), unscaled ZBL beneath (no parameters)
    sobolev_decay    : null (default) | {"base": b, "s": s}: decoupled decay b (n/N)^(2s) of radial-MLP first-layer row n
    envelope_q       : null (default, C2 polynomial envelope) | q: edge envelopes (1 - (r/r_c)^p)^q, C^(q-1) at r_c
    short_repulsion  : null (default) | {"c": 1.0, "p": 6}: fixed ZBL stratum inside c (R_i + R_j) covalent radii,
                       polynomial cutoff of order p; trained with the model (short-range prior for diatomics / MD)
    message_norm     : "layer" (default, layer norm + 1/sqrt(avg_n_neighbors)) | "avg" (no norm, 1/avg_n_neighbors; §11 B)
    x64              : bool, train/evaluate in float64 (params and data cast; MACE/BOTNet 3BPA protocol)  (default false)
    energy_loss_per  : "atom" (default) | "structure" (energy loss on the total-energy residual, MACE Eq. 15)
    readout_species  : bool, per-species stratum readout weights (default false)
    residual         : "none" | "identity" | "identity_cum" | "chebyshev" | "neumann"  (default "none")
    layer_scale      : float, LayerScale init on layer increments (default off)
    stochastic_depth : float p_max, drop stratum t with prob p_max*t/(L-1) (needs residual)
    stochastic_depth_mode : "graph" (whole molecule, default) | "node" (per atom)
    deep_supervision : float, weight of partial-sum energy losses (default 0)
    stratum_decorrelation : float, weight of sum_{s<t} Corr(E_s,E_t)^2 penalty (default 0)
    noisy_nodes      : {"sigma": A, "weight": w}, denoising auxiliary task (adds noise_head)
    sam_rho          : float, sharpness-aware minimisation radius (default 0)
    lr_schedule      : "plateau" (default) | "cosine" (+ lr_warmup_epochs, lr_cosine_min_scale)
                       | "wsd" (+ lr_warmup_epochs, lr_decay_start_epoch, lr_cosine_min_scale: warmup, constant,
                         linear decay from lr_decay_start_epoch to n_epochs; 2026-11-15)
    lr_cosine_epochs : cosine only: length of the cosine in epochs (default n_epochs).  With lr_cooldown_from_epoch
                       the run can be continued from a checkpoint of a longer cosine run (2026-11-13).
    lr_cooldown_from_epoch: cosine only: from this epoch on, the LR factor decays linearly from its cosine value at
                       that epoch to lr_cosine_min_scale at n_epochs (warmup-stable-decay style cool-down of a
                       resumed run; e.g. a 70-epoch cosine run resumed at epoch 40 with n_epochs 50)  (default none)
    swa_start_epoch  : int, average raw params from this epoch on; final eval/summary = SWA
    boltzmann_tilt   : {"T_prime": K, "w_max": x}, per-frame weight exp((E-Emin)/kT') capped
    layer_lmax       : [l_0..l_{L-1}] per-layer max l of new stratum information
    layer_cutoff     : [r_0..r_{L-1}] per-layer message cutoff (A)
    radial_species_scale / radial_slater : species-pair radial transform (bool)
    embed_mode       : "onehot" (default) | "descriptor" | "both"; species embedding from a fixed
                       per-element descriptor (valence-shell <r>, eigenvalue, occupation per l from
                       atomic_shells.json + covalent radius), shared over elements
    descriptor_source: "both" (default) | "shells" | "radii"   (what goes into the descriptor)
    radial_shells    : bool, shell-pair Slater envelopes exp(-r/(rho_a(i)+rho_b(j))) as extra radial channels
    radial_shell_scale: bool, learnable per-shell-pair length scale on the envelopes (init 1)  (default false)
    in_layer_order   : 1 | 2 | 3; 2 adds the in-layer symmetric square m(x)m (BRACE-2), 3 the MACE
                       symmetric contraction (degrees 2,3, species weights; review §11.11)  (default 1)
    in_layer_order_layers : null (all layers) | n, only the first n layers use in_layer_order (default null)
    sym_contraction  : bool, use the symmetric-contraction path also for in_layer_order 2  (default false)
    radial_species_mix : null | "neighbor" | "pair"; per-layer linear mix of the radial channels by the
                       sender species (GRACE W_n(mu_j), review §12.3) or the species pair (default null)
    x_norm           : null | "rms" | "hill" | "spectral"; bound the basis factor x_i before the
                       product: per-node RMS / RMS + learned degree gate / per-block operator-norm
                       normalisation of the x projection (review §12.3, §12.5)          (default null)
    feature_norm     : null | "rms"; per-node RMS normalisation of the features passed to the next
                       layer                                                            (default null)
    tie_operator     : bool, layers 1.. share one operator and x projection (own readouts); with
                       residual "chebyshev" the strata are T_t(M) u_0 (review §12.4)    (default false)
    bond_order       : null | "power" | "log"; homogeneous bond-order scale stratum
                       -s_Z phi(b_i)(1 + g(shape)), b_i the second-moment width (review §12.7) (default null)
    bond_order_p     : null (learned exponent, init 1) | float (fixed)                   (default null)
    bond_order_shape : bool, shape factor (1 + g(q_i)) on the bond-order term          (default true)
    sym_init_scale   : float, init of the per-degree gain of the contraction terms       (default 0.1)
    sym_target       : "features" (product enters the next layer, MACE-like) | "readout" (product
                       feeds only the stratum energy; features stay nu=1)                 (default "features")
    node_weight      : {"mode": "strain"|"force", "alpha": a, "scale": s, "cap": c} per-atom force-loss
                       weight 1 + a*min(x/s, c) (x = bond strain [A] or |F_ref| [eV/A]), mean 1  (default null)
    force_encoding   : bool, DeNS force encoding for the noisy_nodes denoising task (review §11.17): the
                       denoising pass receives Linear(F_ref) as a 1o input block; energy pass gets zeros (default false)
    dens             : faithful DeNS (docs/RACE_DeNS_audit_2026-10-29.md), replaces noisy_nodes / force_encoding:
                       {"p": 0.25, "r": 0.25, "sigma": 0.05, "weight": w0, "decay": "linear"|"none",
                        "noisy_ef": true}  graphs picked with p, their atoms corrupted with r; additive l<=3
                       force encoding after layer 0 and gated-MLP noise head (RACE dens); L2MAE noise loss with
                       weight w0 (1 - epoch/n_epochs); noisy_ef true = one pass on the corrupted structure (energy
                       vs clean label, forces on uncorrupted atoms), false = clean pass + extra noisy pass for the
                       noise loss only                                                     (default null)
    global_batch_size: graphs per optimizer step, split over the devices (overrides batch_size =
                       graphs per device; multi-GPU / multi-node data parallel, review §13)   (default null)
    report_final_ema : bool, also evaluate the final-epoch EMA parameters (summary 'final_ema') (default false)
    soap_impl        : "reference" (per-leaf race_v2/training/soap_optax.py) | "grouped" (race_v2/training/soap_grouped.py:
                       same maths, same-shape leaves batched; opt_state layout differs)  (default "reference")
    soap_orth        : "householder" | "cholqr" (grouped only; regularised shifted CholeskyQR3)  (default householder)
    matmul_precision : null | "highest" | "high" | "default": jax_default_matmul_precision (float32 runs: "highest"
                       disables TF32)                                                          (default null)
    soap_species_adam: bool | "any_axis" (grouped only): species-indexed parameter tables (leading dim = n_species;
                       "any_axis": n_species on any axis, use it when atomic_numbers contains elements that are
                       absent from the data, so that their entries stay untouched) are updated by Adam (same
                       b1 / b2 / eps) instead of SOAP                                          (default false)
    soap_state_dtype : null | "float64" (grouped only): SOAP moments / factors / eigenbases in float64 while the
                       model runs in float32 (turns on jax_enable_x64; params and data stay float32)  (default null)
    soap_distributed_refresh : bool (grouped only, several devices): the QRs of the basis refresh are split over
                       the devices and all-gathered (same maths; every device otherwise repeats all of them) (default false)
    gauge_refit      : bool, after training refit the per-atom energy shift in closed form on the training
                       split (least squares of the energy residuals; forces are unchanged: the force-null
                       gauge direction, VarPro), report test metrics as summary 'gauge' and write
                       <ckpt>.gauge.pkl (review §13, literature sweep 2)                        (default false)
    x_readout        : "mlp" (default) | "off" | "layer0" | "linear"  per-layer x readout energy (review §11.16)
    x_readout_norm   : bool, layer norm on the x readout input                                 (default true)
    x_readout_norm_eps: float e0, soft readout norm x / sqrt(ms + e0^2) (2026-11-15)          (default none: 1e-6)
    f_readout        : bool, per-layer readout of the layer input features                      (default true)
    radial_prior     : {"type": "algebraic"|"exponential"|"gaussian", "sigma": s, "p": p} regularity prior:
                       Bessel channel n rescaled by 1/gamma(n) (review §11.15)                (default null)
                       ("sigma" may be a per-layer list)
    angular_prior    : {"sigma_l": s} Y_l scaled by exp(-s^2 l^2) (angular regularity prior)  (default null)
    radial_l2        : float, L2 on the radial MLP first-layer weights (with radial_prior = Tikhonov
                       prior gamma(n)^2 c_n^2)                                                (default 0)
    taylor_consistency: {"weight": w, "eps": A, "k2": 0.5} PICPS Taylor-consistency loss between the
                       model's E(S+d) and its own Taylor estimate (no labels; 2nd forward per step) (default null)
    taylor_aug       : {"n": k, "delta": A} add k displaced copies per training frame with first-order
                       Taylor energies E - F.d (energy-only, no DFT; review §11.14)        (default null)
    init_params_from : checkpoint path; start from its EMA params with a fresh optimiser (stage-two
                       fine-tune: set learning_rate / energy_weight / n_epochs for the stage)  (default null)
    train_only       : regex or list of regexes on the parameter paths (jax keystr, printed in the log); leaves
                       matching none are frozen: zero gradient and update, EMA untouched (frozen trunk with
                       init_params_from).  Row-level freezing inside a table is not available.  (default null)
    init_from_ema    : bool, use the EMA (true) or raw params of that checkpoint              (default true)
    x_basis_lmax     : int|null, x_mode "basis": keep only l <= lmax of the atomic basis A_i (0 = scalar
                       density gating only)                                                   (default null)
    x_basis_layers   : [i, ...]|null, x_mode "basis": layers that use A_i; the others use the per-species
                       x (v7_ab behaviour)                                                     (default null)
    shell_sk_gate    : bool, Slater-Koster (a,b,l) selection-rule gate on Y_l (needs radial_shells) (default false)
    strata_resum     : null | "aitken", geometric-tail resummation stratum (lambda init 0)   (default null)
    pair_repulsion   : false | true (learnable Born–Mayer stratum) | "zbl" (fixed ZBL universal repulsion) | "uff" (fixed UFF exp-6
                       repulsive part, Rappé 1992 constants); pair_repulsion_scale,
                       pair_repulsion_switch = c -> non-bonded only, switch at c (R_i + R_j) covalent radii,
                       pair_repulsion_switch_width w (A, default 0.1))
    radial_gaussians : {"n": K, "r_min": A, "r_max": A, "width": A} Gaussian radial channels near the bond lengths
    hidden_irreps    : explicit irreps string (e.g. full parity); default hidden_size*s2_irreps(lmax)
    beta_nll         : beta for beta-NLL (gauss_nll only)     (default 0.0)
    model            : "RACE" (default) | "RACE_LR" (+ charge equilibration and long-range electrostatics,
                       models/race_lr.py; options in "long_range": ewald_alpha, ewald_n_real, ewald_n_recip, head_hidden,
                       chi_scale, hard_init) | "Nequip"
    total_charge_key : extxyz info key of the total charge per structure (RACE_LR; default none = neutral)
    fragment_key     : per-atom integer array of fragment ids (e.g. "is_ligand"); with "fragment_charges_key" (info list
                       of the fragment charges, default "fragment_charges") and "n_fragments" (default 2), RACE_LR
                       constrains the total charge of every fragment (no charge flow between fragments; default none)
    total_spin_key   : extxyz info key of the spin multiplicity 2S+1 (RACE_LR charge/spin embedding; default none)
    task             : task index of the structures = row of the RACE_LR task table (long_range.n_tasks): an int
                       (every structure of this config, test sets included) or a str (info key with the index per
                       structure, for mixed datasets; missing = 0).  Default none = task 0.
    charge_label_key : extxyz per-atom array of reference charges, e.g. "hirshfeld_charges" (RACE_LR; default none)
    dipole_weight    : weight of the graph-dipole loss (RACE_POLAR; stream option "dipole": true; (e A)^2; default 0)
    polar            : options of "model": "RACE_POLAR" (Thole-type polarizable electrostatics; race_v2/models/thole.py
                       POLAR_DEFAULTS, models/race_polar.py).  For periodic stream data the reciprocal-space budget
                       (max_cell_length, max_cell_volume) is taken from the size tables.
    charge_weight    : weight of the charge loss mean_i (q_i - q_ref_i)^2 in e^2 (needs charge_label_key; default 0 =
                       latent charges, no charge labels used)
    charge_label_optional : bool, data_format "stream" only: a structure without charge_label_key gets NaN labels and
                       is left out of the charge loss (it still trains energy and forces); default false = error
    graph_cache      : pickle cache of the graphs next to each xyz (default true); false recomputes the neighbour
                       lists at start and writes nothing (disk = the xyz files only)
    graph_workers    : processes for the neighbour searches (default 1; 0 = CPUs of the Slurm task, <= 64)
    data_format      : "xyz" (default: graphs built once, pickle-cached, held in memory) | "stream" (no graphs on disk
                       or in memory: worker processes read the structures and build the graphs every step; for
                       OMol25 / OMat24 scale; docs/stream_loader_design.md, docs/HANDOFF_stream_loader.md on branch racev2).  Options in
                       "stream":
                         train / valid: ["extxyz:<file>" | "aselmdb:<file or dir>", ...] or {"sources": [...],
                                  "sizes": <size-table dir> (default <log dir>/stream_sizes_<split>, made at start by
                                  process 0 if missing), "max_structures": N (valid: fixed seeded subset per pass)}
                         test: {name: same as valid}
                         workers (8, per process), eval_workers (workers // 2), mix_blocks (16: rows of 16
                         consecutive blocks shuffled together, so a batch is not one block), n_buckets (1), graphs_per_pack
                         (batch_size), pack_max_graphs (4 * graphs_per_pack), block_rows (128), steps_per_epoch
                         (default one data epoch; epochs are then virtual), stats_sample (2000), seed (seed)
                       The fixed batch shapes come from the size table (one compilation per bucket).  Total charge /
                       spin / fragments / charge labels are carried as in the xyz path.  Not with: valid_frac,
                       boltzmann_tilt, node_weight, taylor_aug, e0_mode "regression", train_path (gauge_refit
                       uses a seeded training subset of stream.gauge_structures, default 20000).
                       Neighbour list: BAM_NEIGHBORS=vesin (environment) is much faster for periodic cells.
                       Multi-dataset training (2026-11-11; docs/HANDOFF_multidataset_thole.md on branch racev2): a source may be a
                       dict {"path": "aselmdb:<dir>", "name", "max_frames_per_shard", "subset_seed", "meta_dir",
                       "task", "task_rules", "energy_key", "charge_label_key", "charge_label_scale", "dipole"}
                       (race_v2/data/stream_io.py module docstring), with the stream options
                         mixed (false): periodic and open-boundary structures in one batch (globals 'pbc',
                                  'stress_w'; needs "periodic": true), dipole (false): dipole labels,
                         atom_energies_by_task: {task: E0 file | list | {Z: E0}} (default: atom_energies)
    pad_mode         : "bucket" (default) | "fixed" (one padded shape; pad_nodes, pad_edges, pack_max_graphs);
                       fixed also writes sizes_<split>.tsv (index, n_atoms, n_edges) next to log_file
    use_dataset_stats: init shift/scale/avg_n_neighbors from the training set
                                                              (default false)
    e0_mode          : "isolated" | "regression"              (default "isolated")
    periodic         : bool, periodic cells (graphs built with image shifts Sij, cell, volume; the loss stays
                       energy + forces unless stress_loss)                                     (default false)
    stress_loss      : bool, add the stress term (stress_weight, eV/A^3, ASE sign/Voigt order) to the loss and
                       report stress metrics; needs periodic and a 'stress' global in the data (default false)
    e0_rank_deficient: "reference" (default) | "minnorm"; with e0_mode "regression" and a rank-deficient
                       composition matrix (single stoichiometry) keep the reference E0 (per-species values
                       are not identifiable) or use the old minimum-norm split
    loss_schedule    : [{"until_epoch": N, "energy_weight": .., "force_weight": ..}, ...]
    grad_clip        : global-norm clip (null disables)       (default 1.0)
    restart          : resume from the newer of ckpt_name (best validation) and <ckpt>.last.pkl (written every
                       ckpt_last_every epochs and at the end: params, EMA, optimiser / schedule state, step,
                       best_val_loss); the data-loader RNG is advanced to the resumed epoch and the loss log
                       is appended, so a resumed run continues the uninterrupted one       (default false)
    ckpt_last_every  : epochs between <ckpt>.last.pkl saves (0 = never)          (default 25)
    eval_test_every  : epochs between test-set evaluations    (default 100)
    log_config       : columns of the epoch table, written by the Logger of BAM-torch (v1) (training/logger.py) to
                       log_file and to stdout.  Default (the BAM-torch table) {"step": ["date", "epoch"],
                       "train": ["loss", "loss_e", "loss_f"], "valid": ["loss", "loss_e", "loss_f"], "lr": ["lr"]}.
                       More columns: step "time(s)" (of the epoch); train "aux", "grad" (mean gradient norm);
                       valid "loss_s" (with stress_loss), "E_RMSE", "E_MAE" (total energy, meV), "F_RMSE", "F_MAE"
                       (meV/A).  loss = weighted sum, loss_e / loss_f / loss_s = the unweighted terms
    log_length       : "simple" (5 significant digits, default) | "precise" (10); old name log_precision
"""

from typing import Dict, Any, List
import jax
import jax.numpy as jnp
from flax import nnx
import optax
import time
import numpy as np
from pathlib import Path
import json
import math
import sys
import functools
import os

from race_v2.data.loaders import (BucketedDataLoader, MultiDeviceDataLoader, setup_mesh, default_collate_fn,
                                 fixed_collate_fn, to_host)
from race_v2.training.distributed import init_distributed
from race_v2.data.xyz_graphs import (
    load_xyz_graphs, load_frames, fit_e0, compute_dataset_stats, species_counts, e0_rank,
    split_train_valid, GraphListDataset, atomic_numbers_to_indices,
)
from race_v2.models.nequip import Nequip
from race_v2.training.logger import Logger, date
from race_v2.models.race import RACE
from race_v2.training.utils import (
    replicate,
    replicate_pytree,
    unreplicate_pytree,
    make_sharded_train_step,
    make_sharded_evaluate_step,
    evaluate_sharded,
    save_checkpoint,
    load_checkpoint,
    gauge_shift_params,
)

jax.config.update("jax_enable_x64", False)

# 3BPA defaults: H, C, N, O
DEFAULT_ATOMIC_NUMBERS = [1, 6, 7, 8]
DEFAULT_ATOM_ENERGIES = [
    -13.587222780835477,
    -1029.4889999855063,
    -1484.9814568572233,
    -2041.9816003861047,
]


def fragments_of(cfg: Dict):
    """(fragment array key, fragment charges info key, n_fragments) for RACE_LR per-fragment charge constraints, or
    None.  cfg "fragment_key" (e.g. "is_ligand"), "fragment_charges_key" (default "fragment_charges"),
    "n_fragments" (default 2)."""
    fk = cfg.get('fragment_key')
    if not fk:
        return None
    return (fk, cfg.get('fragment_charges_key', 'fragment_charges'), int(cfg.get('n_fragments', 2)))


def _get(cfg: Dict, key: str, default: Any = None) -> Any:
    v = cfg.get(key, default)
    return default if v is None else v


# =============================================================================
# Loss-weight schedule
# =============================================================================

# Covalent radii (Cordero et al. 2008), A; initial per-species radii for radial_species_scale
COVALENT_RADII = {1: 0.31, 2: 0.28, 3: 1.28, 4: 0.96, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
                  10: 0.58, 11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02,
                  18: 1.06, 19: 2.03, 20: 1.76, 21: 1.70, 22: 1.60, 23: 1.53, 24: 1.39, 25: 1.39,
                  26: 1.32, 27: 1.26, 28: 1.24, 29: 1.32, 30: 1.22, 31: 1.22, 32: 1.20, 33: 1.19,
                  34: 1.20, 35: 1.20, 36: 1.16, 53: 1.39,
                  # completed to Z = 96 (Cordero et al. 2008) for the element descriptor, 2026-10-27
                  37: 2.20, 38: 1.95, 39: 1.90, 40: 1.75, 41: 1.64, 42: 1.54, 43: 1.47, 44: 1.46, 45: 1.42,
                  46: 1.39, 47: 1.45, 48: 1.44, 49: 1.42, 50: 1.39, 51: 1.39, 52: 1.38, 54: 1.40, 55: 2.44,
                  56: 2.15, 57: 2.07, 58: 2.04, 59: 2.03, 60: 2.01, 61: 1.99, 62: 1.98, 63: 1.98, 64: 1.96,
                  65: 1.94, 66: 1.92, 67: 1.92, 68: 1.89, 69: 1.90, 70: 1.87, 71: 1.87, 72: 1.75, 73: 1.70,
                  74: 1.62, 75: 1.51, 76: 1.44, 77: 1.41, 78: 1.36, 79: 1.36, 80: 1.32, 81: 1.45, 82: 1.46,
                  83: 1.48, 84: 1.40, 85: 1.50, 86: 1.50, 87: 2.60, 88: 2.21, 89: 2.15, 90: 2.06, 91: 2.00,
                  92: 1.96, 93: 1.90, 94: 1.87, 95: 1.80, 96: 1.69}

# Valence-shell table from the spherical LDA atom solver (race_v2/models/atomic_shells.py)
SHELL_TABLE_PATH = Path(__file__).resolve().parent.parent / 'models' / 'atomic_shells.json'
BOHR_A = 0.529177210903
SHELL_L = "spdf"


def _shell_table() -> Dict:
    return json.load(open(SHELL_TABLE_PATH))


def _descriptor_row(entry: Dict, z: int, source: str) -> List[float]:
    row: List[float] = []
    if source in ("shells", "both"):
        for l, name in enumerate(SHELL_L):
            sh = entry["shells"][name]
            if sh is None:
                row += [0.0, 0.0, 0.0, 0.0]
            else:
                row += [1.0, math.log(sh["r_mean"] * BOHR_A), math.log(-sh["eps"]), sh["occ"] / (2.0 * (2 * l + 1))]
        row.append(entry["n_valence"] / 18.0)
    if source in ("radii", "both"):
        row.append(COVALENT_RADII[z])
    return row


def element_descriptors(atomic_numbers, source: str = "both") -> List[List[float]]:
    """Fixed per-element descriptor rows for ``embed_mode`` != "onehot": per l (s, p, d, f) of the
    outermost occupied shell [present, log <r>/A, log(-eps/Ha), occupation fraction], the valence
    electron count, and the covalent radius; standardised with the mean / std over Z = 1..94 so the
    rows do not depend on which species a run uses."""
    if source not in ("shells", "radii", "both"):
        raise ValueError(f"descriptor_source must be 'shells', 'radii' or 'both', got {source!r}")
    table = _shell_table()
    all_rows = np.array([_descriptor_row(table[str(z)], z, source) for z in range(1, 95)], dtype=np.float64)
    mu, sd = all_rows.mean(0), all_rows.std(0) + 1e-8
    return [((np.array(_descriptor_row(table[str(int(z))], int(z), source)) - mu) / sd).tolist()
            for z in atomic_numbers]


def _radial_gaussians(spec):
    """Config {"n", "r_min", "r_max", "width"} (or explicit {"centers", "width"}) -> model dict."""
    if spec is None:
        return None
    if "centers" in spec:
        return {"centers": [float(c) for c in spec["centers"]], "width": float(spec["width"])}
    centers = np.linspace(float(spec.get("r_min", 0.9)), float(spec.get("r_max", 2.3)), int(spec.get("n", 8)))
    return {"centers": centers.tolist(), "width": float(spec.get("width", 0.15))}


def element_shell_radii(atomic_numbers) -> List[List[float]]:
    """(n_species, 4): <r> in A of the outermost occupied s, p, d, f shell (0 = shell absent)."""
    table = _shell_table()
    out = []
    for z in atomic_numbers:
        sh = table[str(int(z))]["shells"]
        out.append([0.0 if sh[name] is None else sh[name]["r_mean"] * BOHR_A for name in SHELL_L])
    return out


def loss_weights_for_epoch(cfg: Dict, epoch: int) -> Dict[str, float]:
    """Return {energy_weight, force_weight, stress_weight} for a 0-based epoch.

    ``loss_schedule`` is a list of stages, each with ``until_epoch`` (exclusive,
    may be omitted for the last stage) and optional weights; missing weights
    fall back to the global ``energy_weight``/``force_weight``/``stress_weight``.
    """
    base = {
        'energy_weight': float(_get(cfg, 'energy_weight', 1.0)),
        'force_weight': float(_get(cfg, 'force_weight', 1.0)),
        'stress_weight': float(_get(cfg, 'stress_weight', 1.0)),
    }
    sched = _get(cfg, 'loss_schedule', None)
    if not sched:
        return base
    for stage in sched:
        until = stage.get('until_epoch', None)
        if until is None or epoch < until:
            out = dict(base)
            for k in base:
                if k in stage:
                    out[k] = float(stage[k])
            return out
    # past the last stage: keep the last stage's weights
    out = dict(base)
    for k in base:
        if k in sched[-1]:
            out[k] = float(sched[-1][k])
    return out


# =============================================================================
# Data
# =============================================================================

def _graph_workers(cfg: Dict) -> int:
    """graph_workers: processes for the neighbour searches (0 = the CPUs of this Slurm task, at most 64)."""
    import os
    w = int(_get(cfg, 'graph_workers', 1))
    if w == 0:
        w = min(64, int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or len(os.sched_getaffinity(0)))
    return max(1, w)


def build_datasets(cfg: Dict, fout):
    atomic_numbers = list(_get(cfg, 'atomic_numbers', DEFAULT_ATOMIC_NUMBERS))
    atom_indices = atomic_numbers_to_indices(atomic_numbers)
    cutoff = float(_get(cfg, 'cutoff', 5.0))
    train_path = Path(_get(cfg, 'train_path', 'dataset_3BPA/train_300K.xyz'))

    train_frames = load_frames(train_path)
    ref_e0 = np.asarray(_get(cfg, 'atom_energies', DEFAULT_ATOM_ENERGIES), dtype=np.float64)
    e0_mode = _get(cfg, 'e0_mode', 'isolated')
    e0_info = {}
    if e0_mode == 'regression':
        # Per-species E0 are identifiable only if the composition matrix has full rank.  3BPA has
        # one stoichiometry (rank 1): then the reference isolated-atom E0 are kept and the
        # identifiable per-frame offset goes to the model shift (e0_rank_deficient "reference"),
        # unless "minnorm" asks for the old minimum-norm split (arbitrary per species).
        atom_energies = fit_e0(train_frames, atom_indices, reference_e0=ref_e0,
                               on_rank_deficient=_get(cfg, 'e0_rank_deficient', 'reference'), info=e0_info)
        print(f"E0 (regression): composition rank {e0_info['rank']}/{e0_info['n_species']}, "
              f"{e0_info['action']}; per-atom offset of the targets {e0_info['per_atom_offset']:.4f} eV/atom; "
              f"delta vs isolated: {np.array2string(atom_energies - ref_e0, precision=4)}", file=fout)
    elif e0_mode == 'isolated':
        atom_energies = ref_e0
        counts_tmp = species_counts(train_frames, atom_indices)
        _rk, _n_present = e0_rank(counts_tmp), int((counts_tmp.sum(0) > 0).sum())
        _msg = ('per-species E0 identifiable' if _rk == counts_tmp.shape[1]
                else f'per-species E0 identifiable for the {_n_present} elements present in the training split; '
                     f'{counts_tmp.shape[1] - _n_present} elements of atomic_numbers are absent' if _rk == _n_present
                else 'too few stoichiometries: only the per-frame offset is identifiable')
        print(f"E0 (isolated-atom reference): composition rank {_rk}/{counts_tmp.shape[1]} ({_msg})", file=fout)
    else:
        raise ValueError(f"unknown e0_mode {e0_mode!r}")
    atom_energies = [float(x) for x in atom_energies]

    # graph_cache false: no pickle cache (neighbour lists recomputed at start, graph_workers processes)
    gl = dict(use_cache=bool(_get(cfg, 'graph_cache', True)), n_workers=_graph_workers(cfg),
              charge_key=_get(cfg, 'total_charge_key', None), charge_label_key=_get(cfg, 'charge_label_key', None),
              spin_key=_get(cfg, 'total_spin_key', None), fragments=fragments_of(cfg), task=_get(cfg, 'task', None))
    all_graphs = load_xyz_graphs(train_path, atomic_numbers, atom_energies, cutoff,
                                  frames=train_frames, **gl)
    if not bool(_get(cfg, 'periodic', False)) and any('cell' in g.globals for g in all_graphs[:1000]):
        # periodic graphs (pbc in the xyz) with a molecular model ignore the image shifts and the cell: stop
        raise ValueError(f"{train_path} holds periodic structures (pbc) but the config has periodic false; "
                         "set \"periodic\": true")
    valid_path = _get(cfg, 'valid_path', None)
    if valid_path:
        # fixed validation file (benchmark split); every frame of train_path is used for training
        train_graphs = all_graphs
        valid_graphs = load_xyz_graphs(valid_path, atomic_numbers, atom_energies, cutoff, **gl)
    else:
        train_graphs, valid_graphs = split_train_valid(
            all_graphs, float(_get(cfg, 'valid_frac', 0.1)), seed=int(_get(cfg, 'split_seed', 42))
        )

    test_paths = _get(cfg, 'test_paths', None)
    if test_paths is None:
        tp = _get(cfg, 'test_path', None)
        test_paths = [tp] if tp else []
    test_sets = {
        Path(p).stem: GraphListDataset(load_xyz_graphs(p, atomic_numbers, atom_energies, cutoff, **gl))
        for p in test_paths
    }

    stats = compute_dataset_stats(train_graphs, n_species=len(atomic_numbers))
    print("Training-set statistics:", file=fout)
    print(f"  n_graphs={stats['n_graphs']} n_atoms={int(stats['n_atoms'])} "
          f"avg_n_neighbors={stats['avg_n_neighbors']:.3f}", file=fout)
    print(f"  per-atom energy mean (shift_raw) = {stats['shift_raw']:.6f} eV/atom", file=fout)
    print(f"  force RMS (scale)                = {stats['scale']:.6f} eV/A", file=fout)
    print(f"  residual E0 (lstsq)              = "
          f"{np.array2string(stats['e0_residual'], precision=4)}", file=fout)

    return (atomic_numbers, atom_energies, GraphListDataset(train_graphs),
            GraphListDataset(valid_graphs), test_sets, stats)


def _polar_config(cfg: Dict, stats: Dict) -> Dict:
    """cfg "polar" for RACE_POLAR, completed from the data: the largest cell (stream size tables) sizes the
    reciprocal sums, and a mixed stream switches the open-boundary pair sums on.  The values taken from the data are
    written to <ckpt_name>.polar.json, which the tools that rebuild the model without the training data
    (predict.py, eval_sets.py, dump_frame_errors.py) read back."""
    polar = dict(_get(cfg, 'polar', {}) or {})
    side = Path(str(_get(cfg, 'ckpt_name', 'ckpt.pkl')) + '.polar.json')
    periodic = bool(_get(cfg, 'periodic', False))
    derived = {}
    if periodic and not (polar.get('k_grid') and polar.get('n_k')):
        for k in ('max_cell_length', 'max_cell_volume'):
            if not polar.get(k) and stats.get(k):
                derived[k] = stats[k]
    if polar.get('open_boundary', 'auto') == 'auto' and stats.get('has_open_boundary') is not None:
        derived['open_boundary'] = bool(stats['has_open_boundary']) or not periodic
    if polar.get('charge_transfer', 'none') == 'contact' and 'contact_eps' not in polar:
        # conductance of a full contact = 1 / eps: float32 loses that many digits in the group solve
        polar['contact_eps'] = 1e-6 if _get(cfg, 'x64', False) else 1e-3
    if derived:
        polar.update(derived)
        if jax.process_index() == 0 and side.parent.is_dir():
            json.dump(derived, open(side, 'w'), indent=1)
    elif side.exists():
        polar.update({k: v for k, v in json.load(open(side)).items() if not polar.get(k) or k == 'open_boundary'})
    return polar


def _stream_split(v) -> Dict:
    if isinstance(v, str):
        return {'sources': [v]}
    if isinstance(v, (list, tuple)):
        return {'sources': list(v)}
    return dict(v)


def _stream_table(spec: Dict, name: str, cutoff: float, workers: int, log_dir: Path, rank0: bool):
    """Size table of one split: read, or made by process 0 (size pass) when missing; refuses a stale table."""
    from race_v2.data import stream_io as S, stream_plan as SP
    d = Path(spec.get('sizes') or (log_dir / f'stream_sizes_{name}'))
    if rank0 and not (d / 'sizes_meta.json').exists():
        S.size_pass(list(spec['sources']), cutoff, d, workers=workers, block=256)
    _barrier(f'stream_sizes_{name}')
    meta = json.load(open(d / 'sizes_meta.json'))
    have = [x['spec'] for x in meta['sources']]
    if have != list(spec['sources']):
        raise ValueError(f"{d}: size table of {have}, config asks for {spec['sources']} (delete it or set 'sizes')")
    # the neighbour backend (meta 'neighbors') may differ from this run's: the pair sets are the same, and every
    # structure's edge count is checked against the table when its graph is built (stream_data.StreamLoader._graphs)
    return SP.load_size_table(d, cutoff), d


def _stream_parts(parts, cutoff: float, workers: int, log_dir: Path, rank0: bool, fout):
    """stream.train = {"parts": [{"sources": [...], "sizes": dir, "repeat": r}, ...]}: one size table per part, merged
    into one training table in which every row of part i appears repeat_i times per data epoch (e.g. MPtrj x8 +
    sAlex x1 for fine-tuning).  Every copy gets its own file indices (the file list repeats the same paths), so the
    copies of a structure fall into different read blocks and are spread over the data epoch by the block shuffle of
    stream_plan.plan_data_epoch; with one shared file index the copies sort next to each other ((file, key) order)
    and land in the same block, i.e. a structure was seen `repeat` times within a few steps (racev2 8922d40)."""
    cols = {'n_atoms': [], 'n_edges': [], 'file': [], 'key': [], 'cell': []}
    files, kinds, sources, src_meta, file_source, dirs, part_meta = [], [], [], [], [], [], []
    # "energy_loss": false on a part (2026-11-22, OMat24 replay): its structures train forces and stress only; every
    # training source then carries the source option energy_w (0 or 1) -> globals['energy_w'] (stream_io.graph_arrays)
    e_off = [i for i, p in enumerate(parts) if isinstance(p, dict) and p.get('energy_loss', True) is False]
    for i, p in enumerate(parts):
        spec = _stream_split(p)
        rep = int(spec.get('repeat', 1))
        if rep < 1:
            raise ValueError(f"stream.train.parts[{i}]: repeat must be >= 1, got {rep}")
        t, d = _stream_table(spec, f'train{i}', cutoff, workers, log_dir, rank0)
        nmax = spec.get('max_structures')
        if nmax and len(t['n_atoms']) > int(nmax):
            # fixed seeded subset of the part (small-data runs); same rows on every process and every restart
            rows = np.sort(np.random.default_rng(int(spec.get('subset_seed', 0))).choice(
                len(t['n_atoms']), int(nmax), replace=False))
            t = dict(t)
            for k in ('n_atoms', 'n_edges', 'file', 'key'):
                t[k] = t[k][rows]
            if t.get('cell') is not None:
                t['cell'] = t['cell'][rows]
            print(f"stream train part {i}: seeded subset of {len(rows)} rows (subset_seed {int(spec.get('subset_seed', 0))})",
                  file=fout)
        m = t['meta']
        part_meta.append((m, rep))
        soff = len(src_meta)
        # per-file source options (stream_io.file_opts): keep each part's sources once and point its files at them
        fs = m.get('file_source')
        part_src = list(m['sources']) if fs is not None else [{'spec': s} for s in spec['sources']][:1]
        if e_off:
            part_src = [{**s, 'opts': {**(s.get('opts') or {}), 'energy_w': 0.0 if i in e_off else 1.0}}
                        for s in part_src]
            print(f"stream train part {i}: energy loss {'OFF (forces and stress only)' if i in e_off else 'on'}",
                  file=fout)
        src_meta += part_src
        for _ in range(rep):
            off = len(files)
            for k in ('n_atoms', 'n_edges', 'key'):
                cols[k].append(t[k])
            cols['file'].append(t['file'] + off)
            cols['cell'].append(t.get('cell'))
            files += list(m['files']); kinds += list(m['kinds'])
            file_source += [soff + int(s) for s in fs] if fs is not None else [soff] * len(m['files'])
        sources += list(spec['sources']); dirs.append(str(d))
        print(f"stream train part {i}: {len(t['n_atoms'])} structures x {rep} from {spec['sources']} ({d})", file=fout)
    cells = cols.pop('cell')
    table = {k: np.concatenate(v) for k, v in cols.items()}
    table['cell'] = None if any(c is None for c in cells) else np.concatenate(cells)
    table['meta'] = {'files': files, 'kinds': kinds, 'sources': src_meta, 'file_source': file_source,
                     'n': int(len(table['n_atoms'])), 'sum_atoms': int(table['n_atoms'].sum()), 'cutoff': cutoff}
    # largest cell over the parts (RACE_POLAR reciprocal budget, build_stream_datasets reads these keys)
    if all('max_cell_volume' in m for m, _ in part_meta):
        table['meta'].update(
            max_cell_volume=max(float(m['max_cell_volume']) for m, _ in part_meta),
            max_cell_length=[max(float(m['max_cell_length'][k]) for m, _ in part_meta) for k in range(3)],
            n_periodic=int(sum(int(m['n_periodic']) * r for m, r in part_meta)))
    return table, ' + '.join(dirs), {'sources': sources}


def build_stream_datasets(cfg: Dict, fout, rank0: bool, n_local: int):
    """data_format "stream": size tables, buckets, statistics from a sample, the training StreamLoader and the
    evaluation sets (stream_data.StreamEvalSet).  Returns (atomic_numbers, atom_energies, train loader, valid set,
    test sets, stats, buckets); stats['steps_per_epoch'] = steps of one (virtual) epoch."""
    from race_v2.data import stream_io as S, stream_plan as SP
    from race_v2.data.stream_data import StreamLoader, StreamEvalSet, _to_graph, _cast
    sc = dict(_get(cfg, 'stream', {}) or {})
    atomic_numbers = [int(z) for z in _get(cfg, 'atomic_numbers', DEFAULT_ATOMIC_NUMBERS)]
    if atomic_numbers != sorted(atomic_numbers):
        raise ValueError("data_format stream needs a sorted atomic_numbers list (species index = sorted rank)")
    for k in ('valid_frac', 'boltzmann_tilt', 'node_weight', 'taylor_aug', 'train_path'):
        if _get(cfg, k, None):
            raise ValueError(f"data_format stream does not support {k!r} (in-memory option; see the docstring)")
    if _get(cfg, 'e0_mode', 'isolated') != 'isolated':
        raise ValueError("data_format stream: give atom_energies (e0_mode 'isolated'); fit E0 beforehand")
    atom_energies = [float(x) for x in _get(cfg, 'atom_energies', DEFAULT_ATOM_ENERGIES)]
    cutoff = float(_get(cfg, 'cutoff', 5.0))
    log_dir = Path(_get(cfg, 'log_file', 'runs/x/log.out')).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    workers = int(sc.get('workers', 8))
    eval_workers = int(sc.get('eval_workers', max(1, workers // 2)))
    dtype = np.float64 if _get(cfg, 'x64', False) else np.float32
    fields = {k: v for k, v in dict(charge_key=_get(cfg, 'total_charge_key', None),
                                    spin_key=_get(cfg, 'total_spin_key', None),
                                    task=_get(cfg, 'task', None),
                                    charge_label_key=_get(cfg, 'charge_label_key', None),
                                    charge_label_optional=bool(_get(cfg, 'charge_label_optional', False)),
                                    fragments=fragments_of(cfg)).items() if v}
    if float(_get(cfg, 'charge_label_scale', 1.0)) != 1.0:
        fields['charge_label_scale'] = float(_get(cfg, 'charge_label_scale', 1.0))   # labels scaled about their mean
    if 'train' not in sc or 'valid' not in sc:
        raise ValueError("data_format stream needs stream.train and stream.valid")
    use_parts = isinstance(sc['train'], dict) and 'parts' in sc['train']
    if use_parts:
        table, tdir, tr = _stream_parts(sc['train']['parts'], cutoff, workers, log_dir, rank0, fout)
    else:
        tr = _stream_split(sc['train'])
    # multi-dataset options (stream_io module docstring): periodic and open-boundary structures in one batch,
    # per-source tasks / charge labels / dipole labels, and one E0 table per task
    src_opts = [S.parse_source(x)['opts'] for x in tr['sources']]
    if sc.get('mixed'):
        fields['mixed'] = True
    if any('task' in o or o.get('task_rules') for o in src_opts) and not fields.get('task'):
        fields['task'] = 0          # every graph carries a task (sources without one: task 0)
    if any(o.get('charge_label_key') for o in src_opts):
        if fields.get('charge_label_key'):
            raise ValueError("give charge_label_key either per source (stream sources) or for the whole config")
        fields['opt_charge_labels'] = True
    if sc.get('dipole'):
        fields['dipole'] = True
    if _get(cfg, 'model', 'RACE') == 'RACE_POLAR':
        pol = dict(_get(cfg, 'polar', {}) or {})
        if pol.get('charge_constraint', 'graph') == 'electrode':
            from race_v2.models.thole import POLAR_DEFAULTS
            fields['groups'] = int(pol.get('max_groups', POLAR_DEFAULTS['max_groups']))
        if pol.get('slab_correction'):
            fields['slab'] = True
    lr_opts = dict(_get(cfg, 'long_range', {}) or {})
    if float(_get(cfg, 'quadrupole_weight', 0.0)) > 0:
        fields['quadrupole'] = True             # traceless quadrupole labels (RACE_POLAR graph quadrupoles)
    if float(_get(cfg, 'spin_weight', 0.0)) > 0:
        if not lr_opts.get('spin_head'):
            raise ValueError("spin_weight needs long_range spin_head true")
        fields['spin_labels'] = {'key': _get(cfg, 'spin_label_key', 'lowdin_spins')}
        if lr_opts.get('spin_nbo_head'):
            fields['spin_labels']['nbo_key'] = _get(cfg, 'spin_nbo_label_key', 'nbo_spins')
    if lr_opts.get('charge_nbo_head'):
        if float(_get(cfg, 'charge_weight', 0.0)) <= 0:
            raise ValueError("long_range charge_nbo_head needs charge_weight > 0 (and charge_label_key)")
        fields['charge_nbo_labels'] = {'key': _get(cfg, 'charge_nbo_label_key', 'nbo_charges')}
    if lr_opts.get('ct_mode', 'global') == 'conductance':
        # integer reference charges per molecule for the distance-limited charge transfer (models.race_lr, ct_solve)
        fields['formal_charges'] = {'label_keys': list(lr_opts.get('ct_label_keys', ['nbo_charges', 'lowdin_charges'])),
                                    'bond_factor': float(lr_opts.get('ct_bond_factor', 1.2))}
    if lr_opts.get('cs_local') is not None:
        # local charge / spin conditioning: molecule charges q0 (as for ct) and molecule spins s0 per atom
        fields.setdefault('formal_charges', {'label_keys': list(lr_opts.get('ct_label_keys',
                                                                            ['nbo_charges', 'lowdin_charges'])),
                                             'bond_factor': float(lr_opts.get('ct_bond_factor', 1.2))})
        fields['formal_charges']['spins'] = {'label_key': _get(cfg, 'spin_label_key', 'lowdin_spins')}
    e0_tables = {int(t): S.load_e0_table(v, atomic_numbers).tolist()
                 for t, v in dict(sc.get('atom_energies_by_task') or {}).items()}
    if not use_parts:
        table, tdir = _stream_table(tr, 'train', cutoff, workers, log_dir, rank0)
    bs = int(_get(cfg, 'batch_size', 5))
    gpp = int(sc.get('graphs_per_pack', bs))
    buckets = SP.derive_buckets(table['n_atoms'], table['n_edges'], n_buckets=int(sc.get('n_buckets', 1)),
                                graphs_per_pack=gpp, max_graphs=int(sc.get('pack_max_graphs', 4 * gpp)))
    seed = int(sc.get('seed', _get(cfg, 'seed', 42)))

    # statistics (shift, scale, residual E0) from a fixed sample; sizes and avg_n_neighbors from the full table
    n = len(table['n_atoms'])
    m = min(n, int(sc.get('stats_sample', 2000)))
    rows = np.sort(np.random.default_rng(seed).choice(n, m, replace=False))
    from race_v2.data.graph_fields import field_keys
    ik, ak = field_keys(**{k: v for k, v in fields.items() if k not in ('mixed', 'dipole', 'opt_charge_labels', 'groups',
                                                                         'slab', 'quadrupole', 'spin_labels',
                                                                         'charge_nbo_labels')})
    meta = table['meta']
    idx = {int(z): i for i, z in enumerate(atomic_numbers)}
    sample = []
    for fi in np.unique(table['file'][rows]):
        kind, path = meta['kinds'][int(fi)], meta['files'][int(fi)]
        src = S.ExtxyzSource([path], info_keys=ik, array_keys=ak) if kind == 'extxyz' else S.AselmdbSource([path])
        keys = table['key'][rows[table['file'][rows] == fi]]
        fo = S.file_opts(meta)[int(fi)]
        sample += [_to_graph(_cast(S.graph_arrays(st, idx, atom_energies, cutoff, fields, fo, e0_tables), np.float32))
                   for st in src.read_block(0, keys)]
    if not bool(_get(cfg, 'periodic', False)) and any(g.edges is not None for g in sample):
        raise ValueError("the stream training data hold periodic structures but the config has periodic false")
    stats = compute_dataset_stats(sample, n_species=len(atomic_numbers))
    stats.update(n_graphs=int(n), n_atoms=int(table['n_atoms'].sum()),
                 avg_n_neighbors=float(table['n_edges'].sum() / max(table['n_atoms'].sum(), 1)))

    train_loader = StreamLoader(table, buckets, atomic_numbers, atom_energies, cutoff, n_local=n_local,
                                workers=workers, seed=seed, block_rows=int(sc.get('block_rows', 128)), shuffle=True,
                                dtype=dtype, fields=fields, mix_blocks=int(sc.get('mix_blocks', 16)),
                                e0_tables=e0_tables)
    from race_v2.data.stream_data import counts_allgather_jax
    plan0 = train_loader.plan(0, jax.process_index(), jax.process_count(), counts_allgather_jax)
    stats['steps_per_epoch'] = int(sc.get('steps_per_epoch') or len(plan0.steps))
    cell_tables = [meta]        # largest cell over every split (RACE_POLAR reciprocal budget)
    stats['steps_per_data_epoch'] = len(plan0.steps)

    def eval_set(spec, name):
        t, _ = _stream_table(spec, name, cutoff, workers, log_dir, rank0)
        cell_tables.append(t['meta'])
        return StreamEvalSet(t, buckets, atomic_numbers, atom_energies, cutoff, n_local=n_local, workers=eval_workers,
                             dtype=dtype, fields=fields, max_structures=spec.get('max_structures'), seed=seed,
                             block_rows=int(sc.get('block_rows', 128)), name=name, e0_tables=e0_tables)
    valid_set = eval_set(_stream_split(sc['valid']), 'valid')
    if _get(cfg, 'gauge_refit', False):
        # gauge refit at the end: a fixed seeded subset of the training split (gauge_structures, default 20000)
        stats['gauge_set'] = StreamEvalSet(table, buckets, atomic_numbers, atom_energies, cutoff, n_local=n_local,
                                           workers=eval_workers, dtype=dtype, fields=fields,
                                           max_structures=int(sc.get('gauge_structures', 20000)), seed=seed + 1,
                                           block_rows=int(sc.get('block_rows', 128)), name='gauge',
                                           e0_tables=e0_tables)
    test_sets = {nm: eval_set(_stream_split(v), nm) for nm, v in dict(sc.get('test', {}) or {}).items()}

    if all('max_cell_volume' in m for m in cell_tables):
        stats['max_cell_volume'] = max(float(m['max_cell_volume']) for m in cell_tables)
        stats['max_cell_length'] = [max(float(m['max_cell_length'][k]) for m in cell_tables) for k in range(3)]
        stats['has_open_boundary'] = any(int(m['n_periodic']) < int(m['n']) for m in cell_tables)
    print(f"data_format stream: train {n} structures ({meta['sum_atoms']} atoms) from {tr['sources']}, size table "
          f"{tdir}; neighbour backend {os.environ.get('BAM_NEIGHBORS', 'ase')}", file=fout)
    for b, bk in enumerate(buckets):
        fl = plan0.fill.get(b, (0.0, 0.0))
        print(f"  bucket {b}: {bk.pad_nodes} nodes, {bk.pad_edges} edges, <= {bk.max_graphs} graphs, edges "
              f"[{bk.edge_lo}, {bk.edge_hi}); fill edges {fl[0]:.2f} nodes {fl[1]:.2f}", file=fout)
    print(f"  {stats['steps_per_data_epoch']} steps per data epoch (dropped {plan0.dropped} structures for lock-step), "
          f"{stats['steps_per_epoch']} steps per epoch; {workers} workers per process", file=fout)
    print(f"  valid {valid_set.n_structures} structures (this process), {len(valid_set.buckets)} shapes; tests "
          f"{ {k: v.n_structures for k, v in test_sets.items()} }", file=fout)
    print(f"  statistics from {m} sampled structures: shift_raw {stats['shift_raw']:.6f} eV/atom, scale "
          f"{stats['scale']:.6f} eV/A; avg_n_neighbors {stats['avg_n_neighbors']:.3f} (full table)", file=fout)
    return atomic_numbers, atom_energies, train_loader, valid_set, test_sets, stats, buckets


# =============================================================================
# Model / optimizer
# =============================================================================

def wsd_schedule(warmup_steps: int, decay_start: int, total_steps: int, min_scale: float):
    """LR factor of lr_schedule "wsd": linear min_scale -> 1 over warmup_steps, 1 until decay_start, linear to
    min_scale at total_steps (and min_scale after)."""
    if not 0 <= warmup_steps <= decay_start < total_steps:
        raise ValueError(f"lr_schedule wsd: need 0 <= warmup <= decay start < total steps, got {warmup_steps}, "
                         f"{decay_start}, {total_steps}")
    return optax.join_schedules(
        [optax.linear_schedule(min_scale, 1.0, max(warmup_steps, 1)),
         optax.constant_schedule(1.0),
         optax.linear_schedule(1.0, min_scale, total_steps - decay_start)],
        boundaries=[warmup_steps, decay_start])



def _sobolev_decay(cfg, params, fout):
    """sobolev_decay {"base": b, "s": s} (2026-11-20): decoupled weight decay (after the SOAP normalisation, before the
    learning rate, like AdamW) of the first radial-MLP layer of every layer, row n (radial basis function n = 1..N,
    Bessel frequency n pi / r_c) decayed by b (n / N)^(2 s): a Sobolev-type smoothness prior in r (cf. the regularity
    priors of linear ACE, Darby/Ortner et al. 2026).  Returns [] when the key is absent."""
    sob = _get(cfg, 'sobolev_decay', None)
    if not sob:
        return []
    base, sp = float(sob.get('base', 1e-3)), float(sob.get('s', 2.0))
    n_rad = int(_get(cfg, 'radial_basis_size', 8))

    def keys(path):
        return [str(getattr(k, 'key', getattr(k, 'idx', getattr(k, 'name', k)))) for k in path]

    def coef(path, x):
        k = keys(path)
        hit = ('radial_mlp' in k and k[k.index('radial_mlp') + 1:k.index('radial_mlp') + 4] == ['layers', '0', 'weights']
               and getattr(x, 'ndim', 0) == 2 and x.shape[0] >= n_rad)
        if not hit:
            return None
        w = np.zeros((x.shape[0], 1), np.float32)                 # extra (non-Bessel) radial channels: not decayed
        w[:n_rad, 0] = base * (np.arange(1, n_rad + 1) / n_rad) ** (2.0 * sp)
        return jnp.asarray(w)

    flat, _ = jax.tree_util.tree_flatten_with_path(params)
    coefs = [coef(path, x) for path, x in flat]                 # per leaf, in flatten order; None = no decay
    n_hit = sum(c is not None for c in coefs)
    if n_hit == 0:
        raise ValueError('sobolev_decay: no radial_mlp first-layer weights found')
    print(f"Sobolev radial decay (decoupled): base={base} s={sp} on {n_hit} radial-MLP first layers "
          f"(row n: base (n/{n_rad})^{2 * sp:g})", file=fout)

    def update(updates, state, params=None):
        u_l, tdef = jax.tree.flatten(updates)
        p_l = jax.tree.leaves(params)
        if len(u_l) != len(coefs) or len(p_l) != len(coefs):
            raise ValueError(f'sobolev_decay: {len(u_l)} update / {len(p_l)} parameter leaves, {len(coefs)} expected')
        out = [u if c is None else u + c.astype(u.dtype) * p for u, c, p in zip(u_l, coefs, p_l)]
        return jax.tree.unflatten(tdef, out), state
    return [optax.GradientTransformation(lambda p: optax.EmptyState(), update)]


def _core_exclusion(cfg):
    """core_exclusion {"table": {"Z1-Z2": r_min A, ...} or [paths to mindist JSON], "cap": 0.5, "width": 0.1} ->
    {"r_in": n_species x n_species, "width"}: r_in = min(training minimum distance, cap (R_i + R_j)), pairs absent from
    the table get cap (R_i + R_j) (pre-registered rule, 2026-11-20).  Returns None when the key is absent."""
    ce = _get(cfg, 'core_exclusion', None)
    if not ce:
        return None
    table = ce.get('table', {})
    if isinstance(table, (list, tuple)):
        merged = {}
        for path in table:
            d = json.load(open(path))
            for k, v in d['merged'].items():
                merged[k] = min(merged.get(k, 1e9), float(v[0]))
        table = merged
    cap = float(ce.get('cap', 0.5))
    zs = [int(z) for z in cfg['atomic_numbers']]
    r_in = []
    for za in zs:
        row = []
        for zb in zs:
            key = f"{min(za, zb)}-{max(za, zb)}"
            c = cap * (COVALENT_RADII[za] + COVALENT_RADII[zb])
            row.append(min(float(table[key]), c) if key in table else c)
        r_in.append(row)
    return {'r_in': r_in, 'width': float(ce.get('width', 0.1))}

def build_model(cfg: Dict, n_species: int, atom_energies: List[float], stats: Dict, fout, n_devices: int = 1):
    seed = int(_get(cfg, 'seed', 42))
    model_rngs = nnx.Rngs(seed)
    lmax = int(_get(cfg, 'lmax', 3))

    import e3nn_jax as e3nn
    hidden_irreps = _get(cfg, 'hidden_irreps', None)
    if hidden_irreps is None:
        hidden_size = int(_get(cfg, 'hidden_size', 128))
        hidden_irreps = str(hidden_size * e3nn.s2_irreps(lmax))

    if _get(cfg, 'use_dataset_stats', False):
        shift = float(_get(cfg, 'shift', stats['shift_raw']))
        scale = float(_get(cfg, 'scale', stats['scale']))
        avg_n_neighbors = float(_get(cfg, 'avg_n_neighbors', stats['avg_n_neighbors']))
    else:
        shift = float(_get(cfg, 'shift', 0.0))
        scale = float(_get(cfg, 'scale', 1.0))
        # stream configs without the key take the value of the size table (in-memory configs keep the old default)
        avg_n_neighbors = float(_get(cfg, 'avg_n_neighbors', stats['avg_n_neighbors']
                                     if _get(cfg, 'data_format', 'xyz') == 'stream' else 25.0))
    if cfg.get('avg_n_neighbors') is None:
        # write the value used back into the config that the checkpoints store: tools that rebuild the model from
        # the checkpoint config (predict.py, calculators) would otherwise take the default 25 (2026-11-15)
        cfg['avg_n_neighbors'] = avg_n_neighbors
    print(f"Model init: shift={shift:.6f} scale={scale:.6f} avg_n_neighbors={avg_n_neighbors:.3f}",
          file=fout)

    model_type = _get(cfg, 'model', 'RACE')
    common = dict(
        n_species=n_species,
        lmax=lmax,
        cutoff=float(_get(cfg, 'cutoff', 5.0)),
        hidden_irreps=hidden_irreps,
        n_layers=int(_get(cfg, 'n_layers', 5)),
        radial_basis_size=int(_get(cfg, 'radial_basis_size', 8)),
        radial_mlp_size=int(_get(cfg, 'radial_mlp_size', 64)),
        radial_mlp_layers=int(_get(cfg, 'radial_mlp_layers', 3)),
        radial_polynomial_p=float(_get(cfg, 'radial_polynomial_p', 2.0)),
        mlp_init_scale=float(_get(cfg, 'mlp_init_scale', 4.0)),
        shift=shift,
        scale=scale,
        avg_n_neighbors=avg_n_neighbors,
        atom_energies=atom_energies,
        l_train=True,
        periodic=bool(_get(cfg, 'periodic', False)),
        rngs=model_rngs,
    )
    if model_type == 'Nequip':
        model = Nequip(**common)
    else:
        race_cls, lr_kw = RACE, {}
        if model_type == 'RACE_LR':      # RACEv2 + charge equilibration + long-range electrostatics (models/race_lr.py)
            from race_v2.models.race_lr import RACE_LR
            race_cls, lr_kw = RACE_LR, dict(long_range=_get(cfg, 'long_range', None))
        elif model_type == 'RACE_POLAR':  # RACEv2 + Thole-type polarizable electrostatics (models/race_polar.py)
            from race_v2.models.race_polar import RACE_POLAR
            race_cls, lr_kw = RACE_POLAR, dict(long_range=_get(cfg, 'long_range', None),
                                               polar=_polar_config(cfg, stats))
        model = race_cls(**common, **lr_kw,
                     x_mode=_get(cfg, 'x_mode', 'species'),
                     x_basis_lmax=_get(cfg, 'x_basis_lmax', None),
                     x_basis_layers=_get(cfg, 'x_basis_layers', None),
                     radial_prior=_get(cfg, 'radial_prior', None),
                     angular_prior=_get(cfg, 'angular_prior', None),
                     x_readout=_get(cfg, 'x_readout', 'mlp'),
                     force_encoding=bool(_get(cfg, 'force_encoding', False)),
                     dens=bool(_get(cfg, 'dens', None)),
                     dens_seed=seed + 7919,
                     x_readout_norm=bool(_get(cfg, 'x_readout_norm', True)),
                     x_readout_norm_eps=_get(cfg, 'x_readout_norm_eps', None),
                     f_readout=bool(_get(cfg, 'f_readout', True)),
                     cov_mode=_get(cfg, 'cov_mode', 'scalar6'),
                     tp_backend=_get(cfg, 'tp_backend', 'e3nn'),
                     pair_term=bool(_get(cfg, 'pair_term', False)),
                     stratum_gain=_get(cfg, 'stratum_gain', 'uniform'),
                     readout_mode=_get(cfg, 'readout_mode', 'linear'),
                     readout_species=bool(_get(cfg, 'readout_species', False)),
                     residual=_get(cfg, 'residual', 'none'),
                     layer_scale=_get(cfg, 'layer_scale', None),
                     noise_head=bool(_get(cfg, 'noisy_nodes', None)),
                     layer_lmax=_get(cfg, 'layer_lmax', None),
                     layer_cutoff=_get(cfg, 'layer_cutoff', None),
                     radial_species_scale=bool(_get(cfg, 'radial_species_scale', False)),
                     radial_slater=bool(_get(cfg, 'radial_slater', False)),
                     species_radii=[COVALENT_RADII[int(z)] for z in cfg['atomic_numbers']],
                     embed_mode=_get(cfg, 'embed_mode', 'onehot'),
                     species_descriptors=(element_descriptors(cfg['atomic_numbers'], _get(cfg, 'descriptor_source', 'both'))
                                          if _get(cfg, 'embed_mode', 'onehot') != 'onehot' else None),
                     radial_shells=bool(_get(cfg, 'radial_shells', False)),
                     radial_shell_scale=bool(_get(cfg, 'radial_shell_scale', False)),
                     in_layer_order=int(_get(cfg, 'in_layer_order', 1)),
                     in_layer_order_layers=_get(cfg, 'in_layer_order_layers', None),
                     sym_contraction=bool(_get(cfg, 'sym_contraction', False)),
                     sym_init_scale=float(_get(cfg, 'sym_init_scale', 0.1)),
                     sym_method=_get(cfg, 'sym_method', None),
                     sym_target=_get(cfg, 'sym_target', 'features'),
                     species_rank=_get(cfg, 'species_rank', None),
                     species_rank_prune=bool(_get(cfg, 'species_rank_prune', False)),
                     tp_channels=_get(cfg, 'tp_channels', None),
                     short_repulsion=_get(cfg, 'short_repulsion', None),
                     linear_rank=_get(cfg, 'linear_rank', None),
                     envelope_q=_get(cfg, 'envelope_q', None),
                     core_exclusion=_core_exclusion(cfg),
                     shell_sk_gate=bool(_get(cfg, 'shell_sk_gate', False)),
                     strata_resum=_get(cfg, 'strata_resum', None),
                     species_shell_radii=(element_shell_radii(cfg['atomic_numbers'])
                                          if _get(cfg, 'radial_shells', False) else None),
                     pair_repulsion=_get(cfg, 'pair_repulsion', False),
                     pair_repulsion_scale=float(_get(cfg, 'pair_repulsion_scale', 1.0)),
                     pair_repulsion_switch=_get(cfg, 'pair_repulsion_switch', None),
                     pair_repulsion_switch_width=float(_get(cfg, 'pair_repulsion_switch_width', 0.1)),
                     species_z=[int(z) for z in cfg['atomic_numbers']],
                     radial_gaussians=_radial_gaussians(_get(cfg, 'radial_gaussians', None)),
                     update=_get(cfg, 'update', 'gate'),
                     message_norm=_get(cfg, 'message_norm', 'layer'),
                     radial_species_mix=_get(cfg, 'radial_species_mix', None),
                     x_norm=_get(cfg, 'x_norm', None),
                     feature_norm=_get(cfg, 'feature_norm', None),
                     tie_operator=bool(_get(cfg, 'tie_operator', False)),
                     bond_order=_get(cfg, 'bond_order', None),
                     bond_order_p=_get(cfg, 'bond_order_p', None),
                     bond_order_shape=bool(_get(cfg, 'bond_order_shape', True)))

    graphdef, params = nnx.split(model, nnx.Param)
    if _get(cfg, 'x64', False):
        # float64 training (MACE/BOTNet 3BPA protocol): parameters are created in float32
        params = jax.tree.map(lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, params)
    elif jax.config.jax_enable_x64:
        # x64 switched on only for the optimizer state (soap_state_dtype float64): float32 parameters
        params = jax.tree.map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, params)
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f"Model: {model_type} hidden_irreps={hidden_irreps} "
          f"x_mode={_get(cfg, 'x_mode', 'species')} cov_mode={_get(cfg, 'cov_mode', 'scalar6')} "
          f"tp_backend={_get(cfg, 'tp_backend', 'e3nn')} readout_mode={_get(cfg, 'readout_mode', 'linear')} "
          f"readout_species={bool(_get(cfg, 'readout_species', False))} residual={_get(cfg, 'residual', 'none')} "
          f"layer_scale={_get(cfg, 'layer_scale', None)} layer_lmax={_get(cfg, 'layer_lmax', None)} "
          f"layer_cutoff={_get(cfg, 'layer_cutoff', None)} radial_species_scale={_get(cfg, 'radial_species_scale', False)} "
          f"radial_slater={_get(cfg, 'radial_slater', False)} noise_head={bool(_get(cfg, 'noisy_nodes', None))} "
          f"dens={_get(cfg, 'dens', None)} "
          f"embed_mode={_get(cfg, 'embed_mode', 'onehot')} descriptor_source={_get(cfg, 'descriptor_source', 'both')} "
          f"radial_shells={bool(_get(cfg, 'radial_shells', False))} radial_shell_scale={bool(_get(cfg, 'radial_shell_scale', False))} in_layer_order={_get(cfg, 'in_layer_order', 1)} in_layer_order_layers={_get(cfg, 'in_layer_order_layers', None)} sym_contraction={bool(_get(cfg, 'sym_contraction', False))} sym_init_scale={_get(cfg, 'sym_init_scale', 0.1)} sym_target={_get(cfg, 'sym_target', 'features')} shell_sk_gate={bool(_get(cfg, 'shell_sk_gate', False))} strata_resum={_get(cfg, 'strata_resum', None)} pair_repulsion={bool(_get(cfg, 'pair_repulsion', False))} "
          f"radial_gaussians={_get(cfg, 'radial_gaussians', None)} update={_get(cfg, 'update', 'gate')} "
          f"message_norm={_get(cfg, 'message_norm', 'layer')} x64={bool(_get(cfg, 'x64', False))} "
          f"energy_loss_per={_get(cfg, 'energy_loss_per', 'atom')}",
          file=fout)
    print(f"Model parameters: {n_params:,}", file=fout)

    grad_clip = _get(cfg, 'grad_clip', 1.0)
    chain = []
    if grad_clip is not None and grad_clip > 0:
        chain.append(optax.clip_by_global_norm(float(grad_clip)))
    opt_name = _get(cfg, 'optimizer', 'amsgrad')
    lr = float(cfg['learning_rate'])
    wd = float(_get(cfg, 'weight_decay', 0.0))
    swd = _get(cfg, 'stratum_weight_decay', None)
    if opt_name == 'amsgrad':
        chain.append(optax.scale_by_amsgrad() if swd else optax.amsgrad(lr))
    elif opt_name == 'adam':
        # adam_b1 / adam_b2 (default optax 0.9 / 0.999); b1 = b2 = 0.95 is the attribution control for
        # SOAP (same moments, no Kronecker eigenbasis rotation)
        ab = dict(b1=float(_get(cfg, 'adam_b1', 0.9)), b2=float(_get(cfg, 'adam_b2', 0.999)))
        chain.append(optax.scale_by_adam(**ab) if swd else optax.adam(lr, **ab))
    elif opt_name == 'adamw':
        chain.append(optax.chain(optax.scale_by_adam(), optax.add_decayed_weights(wd)) if swd
                     else optax.adamw(lr, weight_decay=wd))
    elif opt_name == 'soap':
        # SOAP (arXiv:2409.11321): Adam in the eigenbasis of Shampoo's L, R factors
        from race_v2.training.soap_optax import scale_by_soap, soap_leaf_summary
        soap_sb = _get(cfg, 'soap_shampoo_beta', None)
        soap_kw = dict(
            b1=float(_get(cfg, 'soap_b1', 0.95)),
            b2=float(_get(cfg, 'soap_b2', 0.95)),
            precondition_frequency=int(_get(cfg, 'soap_precondition_frequency', 10)),
            max_precond_dim=int(_get(cfg, 'soap_max_precond_dim', 10000)),
            shampoo_beta=None if soap_sb is None else float(soap_sb),
        )
        soap_impl = _get(cfg, 'soap_impl', 'reference')
        if soap_impl == 'grouped':
            # same maths, same-shape leaves batched (docs/RACE_SOAP_speedup_plan_2026-10-29.md)
            from race_v2.training.soap_grouped import scale_by_soap_grouped
            sp_adam = _get(cfg, 'soap_species_adam', False)
            if sp_adam not in (False, True, 'any_axis', None):
                raise ValueError(f"soap_species_adam must be false, true or 'any_axis', got {sp_adam!r}")
            # soap_distributed_refresh: with several devices every device orthonormalises 1/D of each factor group
            # in the basis refresh and the bases are all-gathered, instead of every device repeating all QRs (the
            # optimizer update runs inside shard_map on replicated state; axis 'dp' of make_sharded_train_step)
            dist = bool(_get(cfg, 'soap_distributed_refresh', False)) and int(n_devices) > 1
            soap_fn = functools.partial(scale_by_soap_grouped, orth=_get(cfg, 'soap_orth', 'householder'),
                                        state_dtype=_get(cfg, 'soap_state_dtype', None),
                                        adam_leading_dim=(n_species if sp_adam else None),
                                        adam_any_axis=(sp_adam == 'any_axis'),
                                        **(dict(axis_name='dp', axis_size=int(n_devices)) if dist else {}))
        elif soap_impl == 'reference':
            if _get(cfg, 'soap_state_dtype', None):
                raise ValueError("soap_state_dtype needs soap_impl='grouped'")
            soap_fn = scale_by_soap
        else:
            raise ValueError(f"soap_impl must be 'reference' or 'grouped', got {soap_impl!r}")
        soap_tx = [soap_fn(**soap_kw)] + ([optax.add_decayed_weights(wd)] if wd > 0 else [])
        if swd and _get(cfg, 'sobolev_decay', None):
            raise ValueError('sobolev_decay is not implemented together with stratum_weight_decay')
        if swd:   # as adamw: SOAP -> wd -> (stratum-decay block below: decays + lr)
            chain.append(optax.chain(*soap_tx))
        else:
            chain += soap_tx + _sobolev_decay(cfg, params, fout) + [optax.scale_by_learning_rate(lr)]
        summ = soap_leaf_summary(params, max_precond_dim=soap_kw['max_precond_dim'])
        print(f"SOAP: {soap_kw} weight_decay={wd} stratum_weight_decay={swd} "
              f"preconditioned parameters {summ['counts']} "
              f"state {summ['state_bytes'] / 2**20:.0f} MiB", file=fout)
        for path, shape, cls in summ['partial']:
            print(f"  SOAP side > max_precond_dim, preconditioned side(s) = {cls}: {shape} {path}",
                  file=fout)
    else:
        raise ValueError(f"unknown optimizer {opt_name!r}")
    # Stratum-wise (body-order) weight decay: wd_i = base * (i+1)**power on the
    # parameters of layer i (readout heads only, or the whole layer).  The explicit
    # pair term (stratum 0) is never decayed.  Mirrors the hierarchical regularisation
    # of ACE coefficients: higher body order -> stronger penalty.
    # Decoupled (AdamW-style): the decay is added *after* the Adam normalisation and
    # before the learning-rate scaling.  (Adding it to the raw gradient, before Adam,
    # made the decay scale-invariant and collapsed whole strata: s500_strata run.)
    if swd:
        base = float(swd.get('base', 1e-5)); power = float(swd.get('power', 1.0))
        scope = swd.get('scope', 'readout')
        n_layers = int(_get(cfg, 'n_layers', 5))

        def _layer_of(path):
            keys = [getattr(k, 'key', getattr(k, 'idx', getattr(k, 'name', None))) for k in path]
            keys = [str(k) for k in keys]
            for grp in ('layers', 'x_readouts', 'f_readouts', 'x_projs'):
                if grp in keys:
                    gi = keys.index(grp)
                    try:
                        li = int(keys[gi + 1])
                    except (ValueError, IndexError):
                        return None
                    if grp == 'layers' and scope == 'readout' and not any(k.startswith('readout') for k in keys[gi + 2:]):
                        return None
                    return li
            return None

        def _mask_for(layer_idx):
            return jax.tree_util.tree_map_with_path(lambda path, _: _layer_of(path) == layer_idx, params)

        if scope == 'all':
            # global decoupled decay of every parameter (embedding, x projections, radial MLPs,
            # readouts, shift / scale): one strength, no per-layer power
            n_dec = sum(int(np.size(x)) for x in jax.tree.leaves(params))
            chain = chain + [optax.add_decayed_weights(base), optax.scale_by_learning_rate(lr)]
            print(f"Global weight decay (decoupled): {base} on all {len(jax.tree.leaves(params))} leaves "
                  f"({n_dec:,} parameters)", file=fout)
        else:
            decays = []
            for li in range(n_layers):
                wd_i = base * (li + 1) ** power
                decays.append(optax.add_decayed_weights(wd_i, mask=_mask_for(li)))
            chain = chain + decays + [optax.scale_by_learning_rate(lr)]
            print(f"Stratum weight decay (decoupled): base={base} power={power} scope={scope} "
                  f"-> wd per layer {[round(base*(i+1)**power, 8) for i in range(n_layers)]}", file=fout)
    lr_mode = _get(cfg, 'lr_schedule', 'plateau')
    cosine_fn = None
    if lr_mode == 'cosine':
        steps_per_epoch = int(stats.get('steps_per_epoch') or
                              max(int(stats['n_graphs']) // (int(_get(cfg, 'batch_size', 5)) * n_devices), 1))
        total_steps = int(_get(cfg, 'n_epochs', 1000)) * steps_per_epoch
        cos_steps = int(_get(cfg, 'lr_cosine_epochs', None) or _get(cfg, 'n_epochs', 1000)) * steps_per_epoch
        warmup_steps = int(_get(cfg, 'lr_warmup_epochs', 10)) * steps_per_epoch
        min_scale = float(_get(cfg, 'lr_cosine_min_scale', 0.01))
        # relative factor (the lr itself is inside the Adam transform above)
        cosine_fn = optax.warmup_cosine_decay_schedule(
            init_value=min_scale, peak_value=1.0, warmup_steps=warmup_steps,
            decay_steps=cos_steps, end_value=min_scale)
        cd_epoch = _get(cfg, 'lr_cooldown_from_epoch', None)
        if cd_epoch is not None:
            s0 = int(cd_epoch) * steps_per_epoch
            if not 0 < s0 < total_steps:
                raise ValueError(f"lr_cooldown_from_epoch {cd_epoch} must lie inside the run (n_epochs "
                                 f"{_get(cfg, 'n_epochs', 1000)})")
            base_fn, v0 = cosine_fn, float(cosine_fn(s0))

            def cosine_fn(step, base_fn=base_fn, s0=s0, v0=v0):
                frac = jnp.clip((step - s0) / float(total_steps - s0), 0.0, 1.0)
                return jnp.where(step < s0, base_fn(step), v0 + (min_scale - v0) * frac)
        chain.append(optax.scale_by_schedule(cosine_fn))
        print(f"LR schedule: cosine, warmup {warmup_steps} steps, total {total_steps} steps, "
              f"min scale {min_scale} (plateau scaling disabled)"
              + (f"; cosine length {cos_steps} steps" if cos_steps != total_steps else "")
              + (f"; linear cool-down from step {s0} (factor {v0:.4f}) to {min_scale} at step {total_steps}"
                 if cd_epoch is not None else ""), file=fout)
    elif lr_mode == 'wsd':
        # warmup - stable - decay (2026-11-15): linear warmup from min scale to 1 over lr_warmup_epochs, constant 1
        # until lr_decay_start_epoch, then linear decay to lr_cosine_min_scale at n_epochs.  The factor depends on the
        # global step only, so a resumed run can move the decay start (e.g. to fit a deadline) through the config.
        steps_per_epoch = int(stats.get('steps_per_epoch') or
                              max(int(stats['n_graphs']) // (int(_get(cfg, 'batch_size', 5)) * n_devices), 1))
        total_steps = int(_get(cfg, 'n_epochs', 1000)) * steps_per_epoch
        warmup_steps = int(_get(cfg, 'lr_warmup_epochs', 10)) * steps_per_epoch
        decay_start = int(float(_get(cfg, 'lr_decay_start_epoch', 0.8 * int(_get(cfg, 'n_epochs', 1000))))
                          * steps_per_epoch)
        min_scale = float(_get(cfg, 'lr_cosine_min_scale', 0.01))
        cosine_fn = wsd_schedule(warmup_steps, decay_start, total_steps, min_scale)
        chain.append(optax.scale_by_schedule(cosine_fn))
        print(f"LR schedule: wsd, warmup {warmup_steps} steps, constant to step {decay_start}, linear decay to "
              f"{min_scale} at step {total_steps} (plateau scaling disabled)", file=fout)
    elif lr_mode != 'plateau':
        raise ValueError(f"unknown lr_schedule {lr_mode!r}")
    optimizer = optax.chain(*chain)
    print(f"Optimizer: {opt_name} lr={lr} grad_clip={grad_clip} pair_term={_get(cfg, 'pair_term', False)} "
          f"stratum_gain={_get(cfg, 'stratum_gain', 'uniform')}", file=fout)

    # train_only: every leaf whose path matches none of the patterns is frozen (gradient and update set to zero,
    # so the clipping norm and the optimiser statistics see the trainable leaves only; EMA kept by the train step)
    build_model.freeze_mask = None
    train_only = _get(cfg, 'train_only', None)
    if train_only:
        import re
        pats = [re.compile(p) for p in ([train_only] if isinstance(train_only, str) else train_only)]
        frozen = jax.tree_util.tree_map_with_path(
            lambda path, _: not any(p.search(jax.tree_util.keystr(path)) for p in pats), params)
        named = [(jax.tree_util.keystr(path), int(np.size(x)))
                 for path, x in jax.tree_util.tree_leaves_with_path(params)]
        flags = jax.tree.leaves(frozen)
        free = [(nm, sz) for (nm, sz), fz in zip(named, flags) if not fz]
        if not free:
            raise ValueError(f"train_only {train_only!r} matches no parameter; paths look like {named[0][0]!r}")

        def _zero_frozen():
            def update(updates, state, params=None):
                return jax.tree.map(lambda u, fz: jnp.zeros_like(u) if fz else u, updates, frozen), state
            return optax.GradientTransformation(lambda p: optax.EmptyState(), update)
        optimizer = optax.chain(_zero_frozen(), optimizer, _zero_frozen())
        build_model.freeze_mask = frozen
        print(f"train_only {train_only}: {len(free)} of {len(named)} leaves trainable "
              f"({sum(s for _, s in free):,} of {sum(s for _, s in named):,} parameters): "
              f"{[nm for nm, _ in free]}", file=fout)

    if lr_mode in ('cosine', 'wsd'):
        # plateau transform kept for the state/plumbing but made inert (never fires)
        schedule = optax.contrib.reduce_on_plateau(factor=0.5, patience=10**8, min_scale=1.0)
    else:
        # lr_schedule_rtol / lr_schedule_cooldown (2026-11-13): torch ReduceLROnPlateau threshold (relative mode) and
        # cooldown, for runs that copy a PyTorch recipe; defaults = optax defaults (unchanged behaviour)
        schedule = optax.contrib.reduce_on_plateau(
            factor=float(_get(cfg, "lr_schedule_factor", 0.8)),
            patience=int(_get(cfg, "lr_schedule_patience", 10)),
            rtol=float(_get(cfg, "lr_schedule_rtol", 1e-4)),
            cooldown=int(_get(cfg, "lr_schedule_cooldown", 0)),
            min_scale=float(_get(cfg, "lr_schedule_min_scale", 0.001)),
        )
    build_model.cosine_fn = cosine_fn
    return graphdef, params, optimizer, schedule, grad_clip


# =============================================================================
# Entry point
# =============================================================================

def _fmt_metrics(m: Dict) -> str:
    return (f"E_MAE: {m['energy_mae_total']*1e3:7.2f} meV | "
            f"E_RMSE: {m['energy_rmse_total']*1e3:7.2f} meV | "
            f"F_MAE: {m['force_mae']*1e3:7.2f} meV/A | "
            f"F_RMSE: {m['force_rmse']*1e3:7.2f} meV/A"
            + (f" | E_MAE/atom: {m['energy_mae']*1e3:7.2f} meV | S_MAE: {m['stress_mae_comp']*160.21766:6.3f} GPa | "
               f"S_RMSE: {m['stress_rmse_comp']*160.21766:6.3f} GPa"
               if m.get('stress_rmse_comp', 0.0) > 0 else "")
            + (f" | q_RMSE: {m['charge_rmse']*1e3:6.1f} me" if m.get('n_charge', 0) > 0 else "")
            + (f" | mu_RMSE: {m['dipole_rmse']:6.4f} eA" if m.get('n_dipole', 0) > 0 else ""))


def _cast_graphs(graphs, dtype):
    """Cast every floating array of the graphs to dtype (float64 training)."""
    def cast(x):
        x = np.asarray(x)
        return x.astype(dtype) if np.issubdtype(x.dtype, np.floating) else x
    return [jax.tree.map(cast, g) for g in graphs]


def _barrier(name: str):
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        multihost_utils.sync_global_devices(name)


def train(cfg: Dict):
    # multi-node data parallel (review §13): one JAX process per node or per GPU, launched by srun with
    # BAM_DISTRIBUTED=1 (race_v2/__init__.py starts jax.distributed); no-op for a single process
    init_distributed()
    # the force / stress loss needs second derivatives: the custom edge kernel (BAM_EDGE_TP=csr) is inference-only
    from race_v2.kernels.edge_tp import require_first_order_context
    require_first_order_context("train")
    if os.environ.get("BAM_STACK_DUMP_SECS"):
        # debugging hangs (e.g. a multi-process collective): print every thread's stack periodically
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ["BAM_STACK_DUMP_SECS"]), repeat=True)
    if _get(cfg, 'x64', False) or str(_get(cfg, 'soap_state_dtype', None) or '') == 'float64':
        # soap_state_dtype float64 alone: 64-bit types for the SOAP state only; params and data stay float32
        jax.config.update("jax_enable_x64", True)
    if _get(cfg, 'matmul_precision', None):
        # e.g. "highest": no TF32 for float32 matmuls on Ampere / Hopper GPUs
        jax.config.update("jax_default_matmul_precision", str(_get(cfg, 'matmul_precision', None)))
    mesh, n_devices = setup_mesh()
    rank0 = jax.process_index() == 0
    log_path = _get(cfg, 'log_file', 'loss_3bpa.out')
    ckpt_name = _get(cfg, 'ckpt_name', 'ckpt_best.pkl')
    last_name = str(Path(ckpt_name).with_suffix('.last.pkl'))
    resuming = bool(_get(cfg, 'restart', False)) and (Path(ckpt_name).exists() or Path(last_name).exists())
    # only process 0 writes the log, checkpoints and the summary; a resumed run appends to the log
    fout = open(log_path if rank0 else os.devnull, 'a' if resuming else 'w', buffering=1)
    if resuming:
        print(f"\n===== restart {time.strftime('%Y-%m-%d %H:%M:%S')} =====", file=fout)
    print(json.dumps(cfg, indent=1), file=fout)

    loss_type = _get(cfg, 'loss_type', 'huber')
    cov_mode = _get(cfg, 'cov_mode', 'scalar6')
    beta_nll = float(_get(cfg, 'beta_nll', 0.0))
    huber_delta = float(_get(cfg, 'huber_delta', 0.1))
    # per-term deltas (2026-11-13): huber_delta_energy / _force / _stress, each defaulting to huber_delta
    _hd = tuple(float(_get(cfg, f'huber_delta_{k}', huber_delta)) for k in ('energy', 'force', 'stress'))
    if len(set(_hd)) > 1:
        huber_delta = _hd
    ema_decay = float(_get(cfg, 'ema_decay', 0.99))
    ema_warmup = bool(_get(cfg, 'ema_warmup', False))
    # batch_size = graphs per device; global_batch_size (optional) = graphs per optimizer step, split
    # over the devices (the single-device run with batch_size = global_batch_size is the same
    # algorithm, training.utils.make_sharded_train_step)
    gbs = _get(cfg, 'global_batch_size', None)
    if gbs is not None:
        if int(gbs) % n_devices:
            raise ValueError(f"global_batch_size {gbs} is not divisible by the {n_devices} devices")
        cfg = {**cfg, 'batch_size': int(gbs) // n_devices}
    batch_size = int(_get(cfg, 'batch_size', 5))
    print(f"data parallel: {jax.process_count()} process(es), {n_devices} device(s), {batch_size} graphs "
          f"per device, {batch_size * n_devices} per step", file=fout)
    n_epochs = int(_get(cfg, 'n_epochs', 1000))
    eval_test_every = int(_get(cfg, 'eval_test_every', 100))
    use_schedule = bool(_get(cfg, 'loss_schedule', None))
    dens_cfg = _get(cfg, 'dens', None)
    if dens_cfg and (_get(cfg, 'noisy_nodes', None) or _get(cfg, 'force_encoding', False)):
        raise ValueError("dens replaces noisy_nodes / force_encoding")
    if dens_cfg:
        unknown = set(dens_cfg) - {'p', 'r', 'sigma', 'weight', 'decay', 'noisy_ef', 'head', 'encoding', 'loss'}
        if unknown:
            raise ValueError(f"unknown dens keys {sorted(unknown)}")
        for k, ok in (('head', 'gated_mlp'), ('encoding', 'add_l0_3'), ('loss', 'l2mae')):
            if dens_cfg.get(k, ok) != ok:
                raise NotImplementedError(f"dens {k}={dens_cfg[k]!r} is not implemented (only {ok!r})")
        dens_cfg = {'p': float(dens_cfg.get('p', 0.25)), 'r': float(dens_cfg.get('r', 0.25)),
                    'sigma': float(dens_cfg.get('sigma', 0.05)), 'weight': float(dens_cfg['weight']),
                    'decay': dens_cfg.get('decay', 'linear'), 'noisy_ef': bool(dens_cfg.get('noisy_ef', True))}
        if dens_cfg['decay'] not in ('linear', 'none'):
            raise ValueError(f"dens decay must be 'linear' or 'none', got {dens_cfg['decay']!r}")
        if dens_cfg['noisy_ef'] and loss_type != 'huber':
            # the corrupted atoms are dropped from the force loss through nodes['loss_weight'], which
            # only the 'huber' branch of training.utils._loss_terms applies
            raise ValueError("dens noisy_ef=true needs loss_type='huber'")
    # loss weights passed to the step each epoch (loss schedule, DeNS weight decay) -> no re-JIT
    dynamic_weights = use_schedule or bool(dens_cfg)

    stream_mode = _get(cfg, 'data_format', 'xyz') == 'stream'
    if stream_mode:
        # no graphs in memory or on disk: workers build them every step (stream_data); dtype set by the loaders
        (atomic_numbers, atom_energies, stream_loader, valid_dataset, test_sets, stats,
         stream_buckets) = build_stream_datasets(cfg, fout, rank0, jax.local_device_count())
        train_dataset = None
    else:
        # process 0 builds the on-disk graph caches first, the others then read them
        if not rank0:
            _barrier("datasets")
        (atomic_numbers, atom_energies, train_dataset, valid_dataset,
         test_sets, stats) = build_datasets(cfg, fout)
        if rank0:
            _barrier("datasets")
    if _get(cfg, 'x64', False):
        if not stream_mode:
            for ds in [train_dataset, valid_dataset] + list(test_sets.values()):
                ds.graphs = _cast_graphs(ds.graphs, np.float64)
        print("float64: parameters and data cast to float64", file=fout)
    nn_cfg = _get(cfg, 'noisy_nodes', None)

    # Boltzmann tilting: per-frame loss weight exp((E - E_mean)/kT'), capped, mean 1.
    # Reweights the 300 K training distribution towards an effective temperature
    # 1/(1/T - 1/T') (T' = 400 K, T = 300 K -> 1200 K).
    tilt = _get(cfg, 'boltzmann_tilt', None)
    if tilt:
        kB = 8.617333262e-5
        T_prime = float(tilt.get('T_prime', 1500.0)); w_max = float(tilt.get('w_max', 5.0))
        E = np.array([float(np.asarray(g.globals['energy']).reshape(-1)[0]) for g in train_dataset.graphs])
        # relative to the mean energy: typical frames keep w ~ 1, only the high-energy tail
        # is up-weighted (and capped); relative to E_min the cap would hit almost all frames
        w_raw = np.exp((E - E.mean()) / (kB * T_prime))
        n_cap = int((w_raw >= w_max).sum())
        w = np.minimum(w_raw, w_max)
        w = w / w.mean()
        new_graphs = []
        for g, wi in zip(train_dataset.graphs, w):
            e_shape = np.asarray(g.globals['energy']).shape
            new_graphs.append(g._replace(globals={**g.globals, 'loss_weight': np.full(e_shape, wi, dtype=np.float32)}))
        train_dataset.graphs = new_graphs
        print(f"Boltzmann tilt: T'={T_prime} K, w_max={w_max}: weights min {w.min():.3f} max {w.max():.3f} "
              f"(frames at cap: {n_cap}/{len(w)}), E range {E.min():.3f}..{E.max():.3f} eV",
              file=fout)

    # Per-node force-loss weights (review §11.12): w_i = 1 + alpha * min(x_i / scale, cap), mean 1,
    # x = bond strain max_j |r_ij - <r_ij>_train| over bonded j ("strain", scale in A) or the
    # reference force norm ("force", scale in eV/A).  Targets the rare strained-bond atoms that
    # carry ~half of the 1200 K error (§7.14, §11.8).  Needs a fixed molecule (3BPA).
    nw_cfg = _get(cfg, 'node_weight', None)
    if nw_cfg:
        mode = nw_cfg.get('mode', 'strain')
        alpha = float(nw_cfg.get('alpha', 2.0))
        scale_w = float(nw_cfg.get('scale', 0.1 if mode == 'strain' else 1.0))
        cap = float(nw_cfg.get('cap', 5.0))
        graphs = train_dataset.graphs
        n_at = {int(g.n_node[0]) for g in graphs}
        if len(n_at) != 1:
            raise ValueError(f"node_weight needs a fixed molecule, got atom counts {sorted(n_at)}")
        if mode == 'strain':
            pos = np.stack([np.asarray(g.nodes['positions'], dtype=np.float64) for g in graphs])   # (F, N, 3)
            D = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)                   # (F, N, N)
            Dm = D.mean(0)
            N = pos.shape[1]
            bond_cut = float(nw_cfg.get('bond_cut', 1.75))
            x = np.zeros((len(graphs), N))
            for i in range(N):
                nb = np.flatnonzero((Dm[i] < bond_cut) & (np.arange(N) != i))
                if len(nb):
                    x[:, i] = np.max(np.abs(D[:, i, nb] - Dm[i, nb][None]), axis=-1)
        elif mode == 'force':
            x = np.stack([np.linalg.norm(np.asarray(g.nodes['forces'], dtype=np.float64), axis=-1) for g in graphs])
        else:
            raise ValueError(f"node_weight mode must be 'strain' or 'force', got {mode!r}")
        w = 1.0 + alpha * np.minimum(x / scale_w, cap)
        w = w / w.mean()
        new_graphs = []
        for g, wf in zip(graphs, w):
            new_graphs.append(g._replace(nodes={**g.nodes, 'loss_weight': wf.astype(np.float32)}))
        train_dataset.graphs = new_graphs
        q = np.quantile(x, [0.5, 0.9, 0.99])
        print(f"node_weight: mode={mode} alpha={alpha} scale={scale_w} cap={cap}: x quantiles 50/90/99 % = "
              f"{q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}, weights min {w.min():.3f} max {w.max():.3f} "
              f"(share of atoms with w > 2: {(w > 2).mean():.3%})", file=fout)

    # First-order Taylor augmentation (review §11.14; Cooper et al. 2020): for every training frame
    # add n displaced copies r + d (each atom moved by a random vector of length delta) with the
    # energy label E(r) - sum_i F_i . d_i from the existing force labels; the copies carry no force
    # loss (node weight 0), the originals get weight 1 + n so the force normalisation is unchanged.
    # Uses only training labels (fair protocol).  Fixed copies, drawn once with the run seed.
    ta_cfg = _get(cfg, 'taylor_aug', None)
    if ta_cfg:
        n_aug = int(ta_cfg.get('n', 1))
        delta = float(ta_cfg.get('delta', 0.01))
        rng = np.random.RandomState(int(_get(cfg, 'seed', 42)) + 7)
        graphs = train_dataset.graphs
        new_graphs = []
        n_orig = len(graphs)
        for g in graphs:
            nodes = dict(g.nodes)
            n = int(g.n_node[0])
            w_orig = nodes.get('loss_weight', np.ones((n,), np.float32))
            new_graphs.append(g._replace(nodes={**nodes, 'loss_weight': (np.asarray(w_orig, np.float32) * (1 + n_aug))}))
            pos = np.asarray(nodes['positions'])
            frc = np.asarray(nodes['forces'], dtype=np.float64)
            e = np.asarray(g.globals['energy'])
            for _ in range(n_aug):
                d = rng.normal(size=(n, 3))
                d = d / np.linalg.norm(d, axis=1, keepdims=True) * delta                     # |d_i| = delta
                e_new = (e.astype(np.float64) - np.sum(frc * d)).astype(e.dtype)
                new_graphs.append(g._replace(
                    nodes={**nodes, 'positions': (pos.astype(np.float64) + d).astype(pos.dtype),
                           'loss_weight': np.zeros((n,), np.float32)},
                    globals={**g.globals, 'energy': e_new}))
        train_dataset.graphs = new_graphs
        print(f"taylor_aug: n={n_aug} delta={delta} A: {n_orig} frames -> {len(new_graphs)} graphs "
              f"(energy-only copies, force weight on originals {1 + n_aug})", file=fout)

    graphdef, params, optimizer, schedule, grad_clip = build_model(
        cfg, len(atomic_numbers), atom_energies, stats, fout, n_devices=n_devices)
    ema_params = params
    # stress in the loss and the metrics (periodic data with a 'stress' global, eV/A^3, ASE sign and Voigt order)
    use_stress = bool(_get(cfg, 'stress_loss', False))
    ssplit = _get(cfg, 'stress_split', None)
    if ssplit:
        if loss_type != 'huber':
            raise ValueError("stress_split is implemented for loss_type 'huber' only")
        import race_v2.training.utils as _tu
        _tu.STRESS_SPLIT = (float(ssplit.get('w_p', 3.0)), float(ssplit.get('w_s', 1.0)))
        print(f"Stress loss split into pressure and deviatoric parts: w_p={_tu.STRESS_SPLIT[0]} "
              f"w_s={_tu.STRESS_SPLIT[1]} (rotation invariant)", file=fout)
    if use_stress and not bool(_get(cfg, 'periodic', False)):
        raise ValueError("stress_loss needs periodic=true")

    train_step = make_sharded_train_step(
        optimizer=optimizer, mesh=mesh, freeze_mask=build_model.freeze_mask,
        energy_weight=float(_get(cfg, 'energy_weight', 1.0)),
        force_weight=float(_get(cfg, 'force_weight', 1.0)),
        stress_weight=float(_get(cfg, 'stress_weight', 1.0)) if use_stress else 0.0,
        huber_delta=huber_delta, ema_decay=ema_decay, ema_warmup=ema_warmup,
        loss_type=loss_type, periodic=use_stress, cov_mode=cov_mode, beta_nll=beta_nll,
        grad_clip=float(grad_clip) if grad_clip else 1.0,
        dynamic_loss_weights=dynamic_weights,
        stochastic_depth=(float(_get(cfg, 'stochastic_depth', 0.0)), int(_get(cfg, 'n_layers', 5))),
        stochastic_depth_mode=_get(cfg, 'stochastic_depth_mode', 'graph'),
        noisy_nodes=((float(nn_cfg['sigma']), float(nn_cfg['weight'])) if nn_cfg else (0.0, 0.0)),
        deep_supervision=float(_get(cfg, 'deep_supervision', 0.0)),
        stratum_decorrelation=float(_get(cfg, 'stratum_decorrelation', 0.0)),
        sam_rho=float(_get(cfg, 'sam_rho', 0.0)),
        rng_seed=int(_get(cfg, 'seed', 42)) + 1000,
        energy_loss_per=_get(cfg, 'energy_loss_per', 'atom'),
        taylor_consistency=(lambda c: (float(c.get('weight', 1.0)), float(c.get('eps', 0.02)), float(c.get('k2', 0.5)))
                            if c else (0.0, 0.0, 0.5))(_get(cfg, 'taylor_consistency', None)),
        radial_l2=float(_get(cfg, 'radial_l2', 0.0)),
        dens=dens_cfg or None,
        charge_weight=float(_get(cfg, 'charge_weight', 0.0)),
        dipole_weight=float(_get(cfg, 'dipole_weight', 0.0)),
        quadrupole_weight=float(_get(cfg, 'quadrupole_weight', 0.0)),
        spin_weight=float(_get(cfg, 'spin_weight', 0.0)),
    )
    _tr = (_get(cfg, 'stream', {}) or {}).get('train', [])
    _tr_sources = ([s for p in _tr['parts'] for s in _stream_split(p)['sources']]
                   if isinstance(_tr, dict) and 'parts' in _tr else _stream_split(_tr).get('sources', []))
    if (float(_get(cfg, 'charge_weight', 0.0)) > 0 and not _get(cfg, 'charge_label_key', None)
            and not any(isinstance(x, dict) and x.get('charge_label_key') for x in _tr_sources)):
        raise ValueError("charge_weight needs charge_label_key")
    if float(_get(cfg, 'stochastic_depth', 0.0)) > 0 and _get(cfg, 'residual', 'none') == 'none':
        raise ValueError("stochastic_depth needs residual='identity' or 'identity_cum'")
    eval_step = make_sharded_evaluate_step(
        mesh, huber_delta=huber_delta, loss_type=loss_type, periodic=use_stress,
        cov_mode=cov_mode, beta_nll=beta_nll, energy_loss_per=_get(cfg, 'energy_loss_per', 'atom'))

    init_from = _get(cfg, 'init_params_from', None)
    if init_from and not (_get(cfg, 'restart', False) and Path(ckpt_name).exists()):
        # Stage-two fine-tuning (review §11.12, MACE "SWA stage" analogue): start from the
        # (EMA) parameters of a finished run with a fresh optimiser / schedule and this
        # config's learning rate and loss weights.  The model configuration must match.
        ck = load_checkpoint(init_from)
        src = ck['ema_params'] if _get(cfg, 'init_from_ema', True) else ck['params']
        params = jax.tree.map(jnp.asarray, src)
        ema_params = params
        print(f"Initialised parameters from {init_from} ({'EMA' if _get(cfg, 'init_from_ema', True) else 'raw'} "
              f"params, epoch {ck.get('epoch')}); fresh optimiser and schedule", file=fout)
    opt_state = optimizer.init(params)
    schedule_state = schedule.init(params)
    best_val_loss = math.inf
    start_epoch = 0
    if resuming:
        # the newer of the best-validation and the last checkpoint (same contents; best_val_loss is
        # carried by both)
        cands = [load_checkpoint(p) for p in (last_name, ckpt_name) if Path(p).exists()]
        ckpt = max(cands, key=lambda c: int(c.get('epoch', 0)))
        # leaves take the dtypes of this run's fresh state, so a float64 run can be resumed as float32 model +
        # float64 SOAP state ("x64": false, "soap_state_dtype": "float64") and the reverse; same tree structure
        n_cast = [0]

        def _as_run(x, ref):
            if x.dtype != ref.dtype:
                n_cast[0] += 1
                x = np.asarray(x).astype(ref.dtype)
            return x
        params, ema_params, opt_state, schedule_state = (
            jax.tree.map(_as_run, ckpt[k], ref) for k, ref in (
                ('params', params), ('ema_params', params), ('opt_state', opt_state),
                ('schedule_state', schedule_state)))
        if n_cast[0]:
            print(f"Resume: {n_cast[0]} checkpoint leaves cast to the dtypes of this run "
                  f"(parameters {jax.tree.leaves(params)[0].dtype})", file=fout)
        best_val_loss = min(c.get('best_val_loss', math.inf) for c in cands)
        start_epoch = int(ckpt.get('epoch', 0))
        del cands
        print(f"Resumed from {'last' if ckpt.get('is_last') else 'best'} checkpoint: epoch={start_epoch} "
              f"step={ckpt.get('step')} best_val_loss={best_val_loss:.6f}", file=fout)
        if _get(cfg, 'swa_start_epoch', None) is not None:
            print("warning: the SWA running sum is not checkpointed; SWA restarts at the resumed epoch", file=fout)

    params = replicate_pytree(params, mesh)
    ema_params = replicate_pytree(ema_params, mesh)
    opt_state = replicate_pytree(opt_state, mesh)
    schedule_state = replicate_pytree(schedule_state, mesh)
    step = replicate(jnp.array(int(ckpt.get('step', 0)) if start_epoch > 0 else 0), mesh)

    if stream_mode:
        from race_v2.data.stream_data import StreamSteps
        cursor = tuple(ckpt.get('data_cursor', (0, 0))) if start_epoch > 0 else (0, 0)
        stream_steps = StreamSteps(stream_loader, mesh, cursor)
        n_stream = int(stats['steps_per_epoch'])

        class _StreamEpoch:
            """One (virtual) epoch = steps_per_epoch steps, continuing across data epochs (cursor)."""
            def __iter__(self):
                return stream_steps.take(n_stream)
        train_loader = _StreamEpoch()
        collate, eval_bs, eval_caps = None, 1, {}       # evaluation sets carry their own shapes (StreamEvalSet)
        print(f"stream: start at data epoch {cursor[0]} step {cursor[1]}", file=fout)
    else:
        loader_rngs = nnx.Rngs(int(_get(cfg, 'seed', 42)) + 100)
        pad_mode = _get(cfg, 'pad_mode', 'bucket')
        if pad_mode == 'fixed':
            # ONE padded shape for every train / eval batch (one compilation each): graphs are packed until a node or
            # edge budget is full; the budgets hold on average batch_size graphs and at least the largest graph of any
            # split.  The number of graphs per step varies (up to pack_max_graphs); the loss is a per-graph / per-atom
            # mean, so this changes the noise of the step, not its scale.
            all_g = [g for ds in [train_dataset, valid_dataset] + list(test_sets.values()) for g in ds.graphs]
            nn_ = np.array([int(np.asarray(g.n_node).reshape(-1)[0]) for g in all_g])
            ne_ = np.array([int(np.asarray(g.n_edge).reshape(-1)[0]) for g in all_g])
            ntr = np.array([int(np.asarray(g.n_node).reshape(-1)[0]) for g in train_dataset.graphs])
            etr = np.array([int(np.asarray(g.n_edge).reshape(-1)[0]) for g in train_dataset.graphs])
            # readable size tables of every split next to the log (index, n_atoms, n_edges), see data.xyz_graphs.write_sizes_tsv
            from race_v2.data.xyz_graphs import write_sizes_tsv, graph_sizes
            log_dir = Path(_get(cfg, 'log_file', 'runs/x/log.out')).parent
            log_dir.mkdir(parents=True, exist_ok=True)
            for nm, ds in [('train', train_dataset), ('valid', valid_dataset)] + list(test_sets.items()):
                write_sizes_tsv(log_dir / f'sizes_{nm}.tsv', *graph_sizes(ds.graphs), cutoff=float(_get(cfg, 'cutoff', 5.0)))
            pad_nodes = int(_get(cfg, 'pad_nodes', 0)) or int(math.ceil(max(batch_size * ntr.mean(), nn_.max() + 1) / 64) * 64)
            pad_edges = int(_get(cfg, 'pad_edges', 0)) or int(math.ceil(max(batch_size * etr.mean(), ne_.max()) / 1024) * 1024)
            pack_graphs = int(_get(cfg, 'pack_max_graphs', 4 * batch_size))
            if nn_.max() + 1 > pad_nodes or ne_.max() > pad_edges:
                raise ValueError(f"pad_nodes/pad_edges ({pad_nodes}/{pad_edges}) below the largest graph ({nn_.max()}/{ne_.max()})")
            print(f"pad_mode fixed: {pad_nodes} nodes, {pad_edges} edges, <= {pack_graphs} graphs per batch "
                  f"(train mean {ntr.mean():.1f} nodes / {etr.mean():.0f} edges per graph)", file=fout)
            base_loader = BucketedDataLoader(
                train_dataset, batch_size=pack_graphs, n_buckets=8,
                shuffle=True, drop_last=False, rngs=loader_rngs,
                max_nodes_per_batch=pad_nodes, max_edges_per_batch=pad_edges,
            )
        else:
            # the node cap must never shorten a full batch (batch_size graphs per device per step)
            max_n = max(int(np.asarray(g.n_node).reshape(-1)[0]) for g in train_dataset.graphs)
            base_loader = BucketedDataLoader(
                train_dataset, batch_size=batch_size, n_buckets=8,
                shuffle=True, drop_last=True, rngs=loader_rngs,
                max_nodes_per_batch=max(256, batch_size * max_n + 1),
            )
        # one shuffle key per epoch (BucketedDataLoader._reset, plus one in __init__): continue the sequence.
        # Advance the loader's own Rngs (an nnx attribute need not be the object that was passed in).
        for _ in range(start_epoch):
            base_loader.rngs.params()
        # Padding granularity. The default collate pads nodes to multiples of 128
        # and edges to multiples of 4096, which wastes ~50 % of the compute for
        # small molecules; smaller buckets mean a few more JIT shapes but less work.
        node_bucket = int(_get(cfg, 'node_bucket_size', 128))
        edge_bucket = int(_get(cfg, 'edge_bucket_size', 4096))
        if pad_mode == 'fixed':
            collate = functools.partial(fixed_collate_fn, n_node_pad=pad_nodes, n_edge_pad=pad_edges)
            eval_bs, eval_caps = pack_graphs, dict(max_nodes_per_batch=pad_nodes, max_edges_per_batch=pad_edges)
        else:
            collate = functools.partial(default_collate_fn, node_bucket_size=node_bucket,
                                        edge_bucket_size=edge_bucket)
            eval_bs, eval_caps = batch_size, {}
        base_loader.collate_fn = collate
        train_loader = MultiDeviceDataLoader(base_loader, n_devices=n_devices, mesh=mesh,
                                             drop_incomplete=True)

    def _evaluate(dataset, params_rep, weights):
        return evaluate_sharded(
            graphdef=graphdef, params=params_rep, files_pkl=[dataset],
            batch_size=eval_bs, n_devices=n_devices, mesh=mesh,
            energy_weight=weights['energy_weight'], force_weight=weights['force_weight'],
            stress_weight=weights['stress_weight'] if use_stress else 0.0, huber_delta=huber_delta, loss_type=loss_type,
            eval_step=eval_step, params_already_replicated=True, periodic=use_stress,
            cov_mode=cov_mode, beta_nll=beta_nll, collate_fn=collate, **eval_caps,
        )

    def _log(*args, **kwargs):
        print(*args, file=fout, **kwargs)

    _log(f"\nStarting training: epochs {start_epoch+1}..{n_epochs}, "
         f"{n_stream if stream_mode else len(base_loader)} batches/epoch, loss_type={loss_type}")
    _log("Columns: LOSS = weighted sum of the loss terms, <loss type>_E / _F = the unweighted energy / force terms (eV units "
         "as in the loss); VALID: the held-out split with the EMA weights.  log_config adds time(s), aux, grad, "
         "E_RMSE / E_MAE (total energy, meV), F_RMSE / F_MAE (meV/A).")
    _log(f"Loss weights: {loss_weights_for_epoch(cfg, start_epoch)}")
    # The epoch table: the Logger of BAM-torch (v1).  It writes to the log file and to stdout, so only process 0 has one.
    log_config = _get(cfg, 'log_config', None) or {          # the default of BAM-torch (base_trainer.configure_logger_head)
        "step": ["date", "epoch"],
        "train": ["loss", "loss_e", "loss_f"],
        "valid": ["loss", "loss_e", "loss_f"],
        "lr": ["lr"]}
    _cols = [["date", "epoch", "time(s)"], ["loss", "loss_e", "loss_f", "aux", "grad"],
             ["loss", "loss_e", "loss_f"] + (["loss_s"] if use_stress else []) + ["E_RMSE", "F_RMSE", "E_MAE", "F_MAE"],
             ["lr"]]
    _groups = [list(v) for v in log_config.values()]
    if (len(_groups) != 4 or _groups[0][:1] != ["date"] or _groups[3] != ["lr"]
            or any(c not in ok for g, ok in zip(_groups, _cols) for c in g)):
        raise ValueError(f"log_config: four groups (step, train, valid, lr), step starting with 'date', lr = ['lr']; "
                         f"columns to choose from: {_cols}; got {log_config}")
    tlog = Logger(log_config, {k: loss_type for k in ('energy_loss', 'force_loss', 'stress_loss')},
                  _get(cfg, 'log_length', None) or _get(cfg, 'log_precision', 'simple'), fout) if rank0 else None
    if rank0:
        tlog.print_logger_head()
    global_step = int(to_host(step))
    if getattr(build_model, 'cosine_fn', None) is not None:
        print(f"LR at the start: step {global_step}, factor {float(build_model.cosine_fn(global_step)):.5f}, "
              f"lr {cfg['learning_rate'] * float(build_model.cosine_fn(global_step)):.6g}", file=fout)
    t_train_start = time.time()
    swa_start = _get(cfg, 'swa_start_epoch', None)
    swa_start = int(swa_start) if swa_start is not None else None
    swa_sum, swa_n = None, 0
    prev_weights = loss_weights_for_epoch(cfg, start_epoch)
    for epoch in range(start_epoch, n_epochs):
        weights = loss_weights_for_epoch(cfg, epoch)
        if weights != prev_weights:
            # New loss-schedule stage: the validation loss changes scale, so the
            # best-checkpoint tracking and the plateau counter must restart
            # (the LR scale itself is kept).
            _log(f"--- loss schedule stage change at epoch {epoch+1}: {prev_weights} -> {weights}")
            best_val_loss = math.inf
            old_sched = unreplicate_pytree(schedule_state)
            fresh = schedule.init(unreplicate_pytree(params))
            schedule_state = replicate_pytree(fresh._replace(scale=old_sched.scale), mesh)
            prev_weights = weights
        lw = {k: replicate(np.asarray(v, dtype=np.float32), mesh) for k, v in weights.items()}
        dens_w = 0.0
        if dens_cfg:
            dens_w = dens_cfg['weight'] * ((1.0 - epoch / n_epochs) if dens_cfg['decay'] == 'linear' else 1.0)
            lw['dens_weight'] = replicate(np.asarray(dens_w, dtype=np.float32), mesh)

        # Metrics are accumulated on device; converting them with float() every
        # step would force a host sync and stall the asynchronous dispatch
        # (~10 % of the epoch time).
        acc = {k: replicate(np.zeros(()), mesh) for k in
               ('energy', 'force', 'graphs', 'atoms', 'grad', 'applied', 'aux', 'dens_sum', 'dens_count')}
        n_steps = 0
        _progress_steps = int(os.environ.get('BAM_PROGRESS_STEPS', 0) or 0)
        epoch_start = time.time()
        for batch, _info in train_loader:
            if dynamic_weights:
                params, opt_state, ema_params, step, metrics = train_step(
                    graphdef, params, opt_state, schedule_state, ema_params, step, batch, lw)
            else:
                params, opt_state, ema_params, step, metrics = train_step(
                    graphdef, params, opt_state, schedule_state, ema_params, step, batch)
            n_g = metrics['n_graphs']
            n_a = metrics['n_atoms']
            acc['energy'] = acc['energy'] + metrics['energy_loss'] * n_g
            acc['force'] = acc['force'] + metrics['force_loss'] * 3 * n_a
            acc['graphs'] = acc['graphs'] + n_g
            acc['atoms'] = acc['atoms'] + n_a
            acc['grad'] = acc['grad'] + metrics['grad_norm']
            acc['aux'] = acc['aux'] + metrics['aux_loss']
            acc['applied'] = acc['applied'] + metrics['update_applied']
            acc['dens_sum'] = acc['dens_sum'] + metrics['dens_sum']
            acc['dens_count'] = acc['dens_count'] + metrics['dens_count']
            n_steps += 1
            global_step += 1
            if n_steps == 1 and epoch == start_epoch:
                # the start-up window (first compile, first multi-process collective) is over: say so, and stop the
                # periodic stack dumps of BAM_STACK_DUMP_SECS (they are for a hang in that window)
                jax.block_until_ready(metrics['n_graphs'])
                if os.environ.get("BAM_STACK_DUMP_SECS"):
                    import faulthandler
                    faulthandler.cancel_dump_traceback_later()
                if rank0:
                    print(f"first training step done, {time.time() - epoch_start:.0f} s after the epoch start",
                          flush=True)
            if _progress_steps and rank0 and n_steps % _progress_steps == 0:
                # steps dispatched so far (the device may lag by a few steps); stdout only
                ht = stream_loader.host_times if stream_mode else None      # cumulative since the start of the run
                print(f"epoch {epoch + 1} step {n_steps} {time.time() - epoch_start:.0f} s"
                      + (f"  host s: wait {ht['wait']:.1f} collate {ht['collate']:.1f} stack {ht['stack']:.1f}"
                         if ht else ""), flush=True)
        acc = {k: float(to_host(v)) for k, v in acc.items()}
        acc_graphs, acc_atoms, acc_grad, acc_applied = (acc['graphs'], acc['atoms'],
                                                        acc['grad'], acc['applied'])
        epoch_time = time.time() - epoch_start
        if stream_mode and _get(cfg, 'log_verbose', False):
            _log(f"  stream cursor: data epoch {stream_steps.cursor[0]} step {stream_steps.cursor[1]}")

        e_loss = acc['energy'] / max(acc_graphs, 1)
        f_loss = acc['force'] / max(3 * acc_atoms, 1)
        t_loss = weights['energy_weight'] * e_loss + weights['force_weight'] * f_loss
        lr_now = cfg['learning_rate'] * float(unreplicate_pytree(schedule_state).scale)
        if getattr(build_model, 'cosine_fn', None) is not None:
            lr_now *= float(build_model.cosine_fn(global_step))

        val_metrics = _evaluate(valid_dataset, ema_params, weights)
        val_loss = val_metrics['total_loss']
        if rank0:
            tlog.print_epoch_loss(
                {"date": date(), "epoch": epoch + 1, "time(s)": f"{epoch_time:.1f}"},
                {"loss": t_loss, "loss_e": e_loss, "loss_f": f_loss, "aux": acc['aux'] / max(n_steps, 1),
                 "grad": acc_grad / max(n_steps, 1)},
                {"loss": val_loss, "loss_e": val_metrics['energy_loss'], "loss_f": val_metrics['force_loss'],
                 "loss_s": val_metrics['stress_loss'] if use_stress else 0.0,
                 "E_RMSE": val_metrics['energy_rmse_total'] * 1e3, "F_RMSE": val_metrics['force_rmse'] * 1e3,
                 "E_MAE": val_metrics['energy_mae_total'] * 1e3, "F_MAE": val_metrics['force_mae'] * 1e3},
                lr_now)
        if use_stress:
            # the unweighted terms of the validation loss (the row above has only their weighted sum; the training
            # LOSS column is wE*E + wF*F without the stress term)
            _log(f"  valid loss terms epoch {epoch + 1}: E {val_metrics['energy_loss']:.4e}  "
                 f"F {val_metrics['force_loss']:.4e}  S {val_metrics['stress_loss']:.4e}  "
                 f"S_RMSE {val_metrics['stress_rmse_comp'] * 160.21766:.3f} GPa  "
                 f"E_MAE {val_metrics['energy_mae'] * 1e3:.2f} meV/atom")
        if dens_cfg and ((epoch + 1) % 10 == 0 or epoch == start_epoch):
            _log(f"  DeNS epoch {epoch+1}: weight {dens_w:.3e} noise L2MAE over the corrupted atoms "
                 f"{acc['dens_sum'] / max(acc['dens_count'], 1.0):.4f} ({acc['dens_count']:.0f} atoms) "
                 f"un-clipped steps {acc_applied / max(n_steps, 1):.3f}")

        unrep_params = unreplicate_pytree(params)
        _, new_schedule = schedule.update(
            updates=unrep_params, state=unreplicate_pytree(schedule_state), value=val_loss)
        schedule_state = replicate_pytree(new_schedule, mesh)

        if swa_start is not None and (epoch + 1) >= swa_start:
            swa_sum = unrep_params if swa_sum is None else jax.tree.map(jnp.add, swa_sum, unrep_params)
            swa_n += 1

        if val_loss < best_val_loss:
            improvement = best_val_loss - val_loss
            best_val_loss = val_loss
            best_state = {
                'params': unrep_params,
                'ema_params': unreplicate_pytree(ema_params),
                'opt_state': unreplicate_pytree(opt_state),
                'schedule_state': new_schedule,
                'step': int(to_host(step)),
                'epoch': epoch + 1,
                'best_val_loss': best_val_loss,
                'metrics': val_metrics,
                'config': cfg,
                **({'data_cursor': stream_steps.cursor} if stream_mode else {}),
            }
            if rank0:
                save_checkpoint(best_state, ckpt_name)
            if _get(cfg, 'log_verbose', False):
                _log(f"  *** new best val loss {best_val_loss:.6f} "
                     f"(improved by {improvement:.6f}) -> {ckpt_name}")
        elif _get(cfg, 'log_verbose', False):
            _log(f"  no improvement for {int(new_schedule.plateau_count)} evaluations "
                 f"(best: {best_val_loss:.6f})")

        if eval_test_every > 0 and (epoch + 1) % eval_test_every == 0:
            for name, ds in test_sets.items():
                tm = _evaluate(ds, ema_params, weights)
                _log(f"  Test[{name}] (EMA, epoch {epoch+1}) | {_fmt_metrics(tm)}")

        last_every = int(_get(cfg, 'ckpt_last_every', 25))
        if last_every > 0 and ((epoch + 1) % last_every == 0 or epoch + 1 == n_epochs):
            last_state = {
                'params': unrep_params, 'ema_params': unreplicate_pytree(ema_params),
                'opt_state': unreplicate_pytree(opt_state), 'schedule_state': new_schedule,
                'step': int(to_host(step)), 'epoch': epoch + 1, 'best_val_loss': best_val_loss,
                'config': cfg, 'is_last': True,
                **({'data_cursor': stream_steps.cursor} if stream_mode else {}),
            }
            if rank0:
                save_checkpoint(last_state, last_name)
                if _get(cfg, 'ckpt_last_keep', False):      # debugging: keep one file per save
                    save_checkpoint(last_state, str(Path(ckpt_name).with_suffix(f'.last_e{epoch + 1}.pkl')))
            del last_state

    if rank0:
        _log(tlog.get_seperator())
    _log(f"Training finished in {(time.time()-t_train_start)/3600:.2f} h")
    _barrier("final_ckpt")      # the best checkpoint is written by process 0

    # ---- final evaluation with the best checkpoint (EMA weights) ----
    if Path(ckpt_name).exists():
        ckpt = load_checkpoint(ckpt_name)
        best_ema = replicate_pytree(ckpt['ema_params'], mesh)
        weights = loss_weights_for_epoch(cfg, n_epochs - 1)
        _log(f"Final evaluation with best checkpoint (epoch {ckpt.get('epoch')}, "
             f"val loss {ckpt.get('best_val_loss'):.6f}):")
        summary = {}
        for name, ds in list(test_sets.items()) + [('valid', valid_dataset)]:
            tm = _evaluate(ds, best_ema, weights)
            summary[name] = {k: float(v) for k, v in tm.items()}
            _log(f"  {name:>12s} | {_fmt_metrics(tm)}")
        if _get(cfg, 'gauge_refit', False):
            delta = _evaluate(stats['gauge_set'] if stream_mode else train_dataset, best_ema, weights)['gauge_shift']
            g_ema = gauge_shift_params(ckpt['ema_params'], delta)
            g_rep = replicate_pytree(g_ema, mesh)
            _log(f"Gauge refit on the training split: per-atom shift {delta * 1e3:+.4f} meV "
                 f"(best checkpoint, forces unchanged):")
            summary = {**summary, 'gauge': {'shift_delta_eV_per_atom': float(delta)}}
            for name, ds in list(test_sets.items()) + [('valid', valid_dataset)]:
                tm = _evaluate(ds, g_rep, weights)
                summary['gauge'][name] = {k: float(v) for k, v in tm.items()}
                _log(f"  {name:>12s} | {_fmt_metrics(tm)}")
            if rank0:
                save_checkpoint({**ckpt, 'ema_params': g_ema, 'gauge_shift_delta': float(delta)},
                                str(Path(ckpt_name).with_suffix('.gauge.pkl')))
        if _get(cfg, 'report_final_ema', False):
            _log(f"Final-epoch EMA parameters (epoch {n_epochs}):")
            summary = {**summary, 'final_ema': {}}
            for name, ds in list(test_sets.items()) + [('valid', valid_dataset)]:
                tm = _evaluate(ds, ema_params, weights)
                summary['final_ema'][name] = {k: float(v) for k, v in tm.items()}
                _log(f"  {name:>12s} | {_fmt_metrics(tm)}")
        if swa_sum is not None and swa_n > 0:
            swa_params = jax.tree.map(lambda x: x / swa_n, swa_sum)
            if rank0:
                save_checkpoint({'params': swa_params, 'ema_params': swa_params, 'config': cfg,
                                 'swa_n': swa_n, 'epoch': n_epochs}, str(Path(ckpt_name).with_suffix('.swa.pkl')))
            swa_rep = replicate_pytree(swa_params, mesh)
            _log(f"SWA evaluation (uniform average of {swa_n} epochs from epoch {swa_start}); "
                 f"summary.json = SWA, best-EMA kept under 'best_ema':")
            summary = {'best_ema': summary}
            for name, ds in list(test_sets.items()) + [('valid', valid_dataset)]:
                tm = _evaluate(ds, swa_rep, weights)
                summary[name] = {k: float(v) for k, v in tm.items()}
                _log(f"  {name:>12s} | {_fmt_metrics(tm)}")
        if rank0:
            with open(Path(log_path).with_suffix('.summary.json'), 'w') as f:
                json.dump(summary, f, indent=1)
    if stream_mode:
        stream_steps.close()
        for ds in [valid_dataset] + list(test_sets.values()) + ([stats['gauge_set']] if 'gauge_set' in stats else []):
            ds.close()
    fout.close()


if __name__ == "__main__":
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else 'configs/base/race_v2_base_recipe.json'
    with open(cfg_path) as f:
        config = json.load(f)
    train(config)
