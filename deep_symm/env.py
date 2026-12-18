"""Centralized environment-variable configuration for the MoE fusion modules.

Every environment variable read by symm_buffer.py, ring_collectives.py and
their perf/benchmark tests is declared here, together with its default value.
Import this module and use the accessors below instead of reading os.environ
directly, so the full set of knobs (and their defaults) lives in one place.

Naming convention:
    <VAR>_ENV      -> the environment-variable name (str)
    <VAR>_DEFAULT  -> the default value used when the variable is unset
    <getter>()     -> reads os.environ and applies the default/parsing rules

The getters read os.environ lazily on each call so that tests can set the
variables before importing the modules that consume them.
"""

import os

# ---------------------------------------------------------------------------
# Distributed bootstrap (RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT)
# ---------------------------------------------------------------------------
# Different launchers export rank/world-size under different variable names:
#   torchrun        -> RANK / WORLD_SIZE (already correct, do not clobber)
#   Intel MPI       -> PMI_RANK / PMI_SIZE
#   PMIx-based MPIs -> PMIX_RANK / PMIX_SIZE
#   Open MPI        -> OMPI_COMM_WORLD_RANK / OMPI_COMM_WORLD_SIZE
# We probe them in that priority order and mirror the result into the RANK /
# WORLD_SIZE variables that torch.distributed expects, then pin the
# rendezvous endpoint.
RANK_ENV = "RANK"
WORLD_SIZE_ENV = "WORLD_SIZE"
PMI_RANK_ENV = "PMI_RANK"
PMI_SIZE_ENV = "PMI_SIZE"
PMIX_RANK_ENV = "PMIX_RANK"
PMIX_SIZE_ENV = "PMIX_SIZE"
OMPI_RANK_ENV = "OMPI_COMM_WORLD_RANK"
OMPI_SIZE_ENV = "OMPI_COMM_WORLD_SIZE"

# Priority-ordered variable names consulted for rank / world-size detection.
_RANK_ENV_CANDIDATES = (RANK_ENV, PMI_RANK_ENV, PMIX_RANK_ENV, OMPI_RANK_ENV)
_WORLD_SIZE_ENV_CANDIDATES = (WORLD_SIZE_ENV, PMI_SIZE_ENV, PMIX_SIZE_ENV, OMPI_SIZE_ENV)

MASTER_ADDR_ENV = "MASTER_ADDR"
MASTER_PORT_ENV = "MASTER_PORT"

# Defaults for the rendezvous endpoint.  Individual callers may pass their own
# master_addr / master_port to keep the historical per-file port assignments.
MASTER_ADDR_DEFAULT = "127.0.0.1"
MASTER_PORT_DEFAULT = "29501"


def _launcher_value(names, default):
    """Return the first set, non-empty environment variable among `names`."""
    return next((os.environ[name] for name in names if os.environ.get(name)), default)


def setup_distributed_env(
    master_addr=MASTER_ADDR_DEFAULT,
    master_port=MASTER_PORT_DEFAULT,
    overwrite=True,
):
    """Populate RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT.

    Compatible with torchrun (RANK/WORLD_SIZE already set), Intel MPI
    (PMI_RANK/PMI_SIZE), PMIx-based launchers (PMIX_RANK/PMIX_SIZE), and Open
    MPI (OMPI_COMM_WORLD_RANK/OMPI_COMM_WORLD_SIZE).
    """
    set_var = os.environ.__setitem__ if overwrite else os.environ.setdefault
    set_var(RANK_ENV, _launcher_value(_RANK_ENV_CANDIDATES, "0"))
    set_var(WORLD_SIZE_ENV, _launcher_value(_WORLD_SIZE_ENV_CANDIDATES, "1"))
    set_var(MASTER_ADDR_ENV, str(master_addr))
    set_var(MASTER_PORT_ENV, str(master_port))


# ---------------------------------------------------------------------------
# Debug logging
# ---------------------------------------------------------------------------
DEEP_SYMM_DEBUG_ENV = "DEEP_SYMM_DEBUG"
DEEP_SYMM_DEBUG_DEFAULT = "0"

# Dispatch (allgather + permute) and combine (unpermute + reduce-scatter) are
# controlled independently.
#   FUSION_RING_DISPATCH=push/1 -> ring push
#   FUSION_RING_DISPATCH=pull   -> ring pull (default)
#   FUSION_RING_DISPATCH=0      -> staged dispatch
#   FUSION_RING_COMBINE=push/1  -> ring push
#   FUSION_RING_COMBINE=pull    -> ring pull (default)
#   FUSION_RING_COMBINE=0       -> staged combine
# Both default to ring push for 8-rank groups (tuned decoupled kernels) and ring
# pull otherwise; an explicit env value always wins.
FUSION_RING_PUSH_WORLD_SIZE = 8
FUSION_RING_DISPATCH_ENV = "FUSION_RING_DISPATCH"
FUSION_RING_DISPATCH_DEFAULT = "pull"

FUSION_RING_COMBINE_ENV = "FUSION_RING_COMBINE"
FUSION_RING_COMBINE_DEFAULT = "pull"


def deep_symm_debug():
    return os.environ.get(DEEP_SYMM_DEBUG_ENV, DEEP_SYMM_DEBUG_DEFAULT) == "1"


def fusion_ring_dispatch(world_size: int | None = None):
    """Dispatch policy: staged (0), ring push, or ring pull."""
    return _fusion_ring_mode(FUSION_RING_DISPATCH_ENV, FUSION_RING_DISPATCH_DEFAULT, world_size)


def fusion_ring_combine(world_size: int | None = None):
    """Combine policy: staged (0), ring push, or ring pull."""
    return _fusion_ring_mode(FUSION_RING_COMBINE_ENV, FUSION_RING_COMBINE_DEFAULT, world_size)


def _fusion_ring_mode(name: str, default: str, world_size: int | None = None) -> str:
    if name not in os.environ and world_size == FUSION_RING_PUSH_WORLD_SIZE:
        return "push"
    value = os.environ.get(name, default).strip().lower()
    if value in ("1", "true", "yes", "on", "push"):
        return "push"
    if value in ("0", "false", "no", "off"):
        return "0"
    if value == "pull":
        return "pull"
    raise ValueError(f"Invalid {name}={value!r}; expected 0, push, or pull")


# ---------------------------------------------------------------------------
# perf / benchmark tests
# ---------------------------------------------------------------------------
TOKENS_PER_RANK_ENV = "TOKENS_PER_RANK"
TOKENS_PER_RANK_DEFAULT = 2048


# ---------------------------------------------------------------------------
# async_tp/__init__.py
# ---------------------------------------------------------------------------
ASYNC_TP_IMPL_ENV = "ASYNC_TP_IMPL"
ASYNC_TP_IMPL_DEFAULT = "python"
ASYNC_TP_RING_MODE_ENV = "ASYNC_TP_RING_MODE"
ASYNC_TP_RING_MODE_DEFAULT = "push"


def tokens_per_rank(default=TOKENS_PER_RANK_DEFAULT):
    return int(os.environ.get(TOKENS_PER_RANK_ENV, default))


def async_tp_impl():
    value = os.environ.get(ASYNC_TP_IMPL_ENV, ASYNC_TP_IMPL_DEFAULT).lower()
    if value not in ("python", "native"):
        raise ValueError(f"{ASYNC_TP_IMPL_ENV} must be 'python' or 'native', got: {value}")
    return value


def async_tp_ring_env(name, legacy_name, default):
    """Read ``name``, falling back to the legacy ``legacy_name`` then ``default``."""
    return os.environ.get(name, os.environ.get(legacy_name, default))


def async_tp_ring_mode():
    value = async_tp_ring_env(
        ASYNC_TP_RING_MODE_ENV, "ASYNC_TP_CROSS_UPI_RING_MODE", ASYNC_TP_RING_MODE_DEFAULT
    ).lower()
    if value not in ("push", "pull"):
        raise ValueError(f"{ASYNC_TP_RING_MODE_ENV} must be 'push' or 'pull', got: {value}")
    return value
