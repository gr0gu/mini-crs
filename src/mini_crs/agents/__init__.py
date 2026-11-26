"""Stage 1-3 autonomous security agents."""

from mini_crs.agents.discovery import (
    AsanReport,
    DiscoveryResult,
    StackFrame,
    TraceEvent,
    discover_fuzz_binary,
    discover_fuzz_targets,
    find_harness_for_binary,
    is_afl_driver_binary,
    parse_asan_report,
    parse_seed_specs,
    run_discovery,
)
from mini_crs.agents.patcher import (
    PatchAttemptResult,
    extract_unified_diff,
    generate_patch,
)
from mini_crs.agents.verifier import (
    VerificationResult,
    apply_patch_in_container,
    find_git_repos,
    reset_source_trees,
    verify_patch,
)

__all__ = [
    "AsanReport",
    "DiscoveryResult",
    "PatchAttemptResult",
    "StackFrame",
    "TraceEvent",
    "VerificationResult",
    "apply_patch_in_container",
    "discover_fuzz_binary",
    "discover_fuzz_targets",
    "extract_unified_diff",
    "find_git_repos",
    "find_harness_for_binary",
    "generate_patch",
    "is_afl_driver_binary",
    "parse_asan_report",
    "parse_seed_specs",
    "reset_source_trees",
    "run_discovery",
    "verify_patch",
]
