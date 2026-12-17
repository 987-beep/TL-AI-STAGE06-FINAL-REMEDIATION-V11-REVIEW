# STAGE 06 V11 — FINAL REVIEW SUBMISSION

## 1. Summary
- **V11 Deterministic Blocked-Thread Proof (`src/vision/camera.py`, `tests/integration/test_stage06_v10_native_lifecycle.py`):**
  - Added `on_join_phase_ev` handshake to `_terminate_proc_outside_lock()` firing after `STOP` write/flush + process exit confirmation and immediately before joining `reader` and `stderr_t`.
  - Updated `test_v10_r2_a_b_c_d_i_pipe_cleanup_ordering_and_blocked_threads` to wait on `cam._on_join_phase_ev.wait(timeout=2.0)` while both `reader` and `err_t` are alive, assert `stdin`/`stdout`/`stderr` are unclosed (`close_count == 0`, `close_callbacks == []`), and only then release `out_block` / `err_block`.
  - Removed unused legacy `_cleanup_dead_worker_locked()` from `src/vision/camera.py` (`0` callers).
- **25x Repetition Run:** `REPEAT_RUNS=25/25 PASSED` in `0.142s` (`0` failures, `0` errors).
- **Full Regression (`logs/stage06_v11_tests.log`):** `Ran 112 tests in 220.452s` — **`OK (skipped=3)`** (`109` passed, `0` failed, `0` errors, `3` skipped, exit code `0`).
  - The 3 skipped tests are the physical camera index `0` hardware tests (`test_real_camera_persistent_worker_bounded_queue_and_restart`, `test_finding_d_camera_worker_unexpected_kill_and_race_safety`, `test_v3_camera_and_mic_ownership_remain_independent`), skipped by `diagnose_cameras()` preflight with `REAL_HARDWARE_UNAVAILABLE`.

## 2. Closure Status
- Stage 06 is **NOT** declared accepted prior to independent review.
- Published to `987-beep/TL-AI-STAGE06-FINAL-REMEDIATION-V11-REVIEW`; V1–V10 repositories remain immutable.
- Stage 07 and Stage 08 have not been started.
