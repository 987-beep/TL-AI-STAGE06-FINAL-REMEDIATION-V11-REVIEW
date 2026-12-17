# STAGE 06 V11 — SOURCE AUDIT

## 1. Files Modified in V11
- `src/vision/camera.py`:
  - Removed unused legacy `_cleanup_dead_worker_locked()` (verified `0` callers across `src/` and `tests/`).
  - Added `_on_join_phase_ev` to `CameraService.__init__()` and `on_join_phase_ev` to `_terminate_proc_outside_lock()`, passed from `_reconcile_worker_liveness()` and `immediate_shutdown()`.
  - Preserved V10 cleanup ordering: `STOP\n` write + flush → process exit confirmation → outside-lock `reader` & `stderr_t` joins → `stdin`/`stdout`/`stderr` closures.
- `tests/integration/test_stage06_v10_native_lifecycle.py`:
  - Replaced unused polling scaffold in `test_v10_r2_a_b_c_d_i_pipe_cleanup_ordering_and_blocked_threads` with deterministic `cam._on_join_phase_ev.wait(timeout=2.0)` handshake before releasing `out_block` and `err_block`, plus `close_count == 0` and `close_callbacks == []` assertions while both threads remain alive.

## 2. Remaining Limitations
- Physical microphone capture remains `NOT_RUN_NO_MIC_DEVICE` when no capture device is attached.
- Legacy V2–V5 test suites retain 17 historical mock-pacing/sync `time.sleep()` calls (V6–V11 suites have `0` `time.sleep()` calls).
- Packaging independence from `_stage03*` helper Python environments remains a documented qualification.
