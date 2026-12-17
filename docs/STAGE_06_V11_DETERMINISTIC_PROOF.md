# STAGE 06 V11 — DETERMINISTIC BLOCKED-THREAD PROOF

## 1. Handshake Mechanism
- Added `on_join_phase_ev: Optional[threading.Event] = None` to `CameraService._terminate_proc_outside_lock()` and `self._on_join_phase_ev` to `CameraService.__init__()` (passed from `_reconcile_worker_liveness()` and `immediate_shutdown()`).
- Inside `_terminate_proc_outside_lock()`, `on_join_phase_ev.set()` fires only **after**:
  1. `STOP\n` has been written and flushed to `proc.stdin`;
  2. `proc.wait()` (with `terminate`/`kill` escalation if needed) has completed;
  3. `proc.poll() is not None` has confirmed process termination;
  and **immediately before** joining `reader` and `stderr_t`.

## 2. Test Proof (`tests/integration/test_stage06_v10_native_lifecycle.py`)
In `test_v10_r2_a_b_c_d_i_pipe_cleanup_ordering_and_blocked_threads`:
1. Both `reader` and `err_t` are deliberately blocked on `out_block` / `err_block` (`out_entered` and `err_entered` awaited).
2. `t_sh` (`cam.immediate_shutdown()`) is started.
3. Test waits on `cam._on_join_phase_ev.wait(timeout=2.0)`.
4. While both `reader.is_alive()` and `err_t.is_alive()` are `True`, assertions verify `stdin`, `stdout`, and `stderr` are all open (`closed == False`, `close_count == 0`) and `close_callbacks == []`.
5. Only after those assertions are `out_block` and `err_block` released in `finally`.
6. Post-join assertions verify `not t_sh.is_alive()`, `sh_errs == []`, `not reader.is_alive()`, `not err_t.is_alive()`, each pipe closed once (`close_count == 1`), and exact ordering `stdin:write:STOP` → `stdin:flush` → `proc:wait` → `stdin:close` / `stdout:close` / `stderr:close`.

## 3. Repetition Result
- `25/25` consecutive runs of `test_v10_r2_a_b_c_d_i_pipe_cleanup_ordering_and_blocked_threads` passed in `0.142s` (`0` failures, `0` errors).
