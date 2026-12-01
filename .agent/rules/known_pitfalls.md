# Banned Anti-Patterns (Lessons from CFSD v0–v3)

Do NOT reintroduce any of the following bugs:
1. **FP16 Fisher Underflow:** Never cast raw squared gradients to `.half()` before multiplying by `code_std**2`, median-normalizing, and sqrt-tempering in FP32.
2. **Drive FUSE `os.replace()` Crashes:** Never call `os.replace(tmp, dst)` directly on `/content/drive/MyDrive/...`. Always use `cfsd.io_utils.safe_torch_save` (`/tmp` -> `shutil.copyfile` with retries).
3. **High-Frequency Global Sinusoids:** Never use global unwindowed $\omega > 16$ or Kaiming-normal `w_bases` with tiny weight decay ($10^{-5}$). Global $\omega = 36$ triggers $\sin/\cos$ quadrature phase orthogonality; large `w_bases` amplify downstream errors.
4. **In-Place Broadcast Slice Bugs:** Never assign `p_low[:, :, 1] = ...` in-place during surface distillation; construct coordinates cleanly via `torch.stack([...], dim=-1)`.
5. **Tesla T4 Software BF16:** Never force `torch.bfloat16` on `sm < 80`. Auto-select `FP16 + GradScaler` on T4 and skip `sched.step()` / `ema.update()` on overflowed steps.
6. **Hard `NEG_GAIN` Early-Stop:** Keep `NEG_GAIN` warn-only during Stage 4B warm-started text fine-tuning so text overfitting never aborts 3D backbone convergence prematurely.
7. **Speckled Point-Splat Audits:** Always render meshes with `cfsd.render.render_shaded_mesh_pil` (solid z-sorted anti-aliased triangles), never sparse point splats.
8. **Widening Stage 3 to 768-D:** Keep the diffusion bottleneck at `512-D` (`32x16` VAE -> `16x32` DiT tokens). Fix upstream compressibility instead of inflating latent noise.
