# NEEDS_HUMAN — Trigger H2 (GPU Stage B: One-Shot Held-Out TEST)

## What Is Needed
Run **one** Colab GPU notebook (`notebooks/stageB_colab.ipynb`) to execute the **frozen, one-shot held-out TEST evaluation** across:
- Held-out FLORES `devtest` (`1,012` 4-way sentences) intrinsic parity + fixed-T4 efficiency
- Full frozen `2 x 7` factorial (`3` seeds `{42, 123, 456}`) on held-out `nli_test` (`500`/lang), `qa_test` (`300`/lang), `summ_test` (`200`/lang)
- Held-out `lm_test` **Bits Per Character (BPC)** (`200` paras/lang) and English retention
- D2 controls (`uniform_gamma0`, `shuffled_pivot`) using frozen DEV hyperparameters (`hi: (-1.0, 1.0)`, `te: (1.0, 1.4)`, `ta: (-1.0, 1.0)`) — **zero re-tuning on TEST**

## Why We Stopped Here
- Local Windows machine has **no usable GPU**.
- Phase 7 is **FROZEN** (`docs/PROTOCOL.md`, `STATUS: FROZEN`, `protocol_sha256 = 07f30387349c2537f359cdb6d7ee133f87f3d3b33efa758161c0b95466b36613`).
- Stage A DEV bundle (`git_hash = 7ac6294d7bb6`) and all 6 completed blind rating sheets (`gemini_sheets_two_pass_llm_judge`, transparently labeled as LLM-judge, not human native speakers) are ingested and committed in Phase 7 (`89a29d3`).
- Held-out TEST splits MUST be evaluated **ONCE** on the frozen commit.

## Exact Steps (Colab T4 High-RAM)
1. Open the notebook directly in Google Colab:
   - `https://colab.research.google.com/github/Wolf-24-22/p11/blob/main/notebooks/stageB_colab.ipynb`
2. Select **Runtime -> Change runtime type -> T4 GPU** (High-RAM recommended).
3. Run **Cells 1 to 5** in order:
   - Cell 1 confirms CUDA GPU.
   - Cell 2 mounts Google Drive at `MyDrive/p11_stageB_out`.
   - Cell 3 clones/pulls this exact frozen repo commit and verifies `docs/PROTOCOL.md` SHA-256 matches `results/protocol_freeze.json`.
   - Cell 4 runs `eval.run_test.run_one_shot_test(...)` (per-seed/per-arm resumable checkpoints on Drive if disconnected before completion; permanently locked once complete).
   - Cell 5 packages `MyDrive/p11_stageB_out/stageB_bundle.tar.gz` (`< 50 MB`, raw caches excluded, SHA-256 manifest + `test_eval_lock.json` included).
4. Download `stageB_bundle.tar.gz` from Google Drive and place it at:
   - `data_cache\stageB_return\stageB_bundle.tar.gz` (or leave it in `Downloads\` and tell me `"done"`).

## Exact Resume Command (PowerShell)
```powershell
$env:PYTHONUTF8=1
.\.venv\Scripts\python.exe -m eval.stage_b --ingest --bundle data_cache\stageB_return\stageB_bundle.tar.gz --results-dir results
```
Then tell me to proceed to **Phase 9** (execute `notebooks/analysis.ipynb` on real `results/`, refresh `demo/app.py`, finalize `README.md` and `FINAL_STATUS.md`).
