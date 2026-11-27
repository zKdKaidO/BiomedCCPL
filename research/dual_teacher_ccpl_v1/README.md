# Training-only dual-Teacher CCPL pilot

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File F:\BiomedCCPL\research\dual_teacher_ccpl_v1\run_local_gpu.ps1
```

Add `-PreflightOnly` to prepare, test and freeze the protocol. Full mode runs M2–M5 for K=1/4/16, seed1, 50 epochs: 12 new trainings and 16,800 optimizer updates. Six exact M0/M1 states and their already completed validation predictions are referenced from the preserved static pilot. See `docs/dual_teacher_ccpl_v1/REUSE_AUDIT.json` for equivalence evidence.

Student construction literally reuses the working CCPL factory. All methods have 38 trainable tensors / 14,782,464 parameters. Both new Teachers are frozen, independent of Student outputs, and absent from new Student inference. M1 alone retains its earlier fixed medical Query anchor as the required direct-anchor comparator. NC contributes no inference logits.

`SELECTED_KNOWLEDGE.json` contains the exact accepted descriptions/provenance. `teacher_bank.pt` caches text features; `TRAIN_TEACHER_CACHE.pt` contains canonical TRAIN-only diagnostic targets. Actual training targets use each augmented image, sharing the frozen visual encoder through the established eval/no_grad/mode-restoration helper.

`AUTHORIZED_SPLIT.json` is a restricted view of the existing split, not a new partition. Its TRAIN/VAL identities are unchanged; TEST records are not decoded or selected. The established loader/evaluator receives this restricted metadata view with the same source root and transforms. TEST has no supported endpoint.

Successful states are hash-verified and skipped. Interrupted training resumes from atomic ten-epoch checkpoints containing model/optimizer/scheduler/RNG state. Source/input/configuration hashes are frozen in `docs/dual_teacher_ccpl_v1/PROTOCOL.json`. Logs remain local; inspect failures via the runner's reported log path.

All TRAIN diagnostics finish before fresh final-checkpoint validation. New states receive one fixed epoch50 validation pass; reused states are not scored again. Results, raw predictions, confusion matrices, config/checkpoint bindings and status appear under `results/`. Reports are under `F:\BiomedCCPL\docs\dual_teacher_ccpl_v1`.

M1 is a practical existing comparator, not a matched text-content control: it uses the previous 28 universal concepts and fixed stage anchors; Teacher 2 uses 45 level-organized context concepts plus diagnostic class references. M3 therefore isolates the guided-context objective rather than a completely disjoint shared-only text source. M4/M5 do have identical capacity and Teacher sources, with only detached weighting changed.

This is exploratory development validation, not independent test performance, clinical verification or statistical superiority. No extra seed, coefficient search or post-validation training is performed.
