# Day One — Readiness Checklist

- [ ] 0.8B base loads and generates coherent responses.
- [ ] Base benchmark recorded with model revision and runtime settings.
- [ ] Router training dataset prepared, split, versioned, and checksummed.
- [ ] First PEFT LoRA training run completes and records configuration.
- [ ] Router adapter improves held-out routing accuracy over base.
- [ ] Evaluation harness records reproducible task-level and aggregate results.
- [ ] 10 Hz VRAM sampler produces a valid CSV during the measured run.

## Exit gate

Do not proceed to the other four adapters unless router demonstrates reproducible held-out improvement after a reasonable hyperparameter search. Otherwise stop and investigate.