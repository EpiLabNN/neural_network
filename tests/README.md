# Shared pipeline checks

This directory contains the portable scientific and integration checks used for
Alan's confirmation handoff. Keep the EpiLab component repositories as sibling
folders, then run from the workspace root:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s neural_network/tests -v
```

The suite checks simulator invariants, dataset round trips and splits, baseline
recovery, network learning and serialization, validation isolation, tuning order,
and a small end-to-end experiment.
