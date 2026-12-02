MASTER MIX PLAN: 256 reactions, 50 uL each, no excess included.

Use the same stock solutions and buffers as the exported recipes: scaffold 400 nM in 0.1X TE; 10X TE; 100 mM Mg; 100 mM Na; DI water; the existing biotin/fiducial stocks.

1. Prepare the common master mix listed in master_mix_components.csv. Each biotin and fiducial stock contributes 32 uL (14 individual stocks). Total common master mix: 9945.6 uL.
2. Use the three picklists ending _without_biotin_fiducials.csv in this folder. They omit all biotin and fiducial transfers. Original picklists have not been edited; do not use them with this master mix because that would double these staples.
3. Each run receives 38.85 uL of common master mix, its remaining picklist staples, and its individual additional 10X TE and DI water amounts from per_run_additions.csv. These sum to 50 uL for every run.
4. Across all runs, additional top-ups total 93.44 uL 10X TE and 840.96 uL DI water. Do not pool these top-ups into the common master mix: their amounts vary by run.

If the original picklists have already been transferred, their wells already contain the biotin and fiducials; use the original mixing recipes instead of adding these staples again.

Quantities exclude pipetting excess/dead volume. All original picklists, recipes, and the manifest are unchanged.
