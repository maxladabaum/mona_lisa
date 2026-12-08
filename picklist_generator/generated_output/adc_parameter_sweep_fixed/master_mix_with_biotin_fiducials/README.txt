MASTER MIX PLAN: 256 reactions, 50 uL each, no excess included.

Use the same stock solutions and buffers as the exported recipes: scaffold 400 nM in 0.1X TE; 10X TE; 100 mM Mg; 100 mM Na; DI water; 200 uM biotin stocks; 200 uM fiducial stocks.

1. Prepare the common master mix listed in master_mix_components.csv. For 256 reactions, each of the 8 biotin stocks contributes 3.2 uL from the ORIGINAL PAINT plate at 200 uM; each of the 6 fiducial stocks contributes 3.2 uL at 200 uM. The biotin SourcePlate8 P17-P24 positions are 20 uM working-stock references only: use the Original PAINT plate well column for the 200 uM stocks. DI water has been increased to compensate for the smaller biotin and fiducial volumes. Total common master mix: 9945.6 uL.
2. Use the three picklists ending _without_biotin_fiducials.csv in this folder. They omit all biotin and fiducial transfers. Original picklists have not been edited; do not use them with this master mix because that would double these staples.
3. Each run receives 38.85 uL of common master mix, its remaining picklist staples, and its individual additional 10X TE and DI water amounts from per_run_additions.csv. These sum to 50 uL for every run.
4. Across all runs, additional top-ups total 93.44 uL 10X TE and 840.96 uL DI water. Do not pool these top-ups into the common master mix: their amounts vary by run.

If the original picklists have already been transferred, their wells already contain the biotin and fiducials; use the original mixing recipes instead of adding these staples again.

Quantities exclude pipetting excess/dead volume. All original picklists, recipes, and the manifest are unchanged.

The master_mix_components.csv also includes a 300-reaction column (17.1875% excess over 256): each biotin stock 3.75 uL, each fiducial stock 3.75 uL, DI water 7865.25 uL, total master mix 11655 uL. Both biotin and fiducial stock concentrations are 200 uM, giving 50 nM of each staple in the final 50 uL reaction.
