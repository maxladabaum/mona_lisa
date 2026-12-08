RGB image bundles exported from Storage

Load image_manifest.json in PAINT Analysis for image reconstruction.
Load the PNGs in the corresponding alignment_templates/barcodes folder for classification.
Each bundle includes pixel_assignments.csv, target and reconstructed PNG previews,
and Gaussian density arrays. Saved alignment simulations also include their previews.
Reconstruction uses only the selected stored runs, with their current codes and positions.
Partial batches contribute zero for omitted designs. Target previews show source samples.
Picklists and mixing recipes are shared with the Storage export; follow storage_manifest.json
for transfer exclusions and master mix additions. No separate Save image batch is needed.

image_manifest.json
