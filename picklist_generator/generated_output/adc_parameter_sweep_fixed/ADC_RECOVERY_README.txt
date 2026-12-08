ADC parameter sweep: recovered analysis files

alignment_templates/barcodes/: 256 calibrated barcode PNGs and JSON sidecars.
alignment_templates/fiducials/: shared six-site fiducial PNG and JSON sidecar.
alignment_templates/manifest.json: barcode/template/run/well lookup.
image_manifest.json: original barcode identities and 40 programmed image sites per run.
pixel_assignments.csv: the same 10,240 image-site fractions in tabular form.

Load barcode PNGs for classification, then image_manifest.json for site/condition mapping.
These are 256 independent manual conditions, not tiles of one RGB image. All designs
use a common local 5-column x 8-row frame with zero XY shifts. Analyze conditions
separately; including them all in a composite overlays their different patterns.
Red is the display channel used for the single U-Apt R1 reporter. No source image,
composite placement, or original rendering settings have been invented.
Original barcode order, physical geometry (including the 10 nm central gap),
fiducials, site fractions and destination wells are preserved. Unselected image
sites are OFF; all site fractions were checked against original Echo transfers.

Every original file is copied unchanged. Existing recipe links in the original
storage manifest/barcode map are basenames; recipes live in adc_mixing_recipes/.
The new image manifest includes corrected relative recipe paths. Existing
master_mix_with_biotin_fiducials/ instructions and picklists remain unchanged.
