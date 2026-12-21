"""Shared RGB image artifacts for direct and Storage exports."""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from alignment_template_export import export_alignment_templates
from alignment_reconstruction import AlignmentModel, AlignmentSettings
from app_state import save_json
from gaussian_reconstruction import render_gaussian_overlay
from image_encoding import encoding_scheme, physical_reference_raster
from picklist_core import write_csv


def alignment_preview_designs(designs):
    """Give the alignment renderer zero-weight channels for a partial selection."""
    count = len(encoding_scheme(designs[0]['encoding_scheme']).channels)
    groups = [[d for d in designs if d['channel'] == c] for c in range(count)]
    def location(design):
        return design['x_shift'], design['y_shift'], design.get('replica_index', 0)
    keys = [[location(d) for d in group] for group in groups]
    if keys[0] and all(key == keys[0] for key in keys[1:]):
        return designs
    positions = {location(d): d for d in designs}
    result = []
    for channel, group in enumerate(groups):
        existing = {location(d): d for d in group}
        for key, reference in positions.items():
            if key in existing:
                result.append(existing[key])
                continue
            empty = deepcopy(reference)
            empty.update(channel=channel, name='absent_channel_{}_{}'.format(channel, reference['name']))
            for site in empty['image_sites']:
                site.update(replacement_fraction=0, effective_brightness=0)
            result.append(empty)
    return result


def export_image_artifacts(output, snapshot, runs, plate_exports):
    """Export reconstruction metadata and previews without writing synthesis files."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    export_alignment_templates(output / "alignment_templates", snapshot, runs)
    manifest = deepcopy(snapshot)
    manifest["alignment_template_directory"] = "alignment_templates"
    manifest["destination_plates"] = plate_exports
    manifest["runs"] = [{key: run[key] for key in ("run_name", "destination_plate_name", "destination_plate_size", "destination_wells", "destination_reassigned_utc", "transfer_count", "d_biotin", "id", "source_run_id", "barcode_experiment") if key in run} for run in runs]
    pixel_rows = []
    for design in snapshot["designs"]:
        for site in design["image_sites"]:
            pixel_rows.append({"design": design["name"], "color": design["color"],
                               "encoding_scheme": design["encoding_scheme"], "barcode_code": design["barcode_code"],
                               "barcode_bits": "".join(map(str, design["bits"])),
                               "x_shift": design["x_shift"], "y_shift": design["y_shift"],
                               **{key: design[key] for key in ("quadrant", "quadrant_x", "quadrant_y", "local_x_shift", "local_y_shift", "local_x_states", "local_y_states", "quadrant_normalization_weight", "quadrant_offset_x_nm", "quadrant_offset_y_nm") if key in design},
                               **{key: value for key, value in site.items() if key != "rgb"},
                               "R": site["rgb"][0], "G": site["rgb"][1], "B": site["rgb"][2]})
    write_csv(output / "pixel_assignments.csv", pixel_rows, list(pixel_rows[0]))
    for key in ("binned_rgb", "quantized_rgb"):
        raster = Image.new("RGB", (snapshot["geometry"]["columns"], snapshot["geometry"]["rows"]))
        raster.putdata([tuple(pixel) for row in snapshot[key] for pixel in row])
        if key == "quantized_rgb" and snapshot.get("color_processing", {}).get("linear_light"):
            from color_light import display_rgb
            raster = display_rgb(np.asarray(raster, dtype=float)/255, True)
        rotation = snapshot["origami_rotation_degrees_clockwise"]
        physical = physical_reference_raster(raster,snapshot["encoding_scheme"],rotation, snapshot["geometry"].get("active_image_columns"))
        raster = raster.rotate(-rotation, expand=True)
        raster.save(output / (key + ".png"))
        physical.save(output / (key + "_physical.png"))
    overlay_settings = snapshot["gaussian_reconstruction"]
    light_options = {key: overlay_settings.get(key, False) for key in ("linear_light", "normalize_designs", "compensate_area")}
    if snapshot.get("alignment_simulation"):
        alignment = snapshot["alignment_simulation"]
        preview_designs = alignment_preview_designs(snapshot["designs"])
        model = AlignmentModel(preview_designs, AlignmentSettings(**alignment["alignment"]),
                               overlay_settings["fwhm_nm"], overlay_settings["exposure"], seed=alignment["model_seed"], **light_options)
        overlay = model.expected(preview_designs)
        example = model.example(preview_designs, snapshot["alignment_example_seed"])
        example.rgb.save(output / "alignment_example.png")
        np.savez_compressed(output / "alignment_example_density.npz", density=example.density,
                            pixel_x_nm=example.metadata["raster_pixel_x_nm"], pixel_y_nm=example.metadata["raster_pixel_y_nm"])
        render_gaussian_overlay(snapshot["designs"], model.fwhm, model.exposure, **light_options).rgb.save(output / "ideal_alignment.png")
    else:
        overlay = render_gaussian_overlay(snapshot["designs"], overlay_settings["fwhm_nm"], overlay_settings["exposure"], **light_options)
    overlay.rgb.save(output / "gaussian_reconstruction.png")
    np.savez_compressed(output / "gaussian_reconstruction_density.npz",
                        density=overlay.density, pixel_x_nm=overlay.metadata["raster_pixel_x_nm"],
                        pixel_y_nm=overlay.metadata["raster_pixel_y_nm"])
    manifest["gaussian_reconstruction"] = overlay.metadata
    save_json(output / "image_manifest.json", manifest)
    return manifest
