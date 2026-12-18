"""A fixed, full-design RGB reference for comparing ON-threshold reconstructions."""
import numpy as np
from scipy.ndimage import gaussian_filter

from classification_design import DesignManifest, design_fwhm_nm, simulated_design_density
from fiducial_normalization import fiducial_definition, simulated_reference
from origami_composite import (orient_section, image_region_weights, section_blend_weights,
                              uniform_fill_fraction, _orient_composite_raster)
from density_rmse import compare_aligned_rgb
from threshold_sweep import check_cancel


def canonical_raster(array, settings):
    if settings.mirror_y:
        array = array[::-1]
    if settings.mirror_x:
        array = array[:, ::-1]
    return np.rot90(array, int(settings.rotation_deg)//90)


def rgb_preview(density):
    peak = float(np.max(density))
    return np.rint(np.clip(density / max(peak, 1e-30), 0, 1)*255).astype(np.uint8)


class FullImageReference:
    """The reference includes every manifest design, independent of acceptance.

    One expected origami per design: measured count/brightness biases therefore
    remain visible. Missing classes are zero measured signal, never masked out.
    """
    def __init__(self, manifest, results, mappings, grids, settings, measured_result,
                 fwhm=None, cancelled=lambda: False, progress=lambda text: None):
        if not manifest:
            raise ValueError('Load the image manifest to score the full simulated RGB image.')
        if any(uniform_fill_fraction(mapping) is not None for mapping in mappings.values()):
            raise ValueError('Disable synthetic excluded-section fills before ranking measured image RMSE.')
        self.settings = settings
        self.fwhm = design_fwhm_nm(manifest, fwhm)
        index = DesignManifest(manifest)
        by_code = {}
        for name in results:
            code = mappings.get(name, {}).get('code', '')
            if code not in index.by_code:
                if not mappings.get(name, {}).get('include', True):
                    continue
                raise ValueError(f'{name}: choose a manifest barcode code before scoring RGB error.')
            if code in by_code:
                previous = by_code[code]
                if mappings[previous].get('include', True) and mappings[name].get('include', True):
                    raise ValueError('Duplicate mapped barcode codes cannot define a full-image reference.')
                if not mappings[name].get('include', True):
                    continue
            by_code[code] = name
        base_name = next(iter(results))
        self.sections = []
        for code, design in index.by_code.items():
            check_cancel(cancelled)
            name = by_code.get(code)
            params = dict(results[name or base_name]['params'])
            grid = grids[name or base_name]
            mapping = dict(mappings[name]) if name else dict(
                code=code, color={'R1 R': 'Red', 'R1 G': 'Green', 'R1 B': 'Blue'}[design['color']],
                x_shift_nm=design['x_shift_nm'], y_shift_nm=design['y_shift_nm'])
            layout = index.mapped_layout(name or design['name'], grid, params, mapping)
            local = np.column_stack((layout['points'][:, 0]-settings.left_nm,
                                     settings.top_nm-layout['points'][:, 1]))
            alignment_mirrors = (bool(params.get('mirror_all_templates', False)),
                                 bool(params.get('mirror_template_y', False)))
            # Measured reconstruction restores the design orientation after
            # extraction from a reflected alignment frame. Match that step.
            for axis, length in enumerate((settings.width_nm, settings.height_nm)):
                if alignment_mirrors[axis]:
                    local[:, axis] = length - local[:, axis]
            points, size = orient_section(local, settings.width_nm, settings.height_nm, mapping, clip=False)
            shift = np.array([mapping['x_shift_nm'], mapping['y_shift_nm']], float)
            margin = settings.blend_margin
            if int(float(mapping.get('rotation_deg', 0))) in (90, 270): margin = margin[::-1]
            gain = float(mapping.get('brightness', 1))
            if settings.fiducial_normalization:
                definition = fiducial_definition(name or design['name'], {'params': params}, grid, manifest, mapping)
                gain /= simulated_reference(definition, settings.fiducial_radius_nm, self.fwhm)
            marks = layout['points'][layout['roles'] != 'canvas']
            self.sections.append(dict(name=design['name'], mapping=mapping, shift=shift, size=np.array(size),
                margin=margin, layout=dict(points=points+shift, fractions=layout['fractions']),
                gain=gain, exclusions=marks, alignment_mirrors=alignment_mirrors))
        measured = canonical_raster(measured_result['density'], settings)
        self.measured_origin = np.array(measured_result['report']['pre_rotation_origin_nm'], float)
        self.measured_shape = measured.shape
        pixel = settings.pixel_nm
        pad = 4*(settings.sigma_nm+settings.global_sigma_nm)
        lower = np.min([section['shift']-section['margin'] for section in self.sections], axis=0)-pad
        upper = np.max([section['shift']+section['size']+section['margin'] for section in self.sections], axis=0)+pad
        lower = np.minimum(lower, self.measured_origin)
        upper = np.maximum(upper, self.measured_origin + np.array(measured.shape[1::-1])*pixel)
        lower_bin = np.floor((lower-self.measured_origin)/pixel).astype(int)
        upper_bin = np.ceil((upper-self.measured_origin)/pixel).astype(int)
        self.origin = self.measured_origin + lower_bin*pixel
        width, height = upper_bin-lower_bin
        if width*height > 4_000_000:
            raise ValueError('The full simulated canvas exceeds four million pixels. Increase Output pixel (nm).')
        self.offset = -lower_bin
        self.density = np.zeros((height, width, 3), float)
        blend_total = np.zeros_like(self.density) if settings.normalize_overlap and np.any(settings.blend_margin) else None
        for number, section in enumerate(self.sections, 1):
            check_cancel(cancelled)
            progress(f'Simulating full-image reference: {number}/{len(self.sections)} designs')
            shift, size, margin = (section[key] for key in ('shift', 'size', 'margin'))
            section_pad = 4*settings.sigma_nm
            begin = np.maximum(0, np.floor((shift-margin-section_pad-self.origin)/pixel).astype(int))
            end = np.minimum([width, height], np.ceil((shift+size+margin+section_pad-self.origin)/pixel).astype(int))
            x0, y0 = begin
            x1, y1 = end
            if x1 <= x0 or y1 <= y0:
                continue
            extent = (self.origin[0]+x0*pixel, self.origin[0]+x1*pixel,
                      self.origin[1]+y0*pixel, self.origin[1]+y1*pixel)
            plane = simulated_design_density(section['layout'], extent=extent, shape=(y1-y0, x1-x0), fwhm_nm=self.fwhm)
            xs = extent[0]+(np.arange(x1-x0)+.5)*pixel
            ys = extent[2]+(np.arange(y1-y0)+.5)*pixel
            xx, yy = np.meshgrid(xs-shift[0], ys-shift[1])
            local = np.column_stack((xx.ravel(), yy.ravel()))
            # Invert the section's rotation/mirrors for the same extraction and
            # marker-transmission weights used in the measured reconstruction.
            basis, _ = orient_section(np.array([[0., 0.], [1., 0.], [0., 1.]]),
                settings.width_nm, settings.height_nm, section['mapping'], clip=False)
            transform = (basis[1:]-basis[0]).T
            original = (local-basis[0]) @ np.linalg.inv(transform).T
            for axis, length in enumerate((settings.width_nm, settings.height_nm)):
                if section['alignment_mirrors'][axis]:
                    original[:, axis] = length - original[:, axis]
            aligned = np.column_stack((original[:, 0]+settings.left_nm, settings.top_nm-original[:, 1]))
            inside = ((local >= -margin).all(axis=1) & (local < size+margin).all(axis=1))
            weights = image_region_weights(aligned, section['exclusions'], settings)*inside
            plane *= weights.reshape(plane.shape)
            if settings.sigma_nm:
                gaussian_filter(plane, settings.sigma_nm/pixel, mode='constant', output=plane)
            channel = ('Red', 'Green', 'Blue').index(section['mapping']['color'])
            self.density[y0:y1, x0:x1, channel] += section['gain']*plane
            if blend_total is not None:
                blend = (section_blend_weights(local, size, margin)*inside).reshape(plane.shape)
                if settings.sigma_nm:
                    gaussian_filter(blend, settings.sigma_nm/pixel, mode='constant', output=blend)
                blend_total[y0:y1, x0:x1, channel] += blend
        if blend_total is not None:
            self.density /= np.maximum(blend_total, 1)
        if settings.global_sigma_nm:
            gaussian_filter(self.density, (settings.global_sigma_nm/pixel, settings.global_sigma_nm/pixel, 0),
                            mode='constant', output=self.density)
        if not np.any(self.density > 0):
            raise ValueError('The simulated full image has no signal in the selected image region.')
        self.extent = (self.origin[0], self.origin[0]+width*pixel,
                       self.origin[1], self.origin[1]+height*pixel)

    def score(self, result):
        measured = canonical_raster(result['density'], self.settings)
        origin = result['report']['pre_rotation_origin_nm']
        if measured.shape != self.measured_shape or not np.allclose(origin, self.measured_origin):
            raise ValueError('Reconstruction geometry changed during the sweep; start a new sweep.')
        full = np.zeros_like(self.density)
        x, y = self.offset
        full[y:y+measured.shape[0], x:x+measured.shape[1]] = measured
        score = compare_aligned_rgb(full, self.density, self.extent)
        # Express the error map on the same scale as aggregate NRMSE:
        # the RMS of this per-pixel map is the full-image RGB NRMSE.
        m = full / full.sum()
        s = self.density / self.density.sum()
        error = 100*np.sqrt(np.mean((m-s)**2, axis=2))/np.sqrt(np.mean(s**2))
        orient = lambda array: _orient_composite_raster(array, self.settings.rotation_deg,
                                                       self.settings.mirror_x, self.settings.mirror_y)
        return score, orient(rgb_preview(full)), orient(error.astype(np.float32))

    def preview(self):
        return _orient_composite_raster(rgb_preview(self.density), self.settings.rotation_deg,
                                        self.settings.mirror_x, self.settings.mirror_y)
