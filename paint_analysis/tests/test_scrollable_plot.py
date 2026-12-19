from matplotlib.figure import Figure
from scrollable_plot import minimum_plot_size, ScrollablePlot
from types import SimpleNamespace
from unittest.mock import Mock


def test_large_gallery_gets_room_for_every_tile():
    boxes = [(x*100, x*100+100, y*50, y*50+50, y*8+x) for y in range(8) for x in range(8)]
    width, height = minimum_plot_size('Individual origami gallery', boxes, [])
    assert width == 1100
    assert height >= 8*140
    assert minimum_plot_size('Aligned density', boxes, []) == (1100, 700)


def test_other_plot_panels_keep_minimum_size():
    fig = Figure()
    axes = fig.subplots(4, 4).flat
    assert minimum_plot_size('Aligned density', [], axes) == (1100, 1200)


def test_viewport_resizes_content_and_scrolls_without_shrinking():
    viewport = Mock()
    viewport.winfo_width.return_value = 500
    viewport.winfo_height.return_value = 200
    owner = SimpleNamespace(viewport=viewport, item=1, minimum=(1400, 1200))
    ScrollablePlot._resize(owner)
    viewport.itemconfigure.assert_called_with(1, width=500, height=1200)
    viewport.configure.assert_called_with(scrollregion=(0, 0, 500, 1200))
    assert ScrollablePlot._wheel(owner, SimpleNamespace(delta=-120)) == 'break'
    viewport.yview_scroll.assert_called_with(1, 'units')
    ScrollablePlot._wheel(owner, SimpleNamespace(delta=120), horizontal=True)
    viewport.xview_scroll.assert_not_called()
    viewport.yview_scroll.assert_called_with(-1, 'units')


def test_whole_page_scroll_region_includes_controls_and_plot():
    viewport = Mock()
    viewport.winfo_width.return_value = 900
    viewport.winfo_height.return_value = 400
    content = Mock()
    content.winfo_reqwidth.return_value = 1400
    content.winfo_reqheight.return_value = 1650
    owner = SimpleNamespace(viewport=viewport, item=1, minimum=(1100, 700), content=content)
    ScrollablePlot._resize(owner)
    viewport.itemconfigure.assert_called_with(1, width=900, height=1650)
    viewport.configure.assert_called_with(scrollregion=(0, 0, 900, 1650))


def test_gallery_keeps_square_grid_at_every_width_and_on_last_page():
    from paint_analysis_gui import PaintAnalysisApp
    area = Mock()
    page_size = Mock()
    owner = SimpleNamespace(origami_plot_area=area, origami_gallery_page_size=page_size)
    settings = dict(rows=8, columns=12, spacing_x_nm=10, spacing_y_nm=5, padding_nm=10, pixel_size_nm=1)
    for side in (3, 4, 8):
        page_size.get.return_value = str(side*side)
        for width in (700, 1300):
            area.winfo_width.return_value = width
            for count in (side*side, side*side-2, 1):
                result = SimpleNamespace(origami_count=count)
                geometry = PaintAnalysisApp._origami_gallery_geometry(owner, result, settings, count)
                assert geometry[5:7] == (side, side)


def test_explicit_plot_height_validation():
    import pytest
    from scrollable_plot import parse_plot_height
    assert parse_plot_height(' AUTO ') is None
    assert parse_plot_height('1200') == 1200
    for value in ('', '0', '-1', '1.5', 'nan', 'inf'):
        with pytest.raises(ValueError):
            parse_plot_height(value)
