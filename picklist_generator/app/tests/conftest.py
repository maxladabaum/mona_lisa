"""Keep existing workflow tests noninteractive at the destination-choice prompt."""
import sys

import pytest

import destination_assignment
import export_directory
from itertools import count


@pytest.fixture(autouse=True)
def named_export_folders(monkeypatch):
    # Existing export workflows now ask for a folder name after the parent picker.
    # Tests of the prompt itself override this stub explicitly.
    names = count(1)
    monkeypatch.setattr(export_directory, 'ask_export_name', lambda *_args, **_kwargs: 'export_{}'.format(next(names)))


@pytest.fixture(autouse=True)
def automatic_destination_choice(monkeypatch, request):
    # Picker-specific tests can exercise the actual dialog; existing workflow
    # tests retain their automatic assignment behavior without waiting for clicks.
    if request.module.__name__ == 'test_destination_assignment':
        return

    def choose(parent, runs, plate, used, start_well, plate_size=384):
        return destination_assignment.automatic_destination_wells(
            len(destination_assignment.assignment_slots(runs)), used, start_well, plate_size)

    monkeypatch.setattr(destination_assignment, 'choose_destination_wells', choose)
    view = sys.modules.get('rgb_image_view')
    if view is not None:
        monkeypatch.setattr(view, 'choose_destination_wells', choose)
