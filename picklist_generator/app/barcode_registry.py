"""Persistent reservations for origami codes within a decoding experiment."""
from image_encoding import BARCODE_SCHEMA_KEYS
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import random
from uuid import uuid4

from image_encoding import default_barcode_schema, validate_barcode_schema, validate_supported_bit_count


def now():
    return datetime.now(timezone.utc).isoformat()


def location(name):
    match = re.fullmatch(r'(?:U-Apt|U-PAINT)_(H\d{2}-\d{2})(?:_R1)?', name)
    return match[1] if match else None


def layout(schema, count):
    schema = validate_barcode_schema(schema, count)
    return [group['sites'] for group in schema[BARCODE_SCHEMA_KEYS[count]]]


def decode(schema, count, fractions):
    groups = layout(schema, count)
    for site in schema.get('always_on_sites', []):
        if not math.isclose(fractions.get(site, 0), 1, abs_tol=1e-9):
            raise ValueError('Missing or partial fiducial: ' + site)
    bits = []
    for index, sites in enumerate(groups, 1):
        values = [fractions.get(site, 0) for site in sites]
        if all(math.isclose(v, 0, abs_tol=1e-9) for v in values):
            bits.append(0)
        elif all(math.isclose(v, 1, abs_tol=1e-9) for v in values):
            bits.append(1)
        else:
            raise ValueError('Invalid bit {}: all grouped sites must be fully ON or fully OFF ({}).'.format(index, ', '.join(sites)))
    return ''.join(map(str, bits))


def record(schema, count, fractions, experiment, run_id, run_name='', plate='', wells=(), origin='manual'):
    experiment = experiment.strip()
    if not experiment:
        raise ValueError('Enter an experiment/pool name for barcode checking.')
    schema = validate_barcode_schema(schema, count)
    bits = decode(schema, count, fractions)
    groups = layout(schema, count)
    # Compare physical site groups, independent of bit labels/order or schema name.
    layout_key = sorted(sorted(group) for group in groups)
    on_sites = sorted(site for bit, group in zip(bits, groups) if bit == '1' for site in group)
    return dict(id=run_id, experiment=experiment, run_name=run_name, origin=origin,
                destination_plate_name=plate, destination_wells=list(wells), bits=bits,
                schema=schema, bit_count=count, fractions=dict(fractions), layout_key=layout_key,
                on_sites=on_sites, created_utc=now(), released=False)


def from_rgb(run, experiment):
    design = run['image_design']
    count = len(design['barcode_sites'])
    schema = default_barcode_schema()
    schema['name'] = 'RGB design barcode schema'
    schema[BARCODE_SCHEMA_KEYS[count]] = [
        dict(bit=i+1, sites=['-'.join(site) for site in group]) for i, group in enumerate(design['barcode_sites'])]
    schema['always_on_sites'] = ['-'.join(site) for site in design.get('always_on_sites', [])]
    fractions = {location(name): value for name, value in design['site_fractions'].items() if location(name)}
    identity = run.get('source_run_id') or run.get('id')
    if not identity:
        identity = hashlib.sha256(json.dumps([design, run.get('destination_plate_name'), run.get('destination_wells')], sort_keys=True).encode()).hexdigest()
    return record(schema, count, fractions, experiment, identity, run.get('run_name', design['name']),
                  run.get('destination_plate_name', ''), run.get('destination_wells', []), 'RGB')


def storage_records(items):
    """All assigned codes in Storage, including records from other experiments."""
    result = []
    for item in items:
        if item.get('barcode_record'):
            result.append(item['barcode_record'])
        elif item.get('image_design'):
            result.append(from_rgb(item, item.get('barcode_experiment', 'Default')))
    return result


def check_storage_unique(candidate, records):
    for entry in records:
        if entry['id'] == candidate['id']:
            continue
        if entry['bits'] == candidate['bits'] or set(entry['on_sites']) == set(candidate['on_sites']):
            raise ValueError('Already used in Storage: code {} conflicts with {} on {}.'.format(
                candidate['bits'], entry['run_name'], entry['destination_plate_name']))


class BarcodeRegistry:
    def __init__(self, path):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'format':'origami-barcode-registry-v1','entries':[],'events':[]}
        if self.state.get('format') != 'origami-barcode-registry-v1':
            raise ValueError('Unsupported barcode registry format.')

    @property
    def entries(self):
        return self.state['entries']

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + '.tmp')
        temporary.write_text(json.dumps(self.state, indent=2) + '\n')
        temporary.replace(self.path)

    def reconcile_storage(self, records, *, save=True):
        """Make active reservations exactly match Storage, retaining released history."""
        wanted = {(record['experiment'], record['id']): deepcopy(record) for record in records}
        updates, releases = [], []
        for existing in self.entries:
            key = (existing['experiment'], existing['id'])
            current = wanted.pop(key, None)
            if current is None:
                if not existing.get('released'):
                    releases.append(existing)
                continue
            current['released'] = False
            # Legacy RGB records are reconstructed on demand; their generated
            # timestamp must not cause a write on every availability check.
            current['created_utc'] = existing.get('created_utc', current['created_utc'])
            if current != existing:
                updates.append((existing, current))
        changes = dict(added=len(wanted), updated=len(updates), released=len(releases))
        if not any(changes.values()):
            return changes

        # Circle clicks check availability even when Storage is unchanged.
        # Copy the potentially large history only when rollback may be needed.
        before = deepcopy(self.state) if save else None
        added, updated, released = [], [], []
        for existing in releases:
            existing['released'] = True
            released.append(dict(experiment=existing['experiment'], id=existing['id']))
        for existing, current in updates:
            updated.append(deepcopy(existing))
            existing.clear()
            existing.update(current)
        for key, current in wanted.items():
            current['released'] = False
            self.entries.append(current)
            added.append(dict(experiment=key[0], id=key[1]))
        self.state['events'].append(dict(action='reconcile_storage', time=now(),
                                         added=added, released=released, previous_records=updated))
        if save:
            try:
                self.save()
            except OSError:
                self.state = before
                raise
        return changes

    def check(self, candidate, additional=()):
        for entry in [*self.entries, *additional]:
            if entry.get('released') or entry['experiment'] != candidate['experiment'] or entry['id'] == candidate['id']:
                continue
            description = '{} · {} {}'.format(entry['run_name'], entry['destination_plate_name'], ', '.join(entry['destination_wells']))
            if entry['layout_key'] != candidate['layout_key']:
                raise ValueError('Incompatible barcode layouts in experiment {!r}: {}. For a separately decoded batch, enter a new Experiment / pool name in RGB run settings. Samples pooled together must use the same decoding schema. Starting a fresh destination plate does not reset barcode reservations.'.format(candidate['experiment'], description))
            if entry['on_sites'] == candidate['on_sites']:
                # Explicit Storage copies are repeat syntheses of one design.
                # Keep separate records/wells without permitting unrelated code reuse.
                if (entry.get('replicate_of') or entry['id']) == (candidate.get('replicate_of') or candidate['id']):
                    continue
                raise ValueError('Already used: code {} conflicts with {}.'.format(candidate['bits'], description))

    def unused_record(self, template, stored=(), additional=(), even_parity=False, *, randomize=False, exclude_bits=()):
        """Find a globally unused Storage code without reserving it or changing inputs."""
        groups = layout(template['schema'], template['bit_count'])
        # Reject incompatible active layouts once, before searching a large code space.
        for entry in [*self.entries, *additional]:
            if (not entry.get('released') and entry['experiment'] == template['experiment']
                    and entry['layout_key'] != template['layout_key']):
                raise ValueError('Incompatible barcode layouts in experiment {!r}. Use the same schema or a separate experiment.'.format(template['experiment']))
        data_bits = len(groups) - int(even_parity)
        codes = range(1 << data_bits)
        if randomize:
            validate_supported_bit_count(len(groups))
            codes = list(codes)
            random.shuffle(codes)
        excluded_available = False
        for code in codes:
            bits = format(code, '0{}b'.format(data_bits))
            if even_parity:
                bits += str(sum(map(int, bits)) % 2)
            fractions = dict(template['fractions'])
            fractions.update({site: float(bit) for bit, group in zip(bits, groups) for site in group})
            fractions.update({site: 1.0 for site in template['schema'].get('always_on_sites', [])})
            candidate = record(template['schema'], len(groups), fractions, template['experiment'], template['id'],
                               template['run_name'], template['destination_plate_name'], template['destination_wells'], template['origin'])
            try:
                check_storage_unique(candidate, [*stored, *additional])
                self.check(candidate, additional)
            except ValueError as exc:
                if 'Already used' in str(exc):
                    continue
                raise
            if bits in exclude_bits:
                excluded_available = True
                continue
            return candidate
        if excluded_available:
            raise ValueError('No different unused barcode is available. The current selection was kept.')
        detail = ''
        if 4 <= len(groups) <= 8:
            counts = self.capacity(template, stored, additional, even_parity)
            detail = ('\nOf {total} possible codes: {storage} blocked by Storage/clipboard, '
                      '{reservations} additional codes reserved in pool {pool!r}, and '
                      '{batch} selected for this pending batch. {available} remain available.').format(
                          **counts, pool=template['experiment'])
        raise ValueError('All codes in this {}-bit schema are used or reserved.{}\n'
                         'Remove obsolete runs from Storage to release their codes, or reduce the batch size. '
                         'Storage is the repository for used codes. Nothing was saved.'.format(len(groups), detail))

    def capacity(self, template, stored=(), additional=(), even_parity=False):
        """Count distinct available patterns, separating historical and batch reservations."""
        groups = layout(template['schema'], template['bit_count'])
        validate_supported_bit_count(len(groups))
        stored = [r for r in stored if r['id'] != template['id']]
        active = [r for r in self.entries if not r.get('released') and
                  r['experiment'] == template['experiment'] and r['id'] != template['id']]
        pending = [r for r in additional if r['id'] != template['id']]
        stored_bits, stored_sites = {r['bits'] for r in stored}, {frozenset(r['on_sites']) for r in stored}
        pending_bits, pending_sites = {r['bits'] for r in pending}, {frozenset(r['on_sites']) for r in pending}
        reserved_sites = {frozenset(r['on_sites']) for r in active}
        data_bits = len(groups) - int(even_parity)
        counts = dict(total=1 << data_bits, storage=0, reservations=0, batch=0, available=0)
        for code in range(1 << data_bits):
            bits = format(code, '0{}b'.format(data_bits))
            if even_parity:
                bits += str(sum(map(int, bits)) % 2)
            sites = frozenset(site for bit, group in zip(bits, groups) if bit == '1' for site in group)
            category = ('storage' if bits in stored_bits or sites in stored_sites else
                        'reservations' if sites in reserved_sites else
                        'batch' if bits in pending_bits or sites in pending_sites else 'available')
            counts[category] += 1
        return counts

    def unstored_entries(self, stored, experiment):
        """Only reservations whose identity and barcode are both absent from Storage."""
        ids = {r['id'] for r in stored}
        bits = {r['bits'] for r in stored}
        sites = {frozenset(r['on_sites']) for r in stored}
        return [r for r in self.entries if r['experiment'] == experiment and not r.get('released')
                and r['id'] not in ids and r['bits'] not in bits and frozenset(r['on_sites']) not in sites]

    def release_unstored(self, stored, experiment):
        entries = self.unstored_entries(stored, experiment)
        if not entries:
            return 0
        before = deepcopy(self.state)
        for entry in entries:
            entry['released'] = True
        self.state['events'].append(dict(action='release_unstored', time=now(), experiment=experiment,
                                         ids=[entry['id'] for entry in entries]))
        try:
            self.save()
        except OSError:
            self.state = before
            raise
        return len(entries)

    def reserve(self, records, check=True):
        records = list(records)
        if check:
            for index, entry in enumerate(records):
                self.check(entry, records[:index])
        known = {(entry['experiment'], entry['id']):entry for entry in self.entries}
        additions = []
        updated = False
        for entry in records:
            key = (entry['experiment'], entry['id'])
            if key in known:
                existing = known[key]
                if not existing.get('released') and existing['on_sites'] == entry['on_sites'] and existing['layout_key'] == entry['layout_key']:
                    for field in ('run_name','destination_plate_name','destination_wells'):
                        if existing[field] != entry[field]:
                            existing[field] = deepcopy(entry[field]); updated = True
                continue
            if not check and entry['destination_plate_name'] and entry['destination_wells'] and any(
                old['experiment'] == entry['experiment'] and old['run_name'] == entry['run_name']
                and old['destination_plate_name'] == entry['destination_plate_name']
                and old['destination_wells'] == entry['destination_wells']
                and old['layout_key'] == entry['layout_key'] and old['on_sites'] == entry['on_sites']
                for old in [*self.entries,*additions]):
                continue # Older manifests lack run IDs; identify the same physical run.
            additions.append(deepcopy(entry)); known[key] = additions[-1]
        if additions:
            self.entries.extend(additions)
            self.state['events'].append(dict(action='reserve' if check else 'import', time=now(), ids=[r['id'] for r in additions]))
        if additions or updated:
            self.save()
        return len(additions)

    def release(self, entry):
        entry['released'] = True
        self.state['events'].append(dict(action='release', time=now(), id=entry['id'], experiment=entry['experiment']))
        self.save()

    def import_payload(self, payload, experiment):
        records = []
        if not isinstance(payload, dict):
            raise ValueError('Barcode import must be a JSON object.')
        if payload.get('format') == 'origami-barcode-registry-v1':
            for entry in payload['entries']:
                if not entry.get('released'):
                    records.append(record(entry['schema'], entry['bit_count'], entry['fractions'], experiment,
                        entry['id'], entry['run_name'], entry['destination_plate_name'], entry['destination_wells'], entry.get('origin','import')))
                    if entry.get('replicate_of'):
                        records[-1]['replicate_of'] = entry['replicate_of']
        elif payload.get('format') == 'origami-rgb-image-v2':
            runs = {run['run_name']: run for run in payload.get('runs', [])}
            for design in payload['designs']:
                run = dict(runs.get(design['name'], {}), image_design=design)
                records.append(from_rgb(run, experiment))
        else:
            raise ValueError('Choose image_manifest.json or an exported barcode registry JSON.')
        if not records:
            raise ValueError('This file contains no active barcode records.')
        return self.reserve(records, check=False)
