"""One barcode layout per bit count, shared by RGB and manual replacements."""
from copy import deepcopy

from image_encoding import (BARCODE_SCHEMA_KEYS, ROWS, SUPPORTED_BARCODE_BITS, default_barcode_schema,
                            validate_barcode_schema, validate_supported_bit_count)


def validate_shared_schema(schema):
    value = validate_barcode_schema(schema)
    if not any(BARCODE_SCHEMA_KEYS[count] in schema for count in SUPPORTED_BARCODE_BITS):
        raise ValueError('A shared barcode schema must define 4, 5, 6, 7, or 8 bits.')
    return value


class SharedBarcodes:
    def __init__(self, config):
        self.config = config
        self.schemas = deepcopy(config.get('shared_barcode_schemas', {}))
        # RGB is authoritative when migrating the formerly independent tabs.
        self.legacy = (config.get('shared_barcode_base_schema') or config.get('image_barcode_schema')
                       or config.get('manual_barcode_schema'))

    def schema(self, count):
        validate_supported_bit_count(count)
        key = str(count)
        if key in self.schemas:
            return validate_barcode_schema(self.schemas[key])
        value = validate_barcode_schema(self.legacy) if self.legacy else default_barcode_schema(count)
        if count == 8:
            # Migrate the old generated, interleaved layout; retain explicit custom layouts.
            old_sites = [f'{row}-{column:02d}' for column in range(12, 6, -1) for row in ROWS]
            old_groups = [{'bit': i + 1, 'sites': old_sites[i::8]} for i in range(8)]
            if value.get(BARCODE_SCHEMA_KEYS[8], old_groups) == old_groups:
                standard = default_barcode_schema(8)
                value[BARCODE_SCHEMA_KEYS[8]] = standard[BARCODE_SCHEMA_KEYS[8]]
                value['always_on_sites'] = standard['always_on_sites']
                value['name'] = 'Standard barcode sites — 8 bits'
        return validate_barcode_schema(value)

    def save(self, count, schema):
        validate_supported_bit_count(count)
        value = validate_barcode_schema(schema)
        self.schemas[str(count)] = deepcopy(value)
        self.config.update(shared_barcode_schemas=deepcopy(self.schemas),
                           shared_barcode_base_schema=deepcopy(self.legacy or default_barcode_schema()),
                           image_barcode_schema=deepcopy(value), manual_barcode_schema=deepcopy(value),
                           manual_barcode_bits=count)
