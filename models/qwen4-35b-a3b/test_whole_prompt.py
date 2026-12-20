#!/usr/bin/env python3
"""Check a whole-prompt X1 HTTP receipt against a same-prompt reference.

Usage: python3 test_whole_prompt.py WHOLE_DIRECTORY REFERENCE_DIRECTORY
Each directory contains request.json and response.json. The candidate also
needs its native qwen4.manifest.txt. No model load or proof mode required.
"""
import json
from pathlib import Path
import sys


def verify(directory, reference):
    request = json.loads((directory / 'request.json').read_bytes())
    assert request == json.loads((reference / 'request.json').read_bytes())
    assert not request.get('salt_proof_state')
    answer = json.loads((directory / 'response.json').read_bytes())
    oracle = json.loads((reference / 'response.json').read_bytes())
    assert answer['choices'] == oracle['choices'] and answer['usage'] == oracle['usage']
    meta = answer['x_salt']
    for key in ('prompt_ids', 'token_ids', 'position'):
        assert meta[key] == oracle['x_salt'][key], key
    assert meta['assistant'] == 'off' and meta['spec_width'] == 1
    rows = len(meta['prompt_ids'])
    tiles = [min(512, rows - i) for i in range(0, rows, 512)]
    assert rows > 512 and meta['position'] == rows + len(meta['token_ids']) - 1
    assert meta['prefill_layers'] == 40 and meta['prefill_lookahead_reads'] == 40 * 256
    assert not meta['prefill_correction_reads'] and not meta['retained_dense_bytes']
    banks = 3
    bank_bytes = meta['expert_arena_bytes'] // banks
    assert bank_bytes * banks == meta['expert_arena_bytes']
    readers, releases, cells, visits, resources = {}, {}, {}, [], []
    execution = None
    nodes = 0
    with (directory / 'qwen4.manifest.txt').open() as trace:
        next(trace)
        header = next(trace)
        assert 'dropped=0 ' in header
        for line in trace:
            if line.startswith('C '):
                _, index, kind, _, layer, *_ = line.split()
                cells[int(index)] = (int(layer), int(kind))
            elif line.startswith('P '):
                b = line.split()
                if b[2] == '1':
                    assert execution is None and int(b[4]) == 0 and int(b[5]) == rows
                    assert int(b[8]) == 0 and int(b[10]) == rows
                    execution = int(b[1])
            elif line.startswith('N '):
                nodes += 1
                b = line.split()
                if int(b[7]) != execution:
                    continue
                layer, kind, first, count, status, start, end, value = map(
                    int, (b[4], b[5], b[8], b[9], b[10], b[11], b[12], b[14]))
                if b[1] == 'cpu_cell':
                    assert not status and cells[first] == (layer, kind)
                    visits.append((first, count, start, end))
                elif b[1] == 'extent' and kind in (1, 15):
                    key = layer, kind, first
                    assert key not in readers and 0 <= first < 8 and count > 0
                    assert 0 < start <= end and value > 0
                    readers[key] = start, end, value
                elif b[1] == 'stage' and kind in (94, 95):
                    assert (layer, kind) not in releases and start == end
                    assert first == layer % banks and count == banks
                    expected = (meta['expert_arena_bytes'] + first * meta['dense_bank_bytes']
                                if kind == 94 else first * bank_bytes)
                    assert value == expected
                    releases[layer, kind] = start
                elif b[1] == 'resource':
                    resources.append((layer, value))
    assert execution is not None and nodes == int(header.split('records=')[1].split()[0])
    assert len(readers) == 40 * 2 * 8 and len(releases) == 40 * 2
    assert resources == [(layer, bank_bytes if t == 0 else 0)
                         for layer in range(40) for t in range(len(tiles))]
    # Each layer has two compiled extents. Both must cover the entire
    # prompt in row order before the driver can enter the following layer.
    expected = [(i, n) for n in tiles for i in (0, 1)]
    for layer in range(40):
        indices = [i for i, (l, _) in cells.items() if l == layer]
        split = next(i for i in indices if cells[i][1] == 2)
        start = len(expected)
        for extent in (range(indices[0], split), range(split, indices[-1] + 1)):
            expected.extend((i, n) for n in tiles for i in extent)
        retired = releases[layer, 94]
        assert retired == releases[layer, 95]
        assert visits[len(expected)-1][2] <= retired <= visits[len(expected)-1][3]
        dense = [readers[layer, 1, w] for w in range(8)]
        experts = [readers[layer, 15, w] for w in range(8)]
        if layer >= banks:
            assert min(x[0] for x in dense) >= releases[layer-banks, 94]
        assert max(x[1] for x in dense) <= visits[start][3]
        first_gate = next(j for j in range(start, len(expected)) if cells[expected[j][0]][1] == 16)
        assert max(x[1] for x in experts) <= visits[first_gate][2]
        assert sum(x[2] for x in experts) == bank_bytes
        assert all(a[1] <= b[0] for a, b in zip(dense, experts))
    expected.extend((i, 1) for i in range(indices[-1] + 1, len(cells)))
    assert [(i, n) for i, n, _, _ in visits] == expected
    dense_bytes = sum(v[2] for (_, kind, _), v in readers.items() if kind == 1)
    assert dense_bytes == meta['rolling_dense_bytes']
    print(f'PASS rows={rows} tiles={tiles} loads=40 reuses={40-banks} '
          f'bytes={dense_bytes + 40 * bank_bytes} outputs={len(meta["token_ids"])}')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable the checks')
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
