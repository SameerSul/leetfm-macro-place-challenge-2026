"""Unselected CPU prototype reusing exact immutable pin contributions."""

import numpy as np
import torch
from numba import njit

from hierarchy_endpoint_batched import BatchedEndpointPressure


@njit(cache=False, inline="always")
def _horizontal(prefix, row, a, b):
    return prefix[row, max(a, b)] - prefix[row, min(a, b)]


@njit(cache=False, inline="always")
def _vertical(prefix, col, a, b):
    return prefix[max(a, b), col] - prefix[min(a, b), col]


@njit(cache=False, inline="always")
def _two(source, sink, nc, hp, vp):
    sy, sx, ty, tx = source // nc, source % nc, sink // nc, sink % nc
    return _horizontal(hp, sy, sx, tx) + _vertical(vp, tx, sy, ty)


@njit(cache=False, inline="always")
def _three(a, b, c, nr, nc, hp, vp):
    first, middle, last = a, b, c
    if first > middle:
        first, middle = middle, first
    if middle > last:
        middle, last = last, middle
    if first > middle:
        first, middle = middle, first
    if (a % nc) * nr + a // nc > (b % nc) * nr + b // nc:
        a, b = b, a
    if (b % nc) * nr + b // nc > (c % nc) * nr + c // nc:
        b, c = c, b
    if (a % nc) * nr + a // nc > (b % nc) * nr + b // nc:
        a, b = b, a
    x1, x2, x3 = a % nc, b % nc, c % nc
    y1, y2, y3 = a // nc, b // nc, c // nc
    case1 = x1 < x2 and x2 < x3 and min(y1, y3) < y2 and y2 < max(y1, y3)
    case2 = not case1 and x2 == x3 and x1 < x2 and y1 < min(y2, y3)
    if case1 or (not case2 and y2 == y3):
        return (
            _horizontal(hp, y1, x1, x2)
            + _horizontal(hp, y2, x2, x3)
            + _vertical(vp, x2, y1, y2)
            + _vertical(vp, x3, y2, y3)
        )
    if case2:
        return _horizontal(hp, y1, x1, x2) + _vertical(vp, x2, y1, max(y2, y3))
    ya, ym, yc = first // nc, middle // nc, last // nc
    return (
        _horizontal(hp, ym, min(x1, x2, x3), max(x1, x2, x3))
        + _vertical(vp, first % nc, ya, ym)
        + _vertical(vp, last % nc, ym, yc)
    )


@njit(cache=False, inline="always")
def _entry(unit, net, ptr, nets):
    start, stop = ptr[unit], ptr[unit + 1]
    end = stop
    while start < stop:
        mid = (start + stop) // 2
        if nets[mid] < net:
            start = mid + 1
        else:
            stop = mid
    return start if start < end and nets[start] == net else -1


@njit(cache=False)
def _cached_values(
    nets,
    query,
    source,
    partner,
    target,
    other_target,
    centers,
    position,
    refs,
    offsets,
    base_cells,
    starts,
    unit_ptr,
    unit_nets,
    entry_ptr,
    entry_pins,
    cell_ptr,
    cells,
    counts,
    low,
    low_owner,
    high,
    high_owner,
    weights,
    hp,
    vp,
    gw,
    gh,
    nr,
    nc,
    normalizer,
):
    output = np.empty((len(nets), 2), np.float64)
    grid = np.empty(nr * nc, np.int64)
    stamp = np.zeros(nr * nc, np.int64)
    touched = np.empty(nr * nc, np.int64)
    for row in range(len(nets)):
        net, q = nets[row], query[row]
        src, other = source[q], partner[q]
        generation, count = row + 1, 0
        for k in range(cell_ptr[net], cell_ptr[net + 1]):
            cell = cells[k]
            grid[cell], stamp[cell] = counts[k], generation
            touched[count] = cell
            count += 1
        lo = np.empty(2, np.float64)
        hi = np.empty(2, np.float64)
        for axis in range(2):
            lo[axis], hi[axis] = np.inf, -np.inf
            for k in range(3):
                owner = low_owner[net, axis, k]
                if owner != src and (other < 0 or owner != other):
                    lo[axis] = low[net, axis, k]
                    break
            for k in range(3):
                owner = high_owner[net, axis, k]
                if owner != src and (other < 0 or owner != other):
                    hi[axis] = high[net, axis, k]
                    break
        driver = base_cells[starts[net]]
        for side in range(2):
            unit = src if side == 0 else other
            if unit < 0:
                continue
            entry = _entry(unit, net, unit_ptr, unit_nets)
            if entry < 0:
                continue
            tx = target[q, 0] if side == 0 else other_target[q, 0]
            ty = target[q, 1] if side == 0 else other_target[q, 1]
            for j in range(entry_ptr[entry], entry_ptr[entry + 1]):
                pin = entry_pins[j]
                module = refs[pin]
                # Preserve the native add/subtract order and float32 API boundary.
                x = np.float64(np.float32(position[module, 0] + tx - centers[unit, 0]))
                y = np.float64(np.float32(position[module, 1] + ty - centers[unit, 1]))
                x, y = x + offsets[pin, 0], y + offsets[pin, 1]
                lo[0], lo[1] = min(lo[0], x), min(lo[1], y)
                hi[0], hi[1] = max(hi[0], x), max(hi[1], y)
                cell = min(nr - 1, max(0, int(y / gh))) * nc + min(nc - 1, max(0, int(x / gw)))
                if pin == starts[net]:
                    driver = cell
                    continue
                old = base_cells[pin]
                grid[old] -= 1
                if grid[old] < 0:
                    raise ValueError("cached sink occupancy underflow")
                if stamp[cell] != generation:
                    stamp[cell], grid[cell] = generation, 0
                    touched[count] = cell
                    count += 1
                grid[cell] += 1
        unique, first, second = 0, 0, 0
        routing = 0.0
        for k in range(count):
            cell = touched[k]
            if grid[cell] > 0 and cell != driver:
                if unique == 0:
                    first = cell
                elif unique == 1:
                    second = cell
                unique += 1
                routing += _two(driver, cell, nc, hp, vp)
        if unique == 2:
            routing = _three(driver, first, second, nr, nc, hp, vp)
        output[row, 0] = ((hi[0] - lo[0]) + (hi[1] - lo[1])) / normalizer * weights[net]
        output[row, 1] = routing * weights[net]
    return output


class CachedEndpointPressure(BatchedEndpointPressure):
    """CPU-only exact reuse prototype; the original work windows stay unchanged."""

    @torch.no_grad()
    def __init__(self, scorer, positions, units, *, device="cpu"):
        if torch.device(device).type != "cpu":
            raise ValueError("the isolated cached prototype requires CPU storage")
        super().__init__(scorer, positions, units, device=device)
        refs = self.refs.numpy()
        owner = self.module_unit.numpy()[refs]
        starts = self.starts.numpy()
        assert not len(starts) or np.array_equal(
            starts + self.lengths, np.r_[starts[1:], self.npins]
        )
        xy = np.empty((self.npins, 2), np.float64)
        base_cells = np.empty(self.npins, np.int64)
        for start in range(0, self.npins, self.limit):
            stop = min(self.npins, start + self.limit)
            pin = torch.arange(start, stop)
            value = self._pins(pin)
            xy[start:stop] = value.numpy()
            base_cells[start:stop] = self._cells(value).numpy()
            self.stats["max_pin_pairs"] = max(self.stats["max_pin_pairs"], stop - start)
        low = np.full((self.nets, 2, 3), np.inf)
        high = np.full((self.nets, 2, 3), -np.inf)
        low_owner = np.full((self.nets, 2, 3), -2, np.int64)
        high_owner = low_owner.copy()
        cell_rows, count_rows = [], []
        for net, (start, length) in enumerate(zip(starts, self.lengths)):
            stop = start + length
            cell, count = np.unique(base_cells[start + 1 : stop], return_counts=True)
            cell_rows.append(cell)
            count_rows.append(count)
            labels, inverse = np.unique(owner[start:stop], return_inverse=True)
            lo = np.full((len(labels), 2), np.inf)
            hi = -lo
            np.minimum.at(lo, inverse, xy[start:stop])
            np.maximum.at(hi, inverse, xy[start:stop])
            for axis in range(2):
                order = np.argsort(lo[:, axis], kind="stable")[:3]
                low[net, axis, : len(order)] = lo[order, axis]
                low_owner[net, axis, : len(order)] = labels[order]
                order = np.argsort(-hi[:, axis], kind="stable")[:3]
                high[net, axis, : len(order)] = hi[order, axis]
                high_owner[net, axis, : len(order)] = labels[order]
        cell_ptr, cells = self._csr(cell_rows)
        counts = np.concatenate(count_rows) if count_rows else np.empty(0, np.int64)
        pin_net = np.repeat(np.arange(self.nets), self.lengths)
        selected = np.flatnonzero(owner >= 0)
        keys = owner[selected] * self.nets + pin_net[selected]
        order = np.argsort(keys, kind="stable")
        entry_pins = selected[order]
        unique, entry_start = np.unique(keys[order], return_index=True)
        expected = (
            np.repeat(np.arange(len(self.units)), np.diff(self.net_ptr)) * self.nets
            + self.unit_nets
        )
        np.testing.assert_array_equal(unique, expected)
        entry_ptr = np.r_[entry_start, len(entry_pins)]
        self.cache_args = (
            self.centers.numpy(),
            self.position.numpy(),
            refs,
            self.offset.numpy(),
            base_cells,
            starts,
            self.net_ptr,
            self.unit_nets,
            entry_ptr,
            entry_pins,
            cell_ptr,
            cells,
            counts,
            low,
            low_owner,
            high,
            high_owner,
            self.weights.numpy(),
            self.hp.numpy(),
            self.vp.numpy(),
            self.gw,
            self.gh,
            self.nr,
            self.nc,
            self.wl_normalizer,
        )
        self.stats.update(
            cached_net_rows=0,
            cached_sink_entries=len(cells),
            cached_pin_entries=len(entry_pins),
            cached_extrema_bytes=low.nbytes + high.nbytes + low_owner.nbytes + high_owner.nbytes,
        )

    def _net_values(
        self, nets, query=None, source=None, partner=None, target=None, other_target=None
    ):
        if query is None:
            return super()._net_values(nets)
        output = _cached_values(
            np.asarray(nets, dtype=np.int64),
            np.asarray(query, dtype=np.int64),
            source.numpy(),
            partner.numpy(),
            target.numpy(),
            other_target.numpy(),
            *self.cache_args,
        )
        self.stats["net_rows"] += len(nets)
        self.stats["cached_net_rows"] += len(nets)
        return torch.from_numpy(output)
