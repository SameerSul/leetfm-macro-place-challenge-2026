"""Bounded CPU/CUDA projection of the existing complete-net endpoint pressure."""

import numpy as np
import torch

from hierarchy_endpoint import EndpointPressure
from placer.plc.placement import _ensure_pos_cache
from utils import constants as const


class GridIntegral:
    """Integrate a piecewise constant grid over physical rectangles."""

    def __init__(self, field, cell, device):
        field = np.asarray(field, dtype=np.float64)
        cell = np.asarray(cell, dtype=np.float64)
        if (
            field.ndim != 2
            or not all(field.shape)
            or not np.isfinite(field).all()
            or cell.shape != (2,)
            or not np.isfinite(cell).all()
            or np.any(cell <= 0)
        ):
            raise ValueError("a finite nonempty grid and positive physical cell sizes are required")
        self.nr, self.nc = field.shape
        self.cell = torch.tensor(cell, dtype=torch.float64, device=device)
        self.field = torch.tensor(field, dtype=torch.float64, device=device)
        # Prefixes are immutable observation data; prepare them without CUDA floating cumsum.
        prefix = np.pad(field.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        self.prefix = torch.tensor(prefix, dtype=torch.float64, device=device)

    def _cdf(self, point):
        uv = (point / self.cell).clamp_min(0)
        x, y = uv[..., 0].clamp_max(self.nc), uv[..., 1].clamp_max(self.nr)
        ix, iy = x.long().clamp_max(self.nc - 1), y.long().clamp_max(self.nr - 1)
        fx, fy = x - ix, y - iy
        base = self.prefix[iy, ix]
        value = base + fx * (self.prefix[iy, ix + 1] - base)
        value = value + fy * (self.prefix[iy + 1, ix] - base)
        return (value + fx * fy * self.field[iy, ix]) * self.cell.prod()

    def __call__(self, lower, upper):
        a = torch.stack([upper[..., 0], lower[..., 1]], -1)
        b = torch.stack([lower[..., 0], upper[..., 1]], -1)
        return self._cdf(upper) - self._cdf(a) - self._cdf(b) + self._cdf(lower)


class BatchedEndpointPressure:
    """Project complete incident routes and footprints for one immutable floor snapshot."""

    @torch.no_grad()
    def __init__(self, scorer, positions, units, *, device="cpu"):
        self.device = torch.device(device)
        self.limit = const.HIER_RL_ENDPOINT_PIN_PAIRS
        if not isinstance(self.limit, int) or self.limit < 3:
            raise ValueError("the endpoint pin-pair budget must be an integer of at least three")
        if const.HIER_RL_FIX_QUERY_CHUNK < 1:
            raise ValueError("a positive query chunk is required")
        reference = EndpointPressure(scorer, positions)
        s, view = reference.scorer, reference.view
        self.units = [np.asarray(u) for u in units]
        if any(
            u.ndim != 1 or not len(u) or not np.issubdtype(u.dtype, np.integer) for u in self.units
        ):
            raise ValueError("complete nonempty units are required")
        members = np.concatenate(self.units) if self.units else np.empty(0, dtype=np.int64)
        if len(np.unique(members)) != len(members) or np.any(
            (members < 0) | (members >= len(positions))
        ):
            raise ValueError("unit members must be distinct valid macro indices")
        self.stats = dict(
            max_pin_pairs=0, max_macro_rows=0, net_rows=0, long_net_rows=0, query_batches=0
        )
        self.nr, self.nc = s.grid_row, s.grid_col
        self.ncells = self.nr * self.nc
        self.gw, self.gh = float(s.plc.width) / self.nc, float(s.plc.height) / self.nr
        self.wl_normalizer = s.wl_normalizer
        self.valloc, self.halloc = float(s.plc.vrouting_alloc), float(s.plc.hrouting_alloc)
        self.canvas = self._tensor([s.plc.width, s.plc.height])
        self.position = self._tensor(_ensure_pos_cache(s.plc))
        self.macro_position = self._tensor(reference.positions)
        self.lengths = np.asarray(s.net_lengths)
        self.net_lengths = self._tensor(self.lengths, torch.long)
        self.starts = self._tensor(s.net_starts, torch.long)
        self.refs = self._tensor(s.wl_cache["ref_idx"], torch.long)
        self.offset = self._tensor(np.column_stack([s.x_off, s.y_off]))
        self.weights = self._tensor(s.net_weights)
        self.nets = len(self.lengths)
        self.npins = len(s.x_off)
        self.centers = self._tensor(
            np.array([reference.positions[u].mean(0) for u in self.units]).reshape(-1, 2)
        )
        module_unit = np.full(len(self.position), -1, dtype=np.int64)
        for uid, unit in enumerate(self.units):
            module_unit[reference.modules[unit]] = uid
        self.module_unit = self._tensor(module_unit, torch.long)
        unit_nets = [s._touched_nets_many(reference.modules[u]) for u in self.units]
        self.net_ptr, self.unit_nets = self._csr(unit_nets)
        self.member_ptr, self.members = self._csr(self.units)
        self.pin_cost = np.array([self.lengths[n].sum() for n in unit_nets], dtype=np.int64)
        self.member_cost = np.diff(self.member_ptr)
        horizontal = view["route_h"].reshape(self.nr, self.nc)
        vertical = view["route_v"].reshape(self.nr, self.nc)
        self.hp = self._tensor(np.pad(horizontal.cumsum(1), ((0, 0), (1, 0))))
        self.vp = self._tensor(np.pad(vertical.cumsum(0), ((1, 0), (0, 0))))
        self.density = GridIntegral(
            view["density"].reshape(s.dens_grid_row, s.dens_grid_col),
            [s.dens_grid_w, s.dens_grid_h],
            self.device,
        )
        self.block_h = GridIntegral(
            view["h"].reshape(self.nr, self.nc), [self.gw, self.gh], self.device
        )
        self.block_v = GridIntegral(
            view["v"].reshape(self.nr, self.nc), [self.gw, self.gh], self.device
        )
        self.half = self._tensor(
            np.array([s._dens_half[int(m)] for m in reference.modules]).reshape(-1, 2)
        )
        block_half, hard = [], []
        for module in reference.modules:
            slot = s._module_to_hard_slot.get(int(module))
            hard.append(slot is not None)
            block_half.append(
                [s.plc._cong_cache["hard_half_w"][slot], s.plc._cong_cache["hard_half_h"][slot]]
                if slot is not None
                else [0.0, 0.0]
            )
        self.block_half, self.hard = self._tensor(
            np.array(block_half).reshape(-1, 2)
        ), self._tensor(hard, torch.bool)
        self.base_macro = self._macro_values(
            self.macro_position, torch.arange(len(positions), device=self.device)
        )
        self.base_net = self._net_values(np.arange(self.nets))

    def _tensor(self, value, dtype=torch.float64):
        return torch.tensor(np.asarray(value), dtype=dtype, device=self.device)

    @staticmethod
    def _csr(rows):
        lengths = np.array([len(r) for r in rows], dtype=np.int64)
        return np.r_[0, np.cumsum(lengths)], (
            np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
        )

    def _h(self, row, a, b):
        return self.hp[row, torch.maximum(a, b)] - self.hp[row, torch.minimum(a, b)]

    def _v(self, col, a, b):
        return self.vp[torch.maximum(a, b), col] - self.vp[torch.minimum(a, b), col]

    def _two(self, source, sink):
        sy, sx, ty, tx = source // self.nc, source % self.nc, sink // self.nc, sink % self.nc
        return self._h(sy, sx, tx) + self._v(tx, sy, ty)

    def _three(self, cells):
        x, y = cells % self.nc, cells // self.nc
        ordered = cells.gather(1, (x * self.nr + y).argsort(dim=1, stable=True))
        x1, x2, x3 = (ordered % self.nc).unbind(1)
        y1, y2, y3 = (ordered // self.nc).unbind(1)
        case1 = (x1 < x2) & (x2 < x3) & (torch.minimum(y1, y3) < y2) & (y2 < torch.maximum(y1, y3))
        case2 = ~case1 & (x2 == x3) & (x1 < x2) & (y1 < torch.minimum(y2, y3))
        polyline = (
            self._h(y1, x1, x2) + self._h(y2, x2, x3) + self._v(x2, y1, y2) + self._v(x3, y2, y3)
        )
        special = self._h(y1, x1, x2) + self._v(x2, y1, torch.maximum(y2, y3))
        ordered_y = cells.sort(1).values
        xa, _, xc = (ordered_y % self.nc).unbind(1)
        ya, ym, yc = (ordered_y // self.nc).unbind(1)
        tee = (
            self._h(ym, x.min(1).values, x.max(1).values)
            + self._v(xa, ya, ym)
            + self._v(xc, ym, yc)
        )
        return torch.where(
            case1 | (~case2 & (y2 == y3)), polyline, torch.where(case2, special, tee)
        )

    def _pins(self, pin, source=None, partner=None, target=None, other_target=None):
        module = self.refs[pin]
        position = self.position[module]
        if source is not None:
            owner = self.module_unit[module]
            first = owner == source
            second = (partner >= 0) & (owner == partner)
            # Match native add/subtract order before the float32 API rounding.
            shifted = torch.where(
                first[..., None],
                position + target - self.centers[source],
                position + other_target - self.centers[partner.clamp_min(0)],
            )
            position = torch.where((first | second)[..., None], shifted.float().double(), position)
        return position + self.offset[pin]

    def _cells(self, xy):
        x = (xy[..., 0] / self.gw).long().clamp(0, self.nc - 1)
        y = (xy[..., 1] / self.gh).long().clamp(0, self.nr - 1)
        return y * self.nc + x

    def _tile(
        self, nets, width, query=None, source=None, partner=None, target=None, other_target=None
    ):
        columns = torch.arange(width, device=self.device)
        pin = (self.starts[nets, None] + columns).clamp_max(self.npins - 1)
        valid = columns < self.net_lengths[nets, None]
        if query is None:
            xy = self._pins(pin)
        else:
            xy = self._pins(
                pin,
                source[query, None],
                partner[query, None],
                target[query, None, :],
                other_target[query, None, :],
            )
        return self._pin_values(xy, self._cells(xy), nets, valid)

    def _pin_values(self, xy, cells, nets, valid):
        lo = xy.masked_fill(~valid[..., None], float("inf")).amin(1)
        hi = xy.masked_fill(~valid[..., None], -float("inf")).amax(1)
        driver = cells[:, 0]
        sinks = torch.where(
            valid[:, 1:] & (cells[:, 1:] != driver[:, None]), cells[:, 1:], self.ncells
        )
        sinks = sinks.sort(1).values
        unique = (sinks < self.ncells) & torch.cat(
            [torch.ones_like(sinks[:, :1], dtype=torch.bool), sinks[:, 1:] != sinks[:, :-1]], 1
        )
        count = unique.sum(1)
        first = sinks[:, 0]
        second = torch.where(unique & (sinks != first[:, None]), sinks, self.ncells).amin(1)
        star = (self._two(driver[:, None], sinks.clamp_max(self.ncells - 1)) * unique).sum(1)
        triple = self._three(
            torch.stack(
                [driver, first.clamp_max(self.ncells - 1), second.clamp_max(self.ncells - 1)], 1
            )
        )
        routing = torch.where(count == 2, triple, star)
        return (
            torch.stack([(hi - lo).sum(1) / self.wl_normalizer, routing], 1)
            * self.weights[nets, None]
        )

    def _long(self, net, query=None, source=None, partner=None, target=None, other_target=None):
        used = torch.zeros(self.ncells, dtype=torch.bool, device=self.device)
        lo = torch.full((2,), float("inf"), device=self.device, dtype=torch.float64)
        hi = -lo
        start, length = int(self.starts[net]), int(self.lengths[net])
        for offset in range(0, length, self.limit):
            pin = torch.arange(
                start + offset, start + min(length, offset + self.limit), device=self.device
            )
            if query is None:
                xy = self._pins(pin)
            else:
                xy = self._pins(
                    pin, source[query], partner[query], target[query], other_target[query]
                )
            lo, hi = torch.minimum(lo, xy.amin(0)), torch.maximum(hi, xy.amax(0))
            cells = self._cells(xy)
            if offset == 0:
                driver = cells[0]
                cells = cells[1:]
            used[torch.unique(cells)] = True
            self.stats["max_pin_pairs"] = max(self.stats["max_pin_pairs"], len(pin))
        used[driver] = False
        sinks = used.nonzero().flatten()
        routing = lo.sum() * 0
        if len(sinks) == 2:
            routing = self._three(torch.stack([driver, sinks[0], sinks[1]])[None])[0]
        else:
            for offset in range(0, len(sinks), self.limit):
                routing = routing + self._two(driver, sinks[offset : offset + self.limit]).sum()
        self.stats["long_net_rows"] += 1
        return torch.stack([(hi - lo).sum() / self.wl_normalizer, routing]) * self.weights[net]

    def _net_values(
        self, nets, query=None, source=None, partner=None, target=None, other_target=None
    ):
        out = torch.empty((len(nets), 2), dtype=torch.float64, device=self.device)
        if not len(nets):
            return out
        lengths = self.lengths[nets]
        buckets = np.ceil(np.log2(np.maximum(lengths, 3))).astype(int)
        for bucket in np.unique(buckets):
            rows = np.flatnonzero((buckets == bucket) & (lengths <= self.limit))
            if len(rows):
                width = max(3, int(lengths[rows].max()))
                batch = max(1, self.limit // width)
                for offset in range(0, len(rows), batch):
                    selected = rows[offset : offset + batch]
                    ids = self._tensor(nets[selected], torch.long)
                    q = None if query is None else self._tensor(query[selected], torch.long)
                    value = self._tile(ids, width, q, source, partner, target, other_target)
                    out[self._tensor(selected, torch.long)] = value
                    self.stats["max_pin_pairs"] = max(
                        self.stats["max_pin_pairs"], len(selected) * width
                    )
            for row in np.flatnonzero((buckets == bucket) & (lengths > self.limit)):
                q = None if query is None else int(query[row])
                out[row] = self._long(int(nets[row]), q, source, partner, target, other_target)
        self.stats["net_rows"] += len(nets)
        return out

    def _macro_values(self, position, macro):
        lower, upper = position - self.block_half[macro], position + self.block_half[macro]
        cell = self.block_h.cell
        bl, ur = (lower / cell).floor().long(), (upper / cell).floor().long()
        bounds = torch.tensor([self.nc - 1, self.nr - 1], device=self.device)
        inside = (ur >= 0).all(1) & (bl <= bounds).all(1)
        bl, ur = torch.minimum(bl.clamp_min(0), bounds), torch.minimum(ur.clamp_min(0), bounds)
        partial = (bl != ur) & (
            ((bl * cell - lower).abs() > 1e-5) | ((upper - (ur + 1) * cell).abs() > 1e-5)
        )
        end = (ur + 1 - partial.long()) * cell
        start = bl * cell
        return self._footprint_values(position, macro, lower, upper, start, end, inside)

    def _footprint_values(self, position, macro, lower, upper, start, end, inside):
        density = self.density(position - self.half[macro], position + self.half[macro])
        vertical = (
            self.block_v(
                torch.stack([lower[:, 0], start[:, 1]], 1),
                torch.stack([upper[:, 0], end[:, 1]], 1),
            )
            * self.valloc
            / self.gh
        )
        horizontal = (
            self.block_h(
                torch.stack([start[:, 0], lower[:, 1]], 1),
                torch.stack([end[:, 0], upper[:, 1]], 1),
            )
            * self.halloc
            / self.gw
        )
        return torch.stack([density, (horizontal + vertical) * inside * self.hard[macro]], 1)

    @staticmethod
    def _expand(source, partner, ptr, values):
        first = ptr[source + 1] - ptr[source]
        second = np.where(partner >= 0, ptr[partner.clip(0) + 1] - ptr[partner.clip(0)], 0)
        count = first + second
        query = np.repeat(np.arange(len(source)), count)
        offset = np.arange(int(count.sum())) - np.repeat(np.r_[0, np.cumsum(count)[:-1]], count)
        other = offset >= first[query]
        unit = np.where(other, partner[query], source[query])
        local = offset - np.where(other, first[query], 0)
        return query, values[ptr[unit] + local], count, other

    @torch.no_grad()
    def __call__(self, index, points):
        if isinstance(index, torch.Tensor) and index.device.type != "cpu":
            raise ValueError("atomic query indices must remain on the CPU")
        index = np.asarray(index)
        points = torch.as_tensor(points, dtype=torch.float64, device=self.device)
        if (
            index.ndim != 2
            or index.shape[1] != 5
            or not np.issubdtype(index.dtype, np.integer)
            or points.shape != (len(index), 2)
            or not torch.isfinite(points).all()
        ):
            raise ValueError(
                "five integer query columns and finite endpoint coordinates are required"
            )
        source, partner = index[:, :2].T
        if (
            np.any((source < 0) | (source >= len(self.units)))
            or np.any((partner < -1) | (partner >= len(self.units)))
            or np.any(partner == source)
        ):
            raise ValueError("source/partner complete-unit indices are out of range")
        out = torch.empty((len(index), 3), dtype=torch.float64, device=self.device)
        cost = self.pin_cost[source] + self.member_cost[source]
        cost += np.where(
            partner >= 0, self.pin_cost[partner.clip(0)] + self.member_cost[partner.clip(0)], 0
        )
        prefix = np.r_[0, np.cumsum(np.maximum(cost, 1))]
        start = 0
        while start < len(index):
            stop = int(np.searchsorted(prefix, prefix[start] + self.limit, side="right") - 1)
            stop = min(len(index), start + const.HIER_RL_FIX_QUERY_CHUNK, max(start + 1, stop))
            s, p = source[start:stop], partner[start:stop]
            st, pt = self._tensor(s, torch.long), self._tensor(p, torch.long)
            target_center = torch.where(
                (pt >= 0)[:, None], self.centers[pt.clamp_min(0)], points[start:stop] * self.canvas
            )
            q, nets, _, _ = self._expand(s, p, self.net_ptr, self.unit_nets)
            net_sum = torch.zeros((stop - start, 2), dtype=torch.float64, device=self.device)
            if len(nets):
                keys = np.unique(q * self.nets + nets)
                q, nets = keys // self.nets, keys % self.nets
                value = self.base_net[self._tensor(nets, torch.long)] - self._net_values(
                    nets, q, st, pt, target_center, self.centers[st]
                )
                lengths = self._tensor(np.bincount(q, minlength=stop - start), torch.long)
                net_sum = torch.segment_reduce(value, "sum", lengths=lengths, unsafe=True)
            q, macro, counts, other = self._expand(s, p, self.member_ptr, self.members)
            macro_delta = torch.empty((len(macro), 2), dtype=torch.float64, device=self.device)
            for begin in range(0, len(macro), self.limit):
                end = min(len(macro), begin + self.limit)
                mid = self._tensor(macro[begin:end], torch.long)
                qid = self._tensor(q[begin:end], torch.long)
                is_other = self._tensor(other[begin:end], torch.bool)[:, None]
                new_center = torch.where(is_other, self.centers[st[qid]], target_center[qid])
                old_center = torch.where(
                    is_other, self.centers[pt[qid].clamp_min(0)], self.centers[st[qid]]
                )
                target = (self.macro_position[mid] + new_center - old_center).float().double()
                macro_delta[begin:end] = self.base_macro[mid] - self._macro_values(target, mid)
                self.stats["max_macro_rows"] = max(self.stats["max_macro_rows"], end - begin)
            footprint = torch.segment_reduce(
                macro_delta, "sum", lengths=self._tensor(counts, torch.long), unsafe=True
            )
            out[start:stop] = torch.stack(
                [net_sum[:, 0], footprint[:, 0], net_sum[:, 1] + footprint[:, 1]], 1
            )
            start = stop
            self.stats["query_batches"] += 1
        if not torch.isfinite(out).all():
            raise ValueError("nonfinite endpoint pressure features")
        return out
