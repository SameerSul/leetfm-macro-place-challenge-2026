"""Score independent targets against a committed floor on CUDA."""

from pathlib import Path

import numpy as np
import torch

from placer.plc.placement import _ensure_pos_cache
from placer.shared.cuda import CudaReplay, available, launch
from utils import constants as const
from utils.config import HAS_NUMBA, _GPU_DEVICE

SOURCE = Path(__file__).with_name("trials.cu")


def supports_trials(scorer):
    # Fixed local route storage and exact double-precision atomic sums.
    w = scorer.net_weights
    return (
        HAS_NUMBA
        and available(_GPU_DEVICE)
        and scorer.dens_n_cells >= 10
        and scorer.net_lengths.max(initial=0) <= 96
        and np.all(w == np.floor(w))
        and np.abs(w).sum() * 192 < 2**53
    )


class CudaTrials:
    def __init__(self, scorer):
        s = scorer
        modules = np.array(s.hard_indices + s.soft_indices, dtype=np.int64)
        ports = np.setdiff1d(s.unique_ref, modules)
        self.modules = np.r_[modules, ports]
        lookup = np.full(len(s.plc.modules_w_pins), -1, dtype=np.int32)
        lookup[self.modules] = np.arange(len(self.modules))
        refs = lookup[s.wl_cache["ref_idx"]]
        counts = np.diff(s._macro_net_offsets)[modules]
        nets = [s._macro_nets(int(i)) for i in modules]
        self.topology = [
            torch.as_tensor(x, dtype=torch.int32, device=_GPU_DEVICE)
            for x in (
                np.r_[0, counts.cumsum()],
                np.concatenate(nets),
                np.r_[s.net_starts, s.n_pins],
                refs,
            )
        ]
        self.topology += [
            torch.as_tensor(x, dtype=torch.float64, device=_GPU_DEVICE)
            for x in (np.column_stack([s.x_off, s.y_off]), s.net_weights)
        ]
        self.half = torch.tensor(
            [s._dens_half[m] for m in modules], dtype=torch.float64, device=_GPU_DEVICE
        )
        # Singleton sweeps share one fixed workspace. Only live rows are returned.
        capacity = const.CUDA_TRIAL_REPLAY_TARGETS
        # Keep hard blockage resident through soft commits. Two grids align double2.
        sizes = [2 * s.dens_n_cells, 2 * len(self.modules), 3 * s.dens_n_cells, 1, 3 * capacity]
        self.host = torch.empty(sum(sizes), dtype=torch.float64, pin_memory=True)
        self.device = torch.empty_like(self.host, device=_GPU_DEVICE)
        self.blockage, xy, self.base, self.total, self.moves = self.device.split(sizes)
        self.moves = self.moves.view(capacity, 1, 3)
        self.xy = xy.view(-1, 2)
        blockage, xy, grids, self.wl_host, moves = (t.numpy() for t in self.host.split(sizes))
        self.xy_host = xy.reshape(-1, 2)
        self.blockage_host = blockage.reshape(2, -1)
        self.blockage_host.fill(np.nan)
        self.grids_host = grids.reshape(3, -1)
        self.moves_host = moves.reshape(capacity, 1, 3)
        self.live = self.total.storage_offset()
        self.replay = CudaReplay(_GPU_DEVICE)
        self.short_replay = CudaReplay(_GPU_DEVICE)
        self.dirty = True

    def scores(self, s, indices, targets):
        return self.finish(s, self.start(s, indices, targets))

    def start(self, s, indices, targets):
        """Rows share a baseline. Each row moves a complete group or swap pair."""
        batch, width, axes = targets.shape
        if (
            not width
            or axes != 2
            or not batch
            or indices.shape not in ((width,), (batch, width))
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0)
            or np.any(indices >= len(self.half))
            or not np.isfinite(targets).all()
            or (width > 1 and np.any(np.diff(np.sort(indices), axis=-1) == 0))
        ):
            raise ValueError("invalid CUDA trial members or coordinates")
        fixed = width == 1 and batch <= len(self.moves)
        moves = self.moves_host[:batch] if fixed else np.empty((batch, width, 3))
        moves[:, :, 0] = indices
        moves[:, :, 1:] = targets
        if fixed:
            self.moves_host[batch:] = moves[-1]
        self.wl_host[0] = s.total_wl_raw
        start = self.live
        if self.dirty:
            np.take(_ensure_pos_cache(s.plc), self.modules, axis=0, out=self.xy_host)
            self.grids_host[:] = (s.H_flat, s.V_flat, s.grid_occupied)
            start = self.blockage.numel()
            if not np.array_equal(self.blockage_host[0], s.H_macro_flat) or not np.array_equal(
                self.blockage_host[1], s.V_macro_flat
            ):
                self.blockage_host[:] = (s.H_macro_flat, s.V_macro_flat)
                start = 0
            self.dirty = False
        self.device[start:].copy_(self.host[start:], non_blocking=True)
        if fixed and batch <= 24:
            result = self.short_replay.run(self._evaluate, s, self.moves[:24])[:batch]
        elif fixed:
            result = self.replay.run(self._evaluate, s, self.moves)[:batch]
        else:
            result = self._evaluate(s, torch.from_numpy(moves).to(_GPU_DEVICE))
        return result

    def finish(self, s, result):
        scores = result.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite CUDA trial score")
        s.cuda_trials_scored += len(scores)
        return scores

    def _evaluate(self, s, args):
        batch, width, _ = args.shape
        n = s.dens_n_cells
        raw = args.new_empty((batch, 2 * n))
        wl = args.new_empty(batch)
        grid = (s.grid_row, s.grid_col, float(s.grid_w), float(s.grid_h))
        launch(
            SOURCE,
            "routes",
            batch,
            128,
            args,
            width,
            self.xy,
            *self.topology,
            self.base,
            raw,
            wl,
            self.total,
            float(s.wl_normalizer),
            *grid,
            s.smooth_range,
            float(s.grid_h_routes),
            float(s.grid_v_routes),
        )
        congestion, density = torch.empty_like(raw), args.new_empty((batch, n))
        launch(
            SOURCE,
            "costs",
            (batch * n + 127) // 128,
            128,
            args,
            width,
            self.xy,
            self.half,
            int(s.n_hard),
            self.blockage,
            self.base,
            raw,
            congestion,
            density,
            *grid,
            s.smooth_range,
            float(s.grid_h_routes),
            float(s.grid_v_routes),
            float(s.plc.hrouting_alloc),
            float(s.plc.vrouting_alloc),
            batch * n,
        )
        count = s.dens_density_cnt
        if 2 * n <= 256 * 18:  # One block of register-resident keys in tails.
            scores = torch.empty_like(wl)
            launch(
                SOURCE,
                "tails",
                batch,
                256,
                congestion,
                density,
                wl,
                scores,
                n,
                count,
                float(s.dens_grid_area),
            )
            return scores
        cong = congestion.topk(count, sorted=False).values.mean(1)
        dens = density.topk(count, sorted=False).values.mean(1) / s.dens_grid_area
        return wl + 0.25 * dens + 0.5 * cong
