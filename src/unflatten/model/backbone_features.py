from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BackboneFeatures:
    """One page's frozen features (RFC004 backbone interface, v0)."""

    #: Final vision-tower hidden states, one row per patch.
    visual_features: torch.Tensor
    #: Intermediate fused levels (Qwen3-VL "DeepStack"), one row per
    #: merged visual token. Empty when the backbone exposes none.
    multiscale_features: tuple[torch.Tensor, ...]
    #: (temporal, height, width) patch grid of the input raster.
    grid_thw: tuple[int, int, int]

    def pooled(self) -> torch.Tensor:
        """Mean-pool every level into one fixed-size vector.

        The probe fits linear heads on this: a fixed width regardless of
        page size, which a variable token count would not give. Pooling
        discards position, so it is a floor on what the features carry —
        a probe that succeeds on pooled features would only do better
        with the full grid.
        """
        parts = [self.visual_features.mean(dim=0).float()]
        parts.extend(level.mean(dim=0).float() for level in self.multiscale_features)
        return torch.cat(parts)

    def band_pooled(self, bands: int) -> torch.Tensor:
        """Mean-pool into `bands` horizontal strips of the page.

        `pooled` averages every token into one vector, which discards
        position by construction — a paragraph gap is a vertical distance
        between blocks, and a distance cannot survive an average. This
        keeps the vertical axis and nothing else: each level's token grid
        is averaged across its columns, then its rows are split into
        `bands` contiguous strips. The result is (bands, feature_dim),
        same parts in the same order as `pooled`, so a linear head over
        the flattened strips can form differences between page thirds
        that a pooled head has no term for.

        `bands=1` reproduces `pooled` exactly (up to float order): every
        grid row holds the same number of columns, so the mean of the row
        means IS the mean of the tokens. That equality is what makes the
        two representations comparable rather than merely adjacent.

        Rows come from the reported patch grid at the merge each level
        actually used, not at the configured one — see `infer_merge_size`.
        """
        from unflatten.model.merge_size import infer_merge_size

        if bands < 1:
            raise ValueError(f"bands must be at least 1, got {bands}")
        strips = []
        for part in (self.visual_features, *self.multiscale_features):
            merge = infer_merge_size(self.grid_thw, part.shape[0])
            rows = self.grid_thw[1] // merge
            cols = self.grid_thw[2] // merge
            if rows < bands:
                raise ValueError(
                    f"a {rows}-row grid cannot be split into {bands} bands; "
                    "an empty band would be a mean over no tokens"
                )
            by_row = part.reshape(rows, cols, -1).float().mean(dim=1)
            edges = [index * rows // bands for index in range(bands + 1)]
            strips.append(
                torch.stack(
                    [by_row[a:b].mean(dim=0) for a, b in zip(edges, edges[1:])]
                )
            )
        return torch.cat(strips, dim=1)

    def dense(
        self, *, at_merged: bool = False, include_levels: bool = True
    ) -> torch.Tensor:
        """Per-token features, optionally with the multiscale levels.

        `at_merged` returns the *coarse* grid instead: the final layer is
        mean-pooled over each merged cell and the levels are used as they
        are. That is a quarter of the rows for the same information
        content per cell — 16.7 MB per page instead of 67 — which is the
        difference between a cache that fits on disk and one that does
        not. Whether the coarser grid costs accuracy is a measurement,
        not an assumption.

        `include_levels=False` drops the levels but keeps the grid choice,
        so the coarse grid is reachable carrying the final layer alone.
        Grid resolution and feature richness are then two flags rather
        than one, and each can be measured against the other held fixed —
        which is the only way `at_merged` costs anything measurable.

        DeepStack levels sit on the *merged* grid — a quarter of the patch
        count — so they cannot simply be concatenated. Each merged token
        is repeated over the patches it covers, which is exactly the
        region it summarises.

        Without this a spatial head sees only the final layer, and a
        backbone whose whole advantage is multi-level fusion is compared
        with that advantage switched off.
        """
        rows = self.visual_features.shape[0]
        levels = self.multiscale_features if include_levels else ()
        if at_merged:
            return self._dense_merged(rows, levels)
        if not levels:
            return self.visual_features
        _, height, width = self.grid_thw
        parts = [self.visual_features]
        for level in levels:
            count = level.shape[0]
            if count == rows:
                parts.append(level)
                continue
            ratio = rows // count if count else 0
            merge = int(round(ratio**0.5))
            if (
                merge < 1
                or merge * merge * count != rows
                or height % merge
                or width % merge
            ):
                raise ValueError(
                    f"multiscale level of {count} rows does not tile a "
                    f"{height}x{width} patch grid of {rows} rows"
                )
            level_rows, level_cols = height // merge, width // merge
            grid = level.reshape(level_rows, level_cols, -1)
            grid = grid.repeat_interleave(merge, dim=0).repeat_interleave(merge, dim=1)
            parts.append(grid.reshape(rows, -1))
        return torch.cat(parts, dim=1)

    def _dense_merged(
        self, rows: int, levels: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Final layer pooled onto the multiscale grid, `levels` appended.

        The coarse grid is *defined* by the backbone's own merged tokens,
        so it needs `multiscale_features` for its geometry even when the
        levels themselves are not wanted. A backbone that exposes none is
        refused rather than served the fine grid: silently returning a
        different representation than the caller asked for is how a cache
        ends up mislabelled.

        A backbone whose levels sit on the SAME grid as the final layer is
        refused for the same reason, and it is not hypothetical: Granite's
        streams are assembled onto one shared grid, so the merge would come
        out 1 and the pooling would be the identity. The caller would get
        the fine grid back while `merged_grid=True` went into the cache
        identity — a false lineage claim, which is worse than a flag that
        does nothing.
        """
        if not self.multiscale_features:
            raise ValueError(
                "at_merged pools onto the backbone's merged-token grid, and "
                "this backbone exposes no multiscale levels to define one; "
                "the coarse grid cannot be produced"
            )
        _, height, width = self.grid_thw
        count = self.multiscale_features[0].shape[0]
        if count == rows:
            raise ValueError(
                f"at_merged pools onto a COARSER grid, and this backbone's "
                f"multiscale levels sit on the same {height}x{width} grid as "
                f"its final layer ({rows} rows each); there is no merged grid "
                "to pool onto, so the request cannot be honoured rather than "
                "silently answered with the fine grid"
            )
        ratio = rows // count if count else 0
        merge = int(round(ratio**0.5))
        if merge < 1 or merge * merge * count != rows or height % merge or width % merge:
            raise ValueError(
                f"multiscale level of {count} rows does not tile a "
                f"{height}x{width} patch grid of {rows} rows"
            )
        grid = self.visual_features.reshape(
            height // merge, merge, width // merge, merge, -1
        )
        pooled = grid.mean(dim=(1, 3)).reshape(count, -1)
        if not levels:
            return pooled
        return torch.cat([pooled, *levels], dim=1)
