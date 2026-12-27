"""Temporary decision grids and small readable provenance for synchronized video."""
import json
import threading
from pathlib import Path
import numpy as np


class NavigationTrace:
    def __init__(self, folder, goals, tolerance):
        self.folder = Path(folder)
        self.folder.mkdir()
        self.goals = np.asarray(goals)
        self.tolerance = tolerance
        self.lock = threading.Lock()

    def record(self, current):
        grid = current['grid']
        goal = self.goals[min(current['goal_index'], len(self.goals)-1)]
        file = self.folder/f"{current['version']:06d}.npz"
        # Temporary exact decision data, deleted after the review video exists.
        np.savez(file, cost=grid.cost, blocked=grid.blocked,
                 observed_ground=grid.observed_ground, origin=grid.origin, cell=grid.cell,
                 hard_class=grid.hard_counts.argmax(0).astype(np.uint8),
                 hard_source=grid.hard_source_counts.argmax(0).astype(np.uint8),
                 path=current['path'], goal=goal, **grid.stages)
        centers = grid.origin+(np.indices(grid.cost.shape).transpose(1, 2, 0)+.5)*grid.cell
        near_goal = np.linalg.norm(centers-goal, axis=2) <= self.tolerance+1
        summary = dict(version=current['version'], published_wall_ns=current['published_wall_ns'],
                       sensor_simulation_s=current['stamp'], goal_index=current['goal_index'],
                       goal=goal.tolist(), grid_file=file.name, origin=grid.origin.tolist(),
                       cell_m=grid.cell, path=current['path'].tolist(),
                       path_diagnostics=dict(current.get('path_diagnostics',getattr(grid, 'path_diagnostics', {}))),
                       hard_points_near_goal_by_class=grid.hard_counts[:, near_goal].sum(1).tolist(),
                       hard_points_near_goal_by_source=grid.hard_source_counts[:, near_goal].sum(1).tolist(),
                       source_order=['ugv_only', 'uav_only', 'both'],
                       stage_counts={k: int(v.sum()) for k, v in grid.stages.items() if v.dtype == bool},
                       truth_status=('Frozen independent native terrain/body-volume survey' if 'survey_known' in grid.stages
                                     else 'Predicted costs and geometry; unknown finite cells are not certified free'))
        with self.lock, (self.folder/'publications.jsonl').open('a') as log:
            log.write(json.dumps(summary)+'\n')
