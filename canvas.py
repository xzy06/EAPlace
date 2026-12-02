from placedb import ClusterDB
from math import ceil
import numpy as np
from numba import njit


@njit(cache=True)
def summed_area(values):
    """Integral of occupied-cell counts or a binary mask."""
    width, height = values.shape
    prefix = np.zeros((width + 1, height + 1), dtype=np.int64)
    for x in range(width):
        row = 0
        for y in range(height):
            row += int(values[x, y])
            prefix[x + 1, y + 1] = prefix[x, y + 1] + row
    return prefix


@njit(cache=True)
def greedy_minima_with_score(coverage, width, height, connections):
    """Find row-major ties after minimizing overlap first and HPWL second."""
    grid = coverage.shape[0]
    nx, ny = grid - width + 1, grid - height + 1
    prefix = summed_area(coverage)
    cost_x = np.zeros(nx, dtype=np.int64)
    cost_y = np.zeros(ny, dtype=np.int64)
    for lo_x, hi_x, lo_y, hi_y, off_x, off_y in connections:
        for x in range(nx):
            px = x + off_x
            cost_x[x] += max(lo_x - px, px - hi_x, 0)
        for y in range(ny):
            py = y + off_y
            cost_y[y] += max(lo_y - py, py - hi_y, 0)

    best_overlap = np.iinfo(np.int64).max
    best_cost = np.iinfo(np.int64).max
    minima = np.empty(nx * ny, dtype=np.int64)
    count = 0
    for x in range(nx):
        for y in range(ny):
            overlap = (
                prefix[x + width, y + height] - prefix[x, y + height]
                - prefix[x + width, y] + prefix[x, y]
            )
            if overlap > best_overlap:
                continue
            cost = cost_x[x] + cost_y[y]
            if overlap < best_overlap or cost < best_cost:
                best_overlap, best_cost = overlap, cost
                count = 0
            if cost == best_cost:
                minima[count] = x * grid + y
                count += 1
    return minima[:count], best_overlap, best_cost


@njit(cache=True)
def greedy_minima(coverage, width, height, connections):
    return greedy_minima_with_score(coverage, width, height, connections)[0]


ORIENTATIONS = ("N", "W", "S", "E")


def rotate_offset(x, y, angle):
    return ((x, y), (-y, x), (-x, -y), (y, -x))[angle]


class Canvas:
    def __init__(self, placedb:ClusterDB, grid=160, fixed_nodes=False, *, track_rudy=True, four_orientations=False):
        self.grid = grid
        self.track_rudy = track_rudy
        self.four_orientations = four_orientations
        self.ratio = placedb.width / grid
        self.node_pos = {} # 以grid为单位
        self.net_bounds = {} # 以grid为单位
        self.placedb = placedb
        self.overlap = np.zeros((grid, grid), dtype=np.float32)
        self.rudy = np.zeros((grid, grid), dtype=np.float32)
        self.hpwl = 0
        for port in self.placedb.port_info:
            for net in self.placedb.port_info[port]['nets']:
                port_x = round((self.placedb.port_info[port]['x'] + self.placedb.port_info[port]['size_x'] / 2) / self.ratio)
                port_y = round((self.placedb.port_info[port]['y'] + self.placedb.port_info[port]['size_y'] / 2) / self.ratio)
                if net not in self.net_bounds:
                    self.net_bounds[net] = {}
                    self.net_bounds[net]['x_min'] = port_x
                    self.net_bounds[net]['x_max'] = port_x
                    self.net_bounds[net]['y_min'] = port_y
                    self.net_bounds[net]['y_max'] = port_y
                else:
                    self.net_bounds[net]['x_min'] = min(self.net_bounds[net]['x_min'], port_x, 0)
                    self.net_bounds[net]['x_max'] = max(self.net_bounds[net]['x_max'], port_x, self.grid)
                    self.net_bounds[net]['y_min'] = min(self.net_bounds[net]['y_min'], port_x, 0)
                    self.net_bounds[net]['y_max'] = max(self.net_bounds[net]['y_max'], port_x, self.grid)
        if fixed_nodes:
            for cluster in placedb.fixed_clusters:
                assert len(placedb.cluster_info[cluster]['nodes']) == 1
                node = placedb.cluster_info[cluster]['nodes'][0]
                x, y = placedb.expert_pos[node]['x'], placedb.expert_pos[node]['y']
                x = ceil(x / self.ratio)
                y = ceil(y / self.ratio)
                self.place_module(cluster, x, y)

    def place_module(self, cluster_id, x, y, angle=0):
        info = self.placedb.cluster_info[cluster_id]
        width, height = (info['y'], info['x']) if angle % 2 else (info['x'], info['y'])
        for pin in self.placedb.cluster_info[cluster_id]['pins']:
            if pin not in self.placedb.pin_info:
                continue
            pin_info = self.placedb.pin_info[pin]
            dx, dy = rotate_offset(pin_info['x'], pin_info['y'], angle)
            for net in pin_info['nets']:
                pin_x = round((dx + width / 2 + x * self.ratio) / self.ratio)
                pin_y = round((dy + height / 2 + y * self.ratio) / self.ratio)

                if net not in self.net_bounds:
                    self.net_bounds[net] = {}
                    self.net_bounds[net]['x_min'] = pin_x
                    self.net_bounds[net]['x_max'] = pin_x
                    self.net_bounds[net]['y_min'] = pin_y
                    self.net_bounds[net]['y_max'] = pin_y
                else:
                    if self.track_rudy:
                        x_min, x_max, y_min, y_max = self.net_bounds[net]['x_min'], self.net_bounds[net]['x_max'], self.net_bounds[net]['y_min'], self.net_bounds[net]['y_max']
                        self.rudy[x_min:x_max+1][y_min:y_max+1] -= 1 / (x_max + 1 - x_min) + 1 / (y_max + 1 - y_min)
                    if pin_x < self.net_bounds[net]['x_min']:
                        self.hpwl += self.net_bounds[net]['x_min'] - pin_x
                        self.net_bounds[net]['x_min'] = pin_x
                    if pin_x > self.net_bounds[net]['x_max']:
                        self.hpwl += pin_x - self.net_bounds[net]['x_max']
                        self.net_bounds[net]['x_max'] = pin_x
                    if pin_y < self.net_bounds[net]['y_min']:
                        self.hpwl += self.net_bounds[net]['y_min'] - pin_y
                        self.net_bounds[net]['y_min'] = pin_y
                    if pin_y > self.net_bounds[net]['y_max']:
                        self.hpwl += pin_y - self.net_bounds[net]['y_max']
                        self.net_bounds[net]['y_max'] = pin_y
                        
                if self.track_rudy:
                    x_min, x_max, y_min, y_max = self.net_bounds[net]['x_min'], self.net_bounds[net]['x_max'], self.net_bounds[net]['y_min'], self.net_bounds[net]['y_max']
                    self.rudy[x_min:x_max+1][y_min:y_max+1] += 1 / (x_max + 1 - x_min) + 1 / (y_max + 1 - y_min)
        
        size_x = ceil(width / self.ratio)
        size_y = ceil(height / self.ratio)
        self.overlap[x:x+size_x, y:y+size_y] += 1

        self.node_pos[cluster_id] = {'x': x, 'y': y, 'size_x': size_x, 'size_y': size_y}
        if self.four_orientations:
            self.node_pos[cluster_id]['angle'] = angle
    
    def get_rudy(self):
        if not self.track_rudy:
            return
        for net in self.net_bounds:
            x_min = self.net_bounds[net]['x_min']
            x_max = self.net_bounds[net]['x_max']
            y_min = self.net_bounds[net]['y_min']
            y_max = self.net_bounds[net]['y_max']
            self.rudy[x_min:x_max+1][y_min:y_max+1] += 1 / (x_max + 1 - x_min) + 1 / (y_max + 1 - y_min)
    
    def _rotated_greedy_sites(self, cluster_id, angle):
        info = self.placedb.cluster_info[cluster_id]
        width, height = (info['y'], info['x']) if angle % 2 else (info['x'], info['y'])
        w, h = ceil(width / self.ratio), ceil(height / self.ratio)
        if not (0 < w <= self.grid and 0 < h <= self.grid):
            return np.empty(0, dtype=np.int64), np.inf, np.inf
        connections = []
        for pin_id in info['pins']:
            pin = self.placedb.pin_info.get(pin_id)
            if pin is None:
                continue
            dx, dy = rotate_offset(pin['x'], pin['y'], angle)
            off_x = round((dx + width / 2) / self.ratio)
            off_y = round((dy + height / 2) / self.ratio)
            for net_id in pin['nets']:
                bounds = self.net_bounds.get(net_id)
                if bounds is not None:
                    connections.append((bounds['x_min'], bounds['x_max'], bounds['y_min'],
                                        bounds['y_max'], off_x, off_y))
        data = np.asarray(connections, dtype=np.int64).reshape(-1, 6)
        return greedy_minima_with_score(self.overlap, w, h, data)

    def get_greedy_sites(self, cluster_id):
        sites, _, _ = self._rotated_greedy_sites(cluster_id, 0)
        if len(sites):
            return sites
        overlap = self.get_overlap(cluster_id)
        cost = self.get_hpwl_increment(cluster_id)
        cost[overlap > overlap.min()] = np.inf
        return np.flatnonzero(cost == cost.min())

    def get_oriented_sites(self, cluster_id):
        """Merge the angle masks, keeping only one angle for tied positions."""
        best = (np.inf, np.inf)
        angle_at = {}
        for angle in range(4):
            sites, overlap, hpwl = self._rotated_greedy_sites(cluster_id, angle)
            if not len(sites) or (overlap, hpwl) > best:
                continue
            if (overlap, hpwl) < best:
                best = overlap, hpwl
                angle_at.clear()
            for site in sites:
                angle_at.setdefault(int(site), angle)
        if not angle_at:
            raise ValueError(f"Macro {cluster_id} exceeds the search grid in every orientation")
        return sorted(angle_at), angle_at

    def get_hpwl_increment(self, cluster_id):
        hpwl_inc = np.zeros((self.grid, self.grid), dtype=np.float32)
        for pin in self.placedb.cluster_info[cluster_id]['pins']:
            if pin not in self.placedb.pin_info:
                continue
            for net in self.placedb.pin_info[pin]['nets']:
                if net in self.net_bounds:
                    offset_x = round((self.placedb.pin_info[pin]['x'] + self.placedb.cluster_info[cluster_id]['x'] / 2) / self.ratio)
                    offset_y = round((self.placedb.pin_info[pin]['y'] + self.placedb.cluster_info[cluster_id]['y'] / 2) / self.ratio)
                    x_min = self.net_bounds[net]['x_min']
                    x_max = self.net_bounds[net]['x_max']
                    y_min = self.net_bounds[net]['y_min']
                    y_max = self.net_bounds[net]['y_max']
                    if x_min - offset_x > 0:
                        vec = np.arange(x_min-offset_x, 0, -1, dtype=np.float32)
                        if x_min - offset_x  > self.grid:
                            vec = vec[:self.grid]
                        hpwl_inc[0 : min(x_min-offset_x, self.grid) :] += np.tile(vec[:, np.newaxis],(1, self.grid))
                    if x_max - offset_x < self.grid:
                        vec = np.arange(0, self.grid + offset_x - x_max, dtype=np.float32)
                        if x_max - offset_x < 0:
                            vec = vec[-x_max + offset_x:]
                        hpwl_inc[max(x_max-offset_x, 0) : self.grid, :] += np.tile(vec[:, np.newaxis],(1, self.grid))
                    if y_min - offset_y > 0:
                        vec = np.arange(y_min-offset_y, 0, -1, dtype=np.float32)
                        if y_min - offset_y > self.grid:
                            vec = vec[:self.grid]
                        hpwl_inc[:, 0 : min(y_min-offset_y, self.grid)] += np.tile(vec[np.newaxis, :], (self.grid, 1))
                    if y_max - offset_y < self.grid:
                        vec = np.arange(0, self.grid + offset_y - y_max, dtype=np.float32)
                        if y_max - offset_y < 0:
                            vec = vec[-y_max + offset_y:]
                        hpwl_inc[:, max(y_max-offset_y, 0) : self.grid] += np.tile(vec[np.newaxis, :], (self.grid, 1))
        return hpwl_inc
    
    def get_pos(self, cluster_id):
        pos = np.zeros((self.grid, self.grid), dtype=np.float32)
        w = ceil(self.placedb.cluster_info[cluster_id]['x'] / self.ratio)
        h = ceil(self.placedb.cluster_info[cluster_id]['y'] / self.ratio)

        pos[self.grid - w + 1:self.grid, :] = 1
        pos[:, self.grid - h + 1:self.grid] = 1

        for cluster_id1 in self.node_pos:
            cluster_x = self.node_pos[cluster_id1]['size_x']
            cluster_y = self.node_pos[cluster_id1]['size_y']
            node_pos_x = self.node_pos[cluster_id1]['x']
            node_pos_y = self.node_pos[cluster_id1]['y']

            x_min = max(0, node_pos_x - w + 1)
            x_max = min(node_pos_x + cluster_x, self.grid)
            y_min = max(0, node_pos_y - h + 1)
            y_max = min(node_pos_y + cluster_y, self.grid)
            pos[x_min : x_max, y_min : y_max] = 1
        return pos
    
    def get_overlap(self, cluster_id):
        overlap = np.zeros((self.grid, self.grid), dtype=np.float32)
        w = ceil(self.placedb.cluster_info[cluster_id]['x'] / self.ratio)
        h = ceil(self.placedb.cluster_info[cluster_id]['y'] / self.ratio)
        grid = np.arange(self.grid, dtype=np.float32)
        for cluster_id1 in self.node_pos:
            x_left = self.node_pos[cluster_id1]['x']
            y_left = self.node_pos[cluster_id1]['y']
            x_right = self.node_pos[cluster_id1]['x']+ceil(self.placedb.cluster_info[cluster_id1]['x'] / self.ratio)
            y_right = self.node_pos[cluster_id1]['y']+ceil(self.placedb.cluster_info[cluster_id1]['y'] / self.ratio)

            left_max = np.maximum(x_left, grid)
            right_min = np.minimum(x_right, grid + w)
            overlap_x = np.maximum(right_min - left_max, 0)

            left_max = np.maximum(y_left, grid)
            right_min = np.minimum(y_right, grid + h)
            overlap_y = np.maximum(right_min - left_max, 0)

            overlap += overlap_x[:, np.newaxis] * overlap_y[np.newaxis, :]

        overlap[self.grid-w+1:self.grid, :] = np.inf
        overlap[:, self.grid-h+1:self.grid] = np.inf
        return overlap
