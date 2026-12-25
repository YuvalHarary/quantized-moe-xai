#!/usr/bin/env python3
"""
The taxonomy tree and the encoded reads it is trained on.

The tree has one classifier per internal node. With levels
("gtype", "family", "species") the root assigns a read to a genome type, one
classifier per genome type assigns it to a family, and one classifier per
family assigns it to a species. A node is trained on the reads that truly
belong beneath it, selected by label, never by the output of the node above.
"""

import csv
import os

import numpy as np
import torch

# NCBI molecule types grouped into five genome types.
GENOME_TYPE = {
    "dsDNA": "dsDNA",
    "ssDNA(+/-)": "ssDNA", "ssDNA(-)": "ssDNA", "ssDNA(+)": "ssDNA", "ssDNA": "ssDNA",
    "ssRNA(+)": "ssRNA(+)",
    "ssRNA(-)": "ssRNA(-)",
    "ssRNA-RT": "RT", "dsDNA-RT": "RT",
}


class Dataset:
    """Encoded reads and their labels at every level, held on one device."""

    def __init__(self, encoded_dir, genome_manifest, levels, device):
        self.levels = list(levels)
        self.device = device
        with open(genome_manifest) as handle:
            genomes = {row["accession"]: row for row in csv.DictReader(handle)}
        with open(os.path.join(encoded_dir, "index.csv")) as handle:
            self.specimens = list(csv.DictReader(handle))
        for row in self.specimens:
            row["gtype"] = GENOME_TYPE[genomes[row["accession"]]["moltype"]]

        # Level names, sorted so that indices are stable between runs.
        self.names = {level: sorted({row[level] for row in self.specimens}) for level in self.levels}
        lookup = {level: {name: i for i, name in enumerate(self.names[level])} for level in self.levels}
        spec_labels = np.array([[lookup[level][row[level]] for level in self.levels]
                                for row in self.specimens], dtype=np.int64)
        spec_fold = np.array([int(row["fold"]) for row in self.specimens], dtype=np.int64)

        # parent[d][c] = label at level d-1 of class c of level d.
        self.parent = [None]
        for depth in range(1, len(self.levels)):
            parent = np.full(len(self.names[self.levels[depth]]), -1, dtype=np.int64)
            parent[spec_labels[:, depth]] = spec_labels[:, depth - 1]
            self.parent.append(torch.from_numpy(parent).to(device))

        read_specimen = np.load(os.path.join(encoded_dir, "specimen.npy"))
        self.kmers = torch.from_numpy(np.load(os.path.join(encoded_dir, "kmers.npy"))).to(device)
        self.read_specimen = torch.from_numpy(read_specimen.astype(np.int64)).to(device)
        self.labels = torch.from_numpy(spec_labels).to(device)[self.read_specimen]   # [reads, levels]
        self.fold = torch.from_numpy(spec_fold).to(device)[self.read_specimen]
        self.spec_labels = torch.from_numpy(spec_labels).to(device)
        self.spec_fold = torch.from_numpy(spec_fold).to(device)
        self._shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def unpack(self, index):
        """Reads at `index` as a float [n, 1024] tensor of +1 / -1."""
        packed = self.kmers[index]
        bits = (packed.unsqueeze(-1) >> self._shifts) & 1
        return bits.reshape(packed.shape[0], -1).float() * 2 - 1

    def nodes(self):
        """Internal nodes as (depth, parent_label, child_labels). The root has
        parent_label -1."""
        out = [(0, -1, torch.arange(len(self.names[self.levels[0]]), device=self.device))]
        for depth in range(1, len(self.levels)):
            for parent in range(len(self.names[self.levels[depth - 1]])):
                children = torch.nonzero(self.parent[depth] == parent).flatten()
                out.append((depth, parent, children))
        return out

    def node_name(self, depth, parent):
        return "root" if depth == 0 else self.names[self.levels[depth - 1]][parent]


class BalancedSampler:
    """Draws read indices so that every class of a node is equally likely,
    whatever the number of isolates or reads it has."""

    def __init__(self, read_index, local_labels, num_classes, generator):
        order = torch.argsort(local_labels, stable=True)
        self.sorted_index = read_index[order]
        counts = torch.bincount(local_labels, minlength=num_classes)
        assert int(counts.min()) > 0, "a class has no training read"
        self.counts = counts
        self.starts = torch.cumsum(counts, 0) - counts
        self.sorted_labels = local_labels[order]
        self.generator = generator
        self.num_classes = num_classes

    def draw(self, batch_size):
        device = self.sorted_index.device
        cls = torch.randint(self.num_classes, (batch_size,), device=device, generator=self.generator)
        offset = (torch.rand(batch_size, device=device, generator=self.generator)
                  * self.counts[cls]).long().clamp_max(self.counts[cls] - 1)
        position = self.starts[cls] + offset
        return self.sorted_index[position], cls
