#   Copyright 2026 F. Hoffmann-La Roche Ltd and PyMC Labs.
#   SPDX-License-Identifier: Apache-2.0
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.


import numpy as np
import pandas as pd

test_dataset = pd.DataFrame(
    [
        ["WT", 1, 1],
        ["WT", 1, 1],
        ["WT", 1, 1],
        ["WT", 1, 1],
        ["WT", 1, 2],
        ["WT", 1, 2],
        ["WT", 1, 2],
        ["WT", 2, 3],
        ["WT", 2, 3],
        ["WT", 2, 4],
        ["WT", 2, 4],
        ["WT", 2, 5],
        ["WT", 2, 5],
        ["WT", 3, 6],
        ["WT", 3, 6],
        ["WT", 3, 7],
        ["WT", 3, 7],
        ["WT", 3, 7],
        ["HD", 4, 8],
        ["HD", 4, 8],
        ["HD", 4, 8],
        ["HD", 4, 9],
        ["HD", 4, 10],
        ["HD", 4, 10],
        ["HD", 5, 11],
        ["HD", 5, 11],
        ["HD", 5, 12],
        ["HD", 5, 12],
    ],
    columns=["group", "cage", "ids"],
)
rng = np.random.default_rng(seed=44)
test_dataset["feature"] = np.abs(rng.normal(size=len(test_dataset)))


# Dataset that can be arranged in any hierarchy without loss of groups
test_dataset_symmetric = pd.DataFrame(
    [
        ["WT", 1, 1],
        ["WT", 1, 2],
        ["WT", 1, 3],
        ["WT", 1, 4],
        ["WT", 2, 1],
        ["WT", 2, 2],
        ["WT", 2, 3],
        ["WT", 2, 4],
        ["WT", 3, 1],
        ["WT", 3, 2],
        ["WT", 3, 3],
        ["WT", 3, 4],
        ["HD", 1, 1],
        ["HD", 1, 2],
        ["HD", 1, 3],
        ["HD", 1, 4],
        ["HD", 2, 1],
        ["HD", 2, 2],
        ["HD", 2, 3],
        ["HD", 2, 4],
        ["HD", 3, 1],
        ["HD", 3, 2],
        ["HD", 3, 3],
        ["HD", 3, 4],
    ],
    columns=["group", "cage", "ids"],
)
test_dataset_symmetric["feature"] = np.abs(rng.normal(size=len(test_dataset_symmetric)))


def _get_fake_dataset(seed=44):
    rng = np.random.default_rng(seed=seed)
    nested_levels = {
        0: "group",
        1: "cage",
        2: ("ids", "week"),
    }
    nested_groups = {
        "A": {  # group
            0: (3, 5),  # cage: (N indivs, N weeks)
            3: (3, 5),
            4: (3, 5),
            5: (3, 5),
        },
        "B": {
            1: (3, 5),
            2: (2, 7),
            6: (4, 2),
            7: (3, 4),
            8: (3, 4),
        },
        "C": {
            9: (6, 4),
            10: (6, 4),
        },
    }
    total_indivs = 0
    all_data = []
    stack = [(nested_groups, -1, {})]
    while stack:
        info, level, metadata = stack.pop(0)
        if isinstance(info, dict):
            for key, child in info.items():
                child_level = level + 1
                child_metadata = metadata.copy()
                child_metadata[nested_levels[child_level]] = [key]
                stack.append((child, child_level, child_metadata))
        elif isinstance(info, tuple):
            n_indivs, n_weeks = info
            gender = rng.choice(["f", "f", "m"])
            for indiv in range(total_indivs, total_indivs + n_indivs):
                metadata["ids"] = [indiv]
                metadata["gender"] = [gender]
                df = pd.DataFrame.from_dict(metadata)
                bins, weeks = np.meshgrid(np.arange(10), np.arange(n_weeks))
                df = pd.DataFrame(np.repeat(df.values, weeks.size, axis=0), columns=df.columns)
                df = df.assign(week=weeks.flatten(), bins=bins.flatten())
                all_data.append(df)
            total_indivs += n_indivs
    structured_data = pd.concat(all_data, ignore_index=True, axis=0)
    structured_data["normalized_time"] = (
        structured_data["week"] - structured_data["week"].min() + structured_data["bins"] / 144 / 7
    )
    observed_features = {
        "featureA": np.round(np.abs(rng.normal(scale=100, size=len(structured_data)))),
        "featureB": np.round(np.abs(rng.normal(scale=100, size=len(structured_data)))),
    }
    return structured_data.assign(**observed_features)


fake_dataset = _get_fake_dataset()


def get_keys_nested_dict(dictionary, leaf_keys=True):
    for key, value in dictionary.items():
        if type(value) is dict:
            yield key
            yield from get_keys_nested_dict(value, leaf_keys)
        elif leaf_keys:
            yield key
