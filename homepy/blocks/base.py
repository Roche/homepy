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

import warnings
from typing import Dict, Iterable, List, Optional

from pandas import DataFrame
from pytensor.tensor import TensorVariable
from xarray import DataTree

from homepy.nested_hierarchy_utils import (
    NestedHierarchy,
    sort_and_nest_hierarchies,
    sort_data,
)

__all__ = ["ModelBlock", "MethodNotImplementedError", "SortNestedHierarchies"]


class MethodNotImplementedError(NotImplementedError):
    pass


class ModelBlock:
    """Building block of homepy models

    Each `ModelBlock` is (optionally) responsible for:
    1. Preprocessing data via `self.preprocess_data`
    2. Creating unobserved variables via `self.make_latent_rvs`
    3. Creating observed variables via `self.make_observations`
    4. Computing posterior summary statistics via all methods that start with `summary_`
    5. Drawing posterior plots via all methods that start with `plot_`

    These methods will be called at different stages of model inference by the
    Model class where they are integrated

    The behavior of each ModelBlock can be costumized by the contents of a user-defined
    dictionary that is passed to the Model, indexed by a runtime defined `config_key`
    or, if this is not specified, the `default_config_key` of each ModelBlock class.

    Examples
    --------
    .. code-block:: python
        # Defining the config entry for a ModelBlock used in a Model
        config = {
            "my_config_key": {
                "some_option": some_option,
                "some_other_option": some_other_option,
            },
            ...
        }

        blocks_config = {
            "my_config_key": ModelBlock,
            ...
        }

        model = Model(blocks_config, config=config)
        idata = model.fit()

        # Defining the config entry for a ModelBlock in Model.make_plots
        selected_plots = {
            "my_config_key": ["plot_type1", "plot_type2"],
            ...
        }

        plots_config = {
            "my_config_key": {
                "type1": option_type1
                "type2": option_type2,
            },
            ...
        }

        model.make_plots(idata, selected_plots=selected_plots, config=plots_config)

    """

    default_config_key = "base"

    def __init__(
        self,
        *,
        data=None,
        config: Optional[Dict] = None,
        config_key: Optional[str] = None,
    ):
        self.config_key = (
            config_key if config_key is not None else self.default_config_key
        )
        self.level_random_effects = None

    def read_config(self, config=None):
        if config is None:
            config = {}
        try:
            return config[self.config_key]
        except KeyError:
            raise KeyError(
                f"The config_key={self.config_key} for ModelBlock {self} was not in the supplied "
                f"configuration dictionary. Available configuration keys are: {list(config)}."
            )

    def preprocess_data(self, *, data=None, config: Optional[Dict] = None):
        raise MethodNotImplementedError(
            f"{self.__class__} class does not implement a preprocess_data method"
        )

    def make_latent_rvs(self, *, data=None, config: Optional[Dict] = None):
        raise MethodNotImplementedError(
            f"{self.__class__} class does not implement a make_latent_rvs method"
        )

    def make_observations(self, inputs, *, data=None, config: Optional[Dict] = None):
        raise MethodNotImplementedError(
            f"{self.__class__} class does not implement a make_observations method"
        )

    def sum_reduce_inputs(
        self, inputs: Iterable[Optional[TensorVariable]]
    ) -> TensorVariable:
        return sum(i for i in inputs if i is not None)

    def make_summaries(
        self,
        idata: DataTree,
        *,
        selected_summaries: Optional[List[str]] = None,
        config: Optional[Dict] = None,
    ) -> Dict:
        """Invoke class summary methods

        This function iterates over all the methods whose names begin with `summary_`
        and invokes them if they are present in `selected_summaries`. The name of the
        method (excluding the `summary_` prefix) is used to select config options which
        are passed as keyword arguments.

        Returns
        -------
        summaries:
            A dictionary of summaries returned by the selected_summarie methods indexed
            by the name of the method (excluding the `summmary_` prefix).
        """
        conf = config if config is not None else {}
        if selected_summaries is None:
            selected_summaries = [
                method_name
                for method_name in dir(self)
                if callable(getattr(self, method_name))
                and method_name.startswith("summary_")
            ]
        summaries = {}
        for summary_method in selected_summaries:
            if not summary_method.startswith("summary_"):
                summary_method = "summary_" + summary_method
            key = summary_method[len("summary_") :]
            out = getattr(self, summary_method)(idata, **conf.get(key, {}))
            if out is not None:
                summaries[key] = out
        return summaries

    def make_plots(
        self,
        idata: DataTree,
        *,
        selected_plots: Optional[List[str]] = None,
        config: Optional[Dict] = None,
    ) -> Dict:
        """Invoke class plot methods

        See `make_summaries` which works in the same way
        """
        conf = config if config is not None else {}
        if selected_plots is None:
            selected_plots = [
                method_name
                for method_name in dir(self)
                if callable(getattr(self, method_name))
                and method_name.startswith("plot_")
            ]
        plots = {}
        for plot_method in selected_plots:
            if not plot_method.startswith("plot_"):
                plot_method = "plot_" + plot_method
            key = plot_method[len("plot_") :]
            out = getattr(self, plot_method)(idata, **conf.get(key, {}))
            if out is not None:
                plots[key] = out
        return plots


class SortNestedHierarchies(ModelBlock):
    """Sort data according to nested hierarchies

    This block will sort data defined in a Pandas DataFrame according to a sequence
    of column names that defines the nested hierarchy from top to bottom. This sequence
    should be specified as the value of the `nested_hierarchies` config key.

    The sequence of time-related columns names in the dataframe should be specified as
    the value of the `time_columns` config key. If missing, a default `["week", "bins"]`
    sequence is used.

    Sorting is done in the `preprocess_data` stage, and relies on the function
    `sort_data` defined in `nested_hierarchy_utils`

    Examples
    --------
    .. code-block:: python
        config = {
            "hierarchies": {
                "nested_hierarchies": ["group", "cage", "ids"],
                "time_columns": ["week", "bins"],
            },
            ...
        }

        blocks_config = {
            "hierarchies": SortNestedHierarchies,
            ...
        }

        model = Model(blocks_config, data=data, config=config)

    """

    default_config_key = "hierarchies"

    @staticmethod
    def infer_nested_hierarchies(data: Optional[DataFrame] = None, config=None):
        return sort_and_nest_hierarchies(
            [v.get("nested_hierarchies", []) for v in config.values()], data
        )

    def get_nested_hierarchies(self, *, data: Optional[DataFrame] = None, config=None):
        if config is None:
            config = {}
        block_config = config.get(self.config_key, {})

        nested_hierarchies = block_config.get("nested_hierarchies", None)
        if nested_hierarchies is None:
            # Check if deprecated key was used
            nested_hierarchies = block_config.get("nested_hierarchy", None)
            if nested_hierarchies is not None:
                warnings.warn(
                    "The key `nested_hierarchy` is deprecated. Use `nested_hierarchies` "
                    "instead. This key will not be recognized in the future!"
                )
        if nested_hierarchies is None:
            # Look for nested_hierarchies in any blocks
            nested_hierarchies = self.infer_nested_hierarchies(config=config, data=data)
        return nested_hierarchies

    def preprocess_data(self, *, data: Optional[DataFrame] = None, config=None):
        if config is None:
            config = {}
        block_config = config.get(self.config_key, {})
        self.nested_hierarchies = self.get_nested_hierarchies(data=data, config=config)
        self.time_columns = block_config.get("time_columns", ["week", "bins"])
        preprocessed_data = sort_data(
            data,
            category_columns=self.nested_hierarchies,
            time_columns=self.time_columns,
        )
        self.hierarchy = NestedHierarchy(preprocessed_data, self.nested_hierarchies)
        return preprocessed_data
