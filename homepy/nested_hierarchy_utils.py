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

from collections import namedtuple
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def sort_data(
    data: pd.DataFrame, category_columns: Sequence[str], time_columns: Sequence[str]
) -> pd.DataFrame:
    """Sort the rows of the dataframe by the nested hierarchy columns and time columns."""
    columns = list(category_columns) + [
        c for c in time_columns if c not in category_columns
    ]
    return data.sort_values(by=columns).reset_index(drop=True)


def sort_and_nest_hierarchies(
    category_columns: Sequence[str], df: pd.DataFrame
) -> List[str]:
    """Determine which feature should be nested below another in the data hierarchy.

    This function finds the relative order the category columns should be in, to ensure that
    the induced hierarchical tree of nested categories has levels with the smallest possible width.
    In practice, this function takes a list of categories, and rearranges the entries in this list
    trying to ensure that the induced nested structure makes sense. For example, if you have data
    where many individuals are measured, some of them belong to the same sub-group, and several
    of these sub-groups belong to the same group, then this function will determine that the
    sorted category order would be ``["group", "sub-group", "individual"]``.
    """
    groups = []
    for group in category_columns:
        if isinstance(group, (tuple, list)):
            if any(isinstance(value, (tuple, list)) for value in group):
                raise ValueError(
                    f"Only one level of nesting allowed. Input: {category_columns}"
                )
            groups.extend(group)
        elif group is not None:
            groups.append(group)
    if not groups:
        return []
    groups = list(set(groups))
    group_value: Dict[str, Dict[Any, int]] = {g: {} for g in groups}
    for key in df.groupby(groups).groups.keys():
        if not isinstance(key, tuple):
            key = (key,)
        for group, group_val in zip(groups, key):
            try:
                group_value[group][group_val] += 1
            except KeyError:
                group_value[group][group_val] = 1
    max_count = {k: max(v.values()) for k, v in group_value.items()}
    return sorted(max_count, key=lambda x: max_count[x], reverse=True)


Indexes = Union[slice, pd.Index]
HierarchyTree = Dict[Optional[str], Union["HierarchyTree", Indexes]]
HierarchyCoords = Dict[str, List[Any]]
DimsToGroupLevels = Dict[str, Dict[str, str]]


def slice_data_by_nested_hierarchies(
    data: pd.DataFrame, nested_hierarchies: Sequence[str], return_slices: bool = True
) -> Tuple[HierarchyCoords, HierarchyTree, DimsToGroupLevels]:
    """Extract nested hierarchy indexes (and standardized coordinates for use in a PyMC
    model) given a Pandas DatraFrame and a sequence of column names that define the
    hierarchical structure from top to bottom.

    If `return_slices`, slice indexes are returned instead of the default DataFrame
    indexes. This requires the DataFrame to be appropriately sorted (e.g., via `sort_data`)

    The last output is a dictionary that maps the resulting dimension names to the particular
    stringified values of the nested_hierarchy key/value pairs
    """
    coords: HierarchyCoords = {}
    tree: HierarchyTree = {}
    if not nested_hierarchies:
        inds: Indexes
        if return_slices:
            if not np.all(np.diff(data.index) == 1):
                raise ValueError(
                    "Hierarchical indexes are not sorted, cannot return slices"
                )
            inds = slice(data.index[0], data.index[-1] + 1, None)
        else:
            inds = data.index
        tree[None] = inds
        return coords, tree, {}
    data = data.copy()
    # Convert all hierarchy columns to string, as groupby can sometimes cast integers
    # to floats, and we want to use the first for variable names
    data[nested_hierarchies] = data[nested_hierarchies].astype(str)
    stack = [(0, data, None, tree)]
    dim_to_level_groups: DimsToGroupLevels = {}
    while stack:
        level, sub_df, parent_keys, subtree = stack.pop(0)
        level_groups: Dict[Any, pd.Index] = sub_df.groupby(
            nested_hierarchies[: level + 1]
        ).groups
        if parent_keys is None:
            coord_name = nested_hierarchies[level]
        else:
            if not isinstance(parent_keys, (list, tuple)):
                parent_keys = [str(parent_keys)]
            coord_name = "_".join(parent_keys) + f"_{nested_hierarchies[level]}"
        coords[coord_name] = [
            k[-1] if isinstance(k, (list, tuple)) else k for k in level_groups
        ]
        subtree[coord_name] = {}
        # Intermediate level: Add children to stack
        if level < len(nested_hierarchies) - 1:
            stack.extend(
                [
                    (level + 1, sub_df.loc[inds, :], parent_keys, subtree[coord_name])  # type: ignore
                    for parent_keys, inds in level_groups.items()
                ]
            )
            if parent_keys is not None:
                dim_to_level_groups[coord_name] = dict(
                    zip(nested_hierarchies[:level], parent_keys)
                )
            else:
                dim_to_level_groups[coord_name] = {}
        # Leaf level: Return indices
        else:
            for _dim, indeces in zip(coords[coord_name], level_groups.values()):
                if return_slices:
                    if not np.all(np.diff(indeces) == 1):
                        raise ValueError(
                            "Hierarchical indexes are not sorted, cannot return slices"
                        )
                    inds = slice(indeces[0], indeces[-1] + 1, None)
                else:
                    inds = indeces
                dim = "_".join(coord_name.split("_")[:-1] + [str(_dim)])
                subtree[coord_name][dim] = inds  # type: ignore
                if parent_keys is not None:
                    dim_to_level_groups[coord_name] = dict(
                        zip(nested_hierarchies[:-1], list(parent_keys))
                    )
                    dim_to_level_groups[dim] = dict(
                        zip(nested_hierarchies, list(parent_keys) + [_dim])
                    )
                else:
                    # Happens when the nested hierarchies have a single level
                    dim_to_level_groups[coord_name] = {}
                    dim_to_level_groups[dim] = dict(zip(nested_hierarchies, [_dim]))
    return coords, tree, dim_to_level_groups


LevelDetails = namedtuple(
    "LevelDetails",
    ["node", "depth", "ind", "is_leaf", "n_children", "observation_indexes"],
)

Node = namedtuple(
    "Node",
    ["level", "dim_name", "parent_dim"],
)


class Singleton(Enum):
    root = object()


ROOT_LEVEL = Singleton.root

DimName = Union[Singleton, Optional[str]]


def merge_observation_indexes(
    indexes: List[Union[slice, np.ndarray]],
) -> Union[slice, np.ndarray]:
    if all(isinstance(index, slice) for index in indexes):
        indexes = sorted(indexes, key=lambda x: x.start)  # type: ignore
        if all(
            ind0.stop == ind1.start and ind0.step == ind1.step  # type: ignore
            for ind0, ind1 in zip(indexes[:-1], indexes[1:])
        ):
            start = min(s.start for s in indexes)  # type: ignore
            stop = max(s.stop for s in indexes)  # type: ignore
            return slice(start, stop, indexes[0].step)  # type: ignore
        else:
            return np.concatenate(
                [
                    np.arange(ind.start, ind.stop, ind.step, dtype="int")
                    for ind in indexes
                ]  # type: ignore
            )
    else:
        indexes = [
            index
            if not isinstance(index, slice)
            else np.arange(index.start, index.stop, index.step, dtype="int")
            for index in indexes
        ]
        return np.concatenate(indexes)  # type: ignore


class NestedHierarchy:
    def __init__(self, data: pd.DataFrame, nested_hierarchies: Optional[Sequence[str]]):
        """Class that encodes the nested hierarchical data structure

        Parameters
        ----------
        data : pandas.DataFrame
            The data that will be used to build the nested hierarchical data structure
            and from which the observation indexes will be identified
        nested_hierarchies : Optional[Sequence[str]]
            A sequence of the column names that will determine the hierarchical data structure.
            These can be though of as the column whos values will be used to stratify the ``data``
            data frame. If ``None``, this is equivalent to ``nested_hierarchies=[]``.

        Notes
        -----

        This class does two main things.
        1) It stratifies the supplied data according to the requested ``nested_hierarchies`` into
           a tree-like data structure. We will refer to this as the hierarchy tree.
        2) It provides methods to ease the process of walking through the hierarchy tree and
           performing actions at each node, depth, level, etc.

        To make it simpler to understand the class methods, we will first describe the hierarchy
        tree datastructure. Using an example:

        .. code-block:: python

            data = pandas.DataFrame(
                [
                    ["USA", "WA", 1],
                    ["USA", "WA", 2],
                    ["USA", "NM", 0],
                    ["USA", "NM", -1],
                    ["USA", "NM", 4],
                    ["USA", "MN", 0.2],
                    ["USA", "MN", 6],
                    ["ITA", "Veneto", 1],
                    ["ITA", "Veneto", 1],
                    ["ITA", "Veneto", 1],
                    ["ITA", "Lombardia", 1],
                    ["ITA", "Lombardia", -1],
                ],
                columns=["country", "state", "observation"],
            )

        If ``nested_hierarchies`` is ``["country", "state"]``, the ``NestedHierarchy`` class will
        build a hierarchy tree that will look like this:

        .. code-block:: python

            {
                "country": {
                    "USA_state": {
                        "USA_WA": slice(0, 2, None),
                        "USA_NM": slice(2, 5, None),
                        "USA_MN": slice(5, 7, None),
                    },
                    "ITA_state": {
                        "ITA_Veneto": slice(7, 10),
                        "ITA_Lombardia": slice(10, 12),
                    },
                }
            }

        The keys in the nested dictionary are called dimension names and they adhere to the
        following pattern: ``[parent_coordinate_tuples]_[node_coordinate_value]_[child_level]``.
        We will describe the components using the example above.

        The first dimension name will be equal to ``nested_hierarchies[0]`` if
        ``nested_hierarchies`` has at least one element. If it doesn't, it will be equal to
        ``None``. This name is referred to as the level of the child nodes of the hierarchy sub
        tree.

        The second dimension name will be prefixed by the unique values of the level found in the
        dataframe, i.e. ``data[nested_hierarchies[0]].unique()``. These are called the dimension
        coordinate values. In the example above, the dimension names ``"USA_state"`` and
        ``"ITA_state"``, are considered to belong to the ``"country"`` level, and ``"USA"`` and
        ``"ITA"`` are the country coordinate dimension values. Every node that isn't a leaf, adds a
        postfix to its dimension name that is the level of the subsequent branches of the nodes
        descendents. In our example, ``"USA_state"`` is the dimension name, and ``"state"`` is the
        name of the level of the branches beneath the ``"USA_state"`` node.

        Nodes further down the hierarchy will always have the coordinate values of the ancestor
        node as a prefix. For example, if there had been another level below the ``"state"``, for
        example ``"county"`` then the dimension name ``"USA_WA"`` would have had the post fix
        ``"county"`` appended to it, and the children of said node would have had the ``"USA_WA"``
        prefix added to them.

        The leaf nodes are dictionaries whose values are not other dictionaries. In the
        datastructure that we use, the values of leaf nodes can be either ``slice`` or
        ``numpy.ndarray`` instances. These indicate the iloc of the rows from the supplied ``data``
        where the combination of all the level coordinate values are found. In other words, these
        will be similar to ``data.groupby(nested_hierarchies).groups.values()``. Slices will be
        preferred and used only if the observation indexes are all consecutive. Finally, since the
        leaf nodes don't have any child level, their dimension names do not have a level postfix.

        Design principle
        ^^^^^^^^^^^^^^^^

        The hierarchy tree encodes all the information of the different levels of the hierarchy of
        the stratified data. By walking through the hierarchy tree, one can create random variables
        that follow the same hierarchical structure as the stratified data. Furthermore, the
        dimension names enables the usage of informative coordinate values for every individual
        random variable. Furthermore, by using a tree like structure directly, its possible to
        trace any ragged form of hierarchy, with potentially repeated values across levels.
        """
        if nested_hierarchies is None:
            self.nested_hierarchies = []
        else:
            self.nested_hierarchies = list(nested_hierarchies)
        self.data = data
        try:
            (
                self._coords,
                self._tree,
                self._dims_to_level_groups,
            ) = slice_data_by_nested_hierarchies(
                data=self.data,
                nested_hierarchies=self.nested_hierarchies,
                return_slices=True,
            )
        except ValueError:
            (
                self._coords,
                self._tree,
                self._dims_to_level_groups,
            ) = slice_data_by_nested_hierarchies(
                data=self.data,
                nested_hierarchies=self.nested_hierarchies,
                return_slices=False,
            )
        self._dim_to_level = {ROOT_LEVEL: ROOT_LEVEL}
        # Register root node
        self._root = Node(ROOT_LEVEL, ROOT_LEVEL, ROOT_LEVEL)
        self._nodes = {self.root: self.tree}
        self.dim_name_to_node = {ROOT_LEVEL: self.root}
        levels = [ROOT_LEVEL, None] + self.nested_hierarchies
        self._levels: Dict[DimName, List[LevelDetails]] = {k: [] for k in levels}
        self._depth_to_level = dict(enumerate(levels))
        self._level_depth = {v: k for k, v in self._depth_to_level.items()}
        self._depth = 0

        def register_root_level(subtree, **kwargs):
            # Walk the hierarchy tree for the first time and register all the meta information
            self.levels[ROOT_LEVEL] = [
                LevelDetails(
                    node=self.root,
                    depth=0,
                    ind=0,
                    is_leaf=False,
                    n_children=len(subtree),
                    observation_indexes=self.get_observation_indexes(self.root),
                )
            ]
            return ROOT_LEVEL

        def register_intermediate_level(
            parent, depth, ind, dim_name, level, subtree, **kwargs
        ):
            # Walk the hierarchy tree for the first time and register all the meta information
            node = Node(level=level, dim_name=dim_name, parent_dim=parent)
            self.nodes[node] = subtree
            self.dim_name_to_node[dim_name] = node
            self.levels[level].append(
                LevelDetails(
                    node=node,
                    depth=depth,
                    ind=ind,
                    is_leaf=False,
                    n_children=len(subtree),
                    observation_indexes=self.get_observation_indexes(node),
                )
            )
            self.dim_to_level[dim_name] = level
            return dim_name

        def register_leaf_level(parent, depth, ind, dim_name, level, subtree, **kwargs):
            # Walk the hierarchy tree for the first time and register all the meta information
            node = Node(level=level, dim_name=dim_name, parent_dim=parent)
            self.nodes[node] = subtree
            self.dim_name_to_node[dim_name] = node
            self.levels[level].append(
                LevelDetails(
                    node=node,
                    depth=depth,
                    ind=ind,
                    is_leaf=True,
                    n_children=0,
                    observation_indexes=self.get_observation_indexes(node),
                )
            )
            self.dim_to_level[dim_name] = level
            self.depth = depth
            return dim_name

        self.walk_hierarchy(
            root_callback=register_root_level,
            intermediate_callback=register_intermediate_level,
            leaf_callback=register_leaf_level,
        )

    @property
    def coords(self):
        """The hierarchy tree's dimension names and their coordinate values."""
        return self._coords

    @property
    def tree(self) -> HierarchyTree:
        """The hierarchy tree nested dictionary data structure."""
        return self._tree

    @property
    def dim_to_level(self):
        """A map from dimension names to the level they belong to."""
        return self._dim_to_level

    @property
    def dims_to_level_groups(self):
        """A map from dimension names to the level values in the ``data`` they belong to.

        The values of this dictionary are dictionaries of ``{level_name: level_value}``.
        You can use these to do
        ``self.data.query(" and ".join([f"{k}={v}" for k, v in self.dims_to_level_groups.items()])``
        """
        return self._dims_to_level_groups

    @property
    def root(self) -> Node:
        """The root node of the hierarchy tree.

        Returns
        -------
        root : Node
            A named tuple with the entries (level, dim_name, parent_dim) all set to the
            ``ROOT_LEVEL`` singleton.
        """
        return self._root

    @property
    def nodes(self) -> Dict[Node, HierarchyTree]:
        """A dictionary that maps from nodes to their child subtree in the hierarchy tree."""
        return self._nodes

    @property
    def levels(self) -> Dict[DimName, List[LevelDetails]]:
        """A dictionary that maps from level names to a list of all the node information in the level."""
        return self._levels

    @property
    def level_depth(self) -> Dict[DimName, int]:
        """Mapping between level names and the depth at which the dimension names belonging to said
        level are found.

        The root level will always map to 0 depth.
        """
        return self._level_depth

    @property
    def depth_to_level(self) -> Dict[int, DimName]:
        """Mapping between depths and the level names at which the dimensions names can be found.

        Depth 0 will always map onto the root level.
        """
        return self._depth_to_level

    @property
    def depth(self):
        """The depth at which the leaf nodes are found."""
        return self._depth

    @depth.setter
    def depth(self, value):
        self._depth = value

    def get_observation_indexes(self, node: Node) -> Union[slice, np.ndarray]:
        """Get the union of the observation indices of the leafs of the hierarchy tree starting
        from the supplied node.
        """

        def get_indexes(parent, subtree, **kwargs):
            if not isinstance(subtree, dict):
                return subtree

        return merge_observation_indexes(
            self.walk_hierarchy(node, leaf_callback=get_indexes)
        )

    def walk_hierarchy(
        self,
        starting_node: Optional[Node] = None,
        root_callback: Optional[Callable[..., Any]] = None,
        root_kwargs: Optional[Dict[str, Any]] = None,
        intermediate_callback: Optional[Callable[..., Any]] = None,
        intermediate_kwargs: Optional[Dict[str, Any]] = None,
        leaf_callback: Optional[Callable[..., Any]] = None,
        leaf_kwargs: Optional[Dict[str, Any]] = None,
        depth_cutoff: Optional[int] = None,
        level_cutoff: Optional[str] = None,
    ) -> List[Any]:
        """Walk down the hierarchy tree from a starting node and execute callbacks at each step.

        Parameters
        ----------
        starting_node : Optional[Node]
            The node from which to start walking down the hierarchy tree. If ``None``, the root node
            is used. If the node is not present in the hierarchy, a ``KeyError`` will be raised.
        root_callback : Optional[callable]
            A function that will be called when the walk reaches the root node. The callback must
            the following signature: ``def root_callback(**kwargs)``, and it will be called
            as ``root_callback(level=starting_node.level, subtree=subtree, hierarchy=self, **root_kwargs)``.
            The ``subtree`` keyword argument is the encountered node's (the root in this case) descendent subtree,
            and the ``hierarchy`` will be the calling ``NestedHierarchy`` instance. Any other key
            word argument can be specified through the ``root_kwargs`` optional dictionary.
            The value that is returned by the callback will be passed into the children of the
            node where the callback was executed.
            If ``root_callback`` is ``None``, then no callback is executed, and the children will be
            supplied a ``None`` value as their parent input.
        root_kwargs : Optional[Dict[str, Any]]
            The extra keyword arguments that will be unpacked into the ``root_callback`` call. This
            is only used if ``root_callback`` is not ``None``.
            If ``root_kwargs`` is ``None``, then no extra keywords are unpacked into the callback.
        intermediate_callback : Optional[callable]
            A function that will be called when the walk passes through a node that is not a leaf or
            the root. The callback must the following signature:
            ``def intermediate_callback(parent_value, **kwargs)``. It will be called
            passing the following keyword values:
            - ``depth`` the distance from the ``starting_node``
            - ``ind`` the node's coordinate value index
            - ``dim_name`` the node's dimension name
            - ``level`` the node dimension name's level in the hierarchy tree
            - ``subtree`` the encountered node's descendent subtree
            - ``hierarchy`` the calling ``NestedHierarchy`` instance.
            - Any other key word argument can be specified through the ``intermediate_kwargs`` optional dictionary.
            The value that is returned by the callback will be passed into the children of the
            node where the callback was executed.
            If ``intermediate_callback`` is ``None``, then no callback is executed, and the children
            will be supplied a ``None`` value as their ``parent_value`` input.
        intermediate_kwargs : Optional[Dict[str, Any]]
            The extra keyword arguments that will be unpacked into the ``intermediate_callback``
            call. This is only used if ``intermediate_callback`` is not ``None``.
            If ``intermediate_kwargs`` is ``None``, then no extra keywords are unpacked into the
            callback.
        leaf_callback : Optional[callable]
            A function that will be called when the walk reaches a leaf node. The callback must the
            following signature: ``def intermediate_callback(parent_value, **kwargs)``. It will
            be called passing the following keyword values:
            - ``depth`` the distance from the ``starting_node``
            - ``ind`` the node's coordinate value index
            - ``dim_name`` the node's dimension name
            - ``level`` the node dimension name's level in the hierarchy tree
            - ``subtree`` the encountered node's descendent subtree
            - ``hierarchy`` the calling ``NestedHierarchy`` instance.
            - Any other key word argument can be specified through the ``leaf_kwargs`` optional dictionary.
            The value that is returned by the callback will be appended to a list and returned.
            If ``leaf_callback`` is ``None``, then no callback is executed, and ``walk_hierarchy``
            will return an empty list.
        leaf_kwargs : Optional[int]
            The extra keyword arguments that will be unpacked into the ``leaf_callback`` call. This
            is only used if ``leaf_callback`` is not ``None``.
            If ``leaf_kwargs`` is ``None``, then no extra keywords are unpacked into the callback.
        depth_cutoff : Optional[int]
            If not ``None``, when the walk reaches a distance relative to the ``starting_node`` that
            is equal to ``depth_cutoff``, the walk will run the callbacks but not walk down the
            nodes' descendents.
        level_cutoff : Optional[str]
            If not ``None`` or not ``ROOT_LEVEL``, when the walk reaches the nodes where the
            dimension names of the requested ``level_cutoff`` are defined, the walk will run the
            callbacks but not walk down the nodes' descendents.

        Returns
        -------
        results : List[Any]
            If no cutoff was used, or the ``"depth_cutoff"`` or ``"level_cutoff"`` were never
            reached, ``results`` will be the list of the return values of ``leaf_callback`` on
            every leaf node of the hierarchy tree. If ``"depth_cutoff"`` or ``"level_cutoff"``
            was reached, the ``results`` will be the list of return values of the corresponding
            callback for the cutoff depth or level.
            If no callback was supplied for the returned nodes, then the list will be filled with
            as many ``None`` values as nodes in the hierarchy tree level.
            Each entry in the results list corresponds to the node present in the
            ``self.levels[self.depth_to_level[final_depth_reach]]`` list.

        Notes
        -----
        The starting node will be considered to be at ``depth=0``, and it will be taken as the root
        node of the walk.
        Note that while the ``depth_cutoff`` is defined in terms of the relative distance from the
        ``starting_node``, the ``level_cutoff`` operates on the full hierarchy tree's level list.

        """
        if starting_node is None:
            starting_node = self.root
        starting_depth = self.level_depth[starting_node.level]
        tree = self.nodes[starting_node]
        stack = [(0, None, starting_node.dim_name, tree, None)]
        leaf_outputs = []
        if (
            level_cutoff is not None
            and level_cutoff is not ROOT_LEVEL
            and depth_cutoff is not None
        ):
            raise ValueError(
                "Only one of 'level_cutoff' or 'depth_cutoff' can be specified at a time"
            )
        while stack:
            depth, ind, dim_name, subtree, args = stack.pop(0)
            level = self.depth_to_level[starting_depth + depth]
            if depth == 0 and root_callback is not None:
                if root_kwargs is None:
                    root_kwargs = {}
                args = root_callback(
                    level=level, subtree=subtree, hierarchy=self, **root_kwargs
                )
            elif depth > 0 and isinstance(subtree, dict):
                if intermediate_callback is not None:
                    if intermediate_kwargs is None:
                        intermediate_kwargs = {}
                    args = intermediate_callback(
                        args,
                        depth=depth,
                        ind=ind,
                        dim_name=dim_name,
                        level=level,
                        subtree=subtree,
                        hierarchy=self,
                        **intermediate_kwargs,
                    )
                else:
                    args = None
            elif not isinstance(subtree, dict) and leaf_callback is not None:
                if leaf_callback is not None:
                    if leaf_kwargs is None:
                        leaf_kwargs = {}
                    indexes: Indexes = subtree
                    args = leaf_callback(
                        args,
                        depth=depth,
                        ind=ind,
                        dim_name=dim_name,
                        level=level,
                        subtree=indexes,
                        hierarchy=self,
                        **leaf_kwargs,
                    )
                else:
                    args = None
                leaf_outputs.append(args)
            if isinstance(subtree, dict):
                if (
                    depth_cutoff is not None
                    and depth_cutoff is not ROOT_LEVEL
                    and depth == depth_cutoff
                ) or (
                    level_cutoff is not None
                    and depth_cutoff is not ROOT_LEVEL
                    and level == level_cutoff
                ):
                    leaf_outputs.append(args)
                    continue
                stack.extend(
                    [
                        (depth + 1, child_ind, child_dim, child_subtree, args)  # type: ignore
                        for child_ind, (child_dim, child_subtree) in enumerate(
                            subtree.items()
                        )
                    ]
                )
        return leaf_outputs

    def query_dim_names_and_observations(
        self,
        selected: Optional[Dict[str, Any]] = None,
        depth: Optional[int] = None,
        level: Optional[Union[Singleton, str]] = None,
    ) -> Dict[Optional[Union[Singleton, str]], Union[slice, np.ndarray]]:
        """Find the dimension names and corresponding observations indexes at a given depth of the
        hierarchy tree that match a selection query.

        This function will look at the ``NestedHierarchy.dims_to_level_groups`` attribute to find
        all the dimension names that match a selection query, and then return the dimension names
        at the desired depth or level of the tree. If the query matches nodes that are deeper than
        the requested depth or level, this function will work its way up the hierarchy tree and
        return the dimension names that are the ancestors at the desired depth of the matched nodes.

        Parameters
        ----------
        selected : Optional[Dict[str, Any]]
            The selection query. If not ``None``, it must be a dictionary whose keys should be
            labels that appearch in the ``NestedHierarchy.nested_hierarchies`` sequence, and whose
            values should the corresponding column values that we wish to select from the hierarchy
            tree.
        depth : Optional[int]
            The depth from the root node that the returned dimension names will have. If both
            ``depth`` and ``level`` are ``None``, then ``depth`` is set to 1. If both ``depth`` and
            ``level`` are supplied, ``level`` takes precedence.
        level : Optional[Union[Singleton, str]]
            The level at which the returned dimension names will reside in. If both
            ``depth`` and ``level`` are ``None``, then ``depth`` is set to 1. If both ``depth`` and
            ``level`` are supplied, ``level`` takes precedence. ``level`` can also be set to
            ``"all"``, which is equal to setting ``depth = NestedHierarchy.depth``

        Returns
        -------
        dimension_names_and_indexes : Dict[Optional[Union[Singleton, str]], Union[slice, np.ndarray]]
            A dictionary of dimension names and the corresponding observation indexes that match
            the selection query.
        """
        _depth: int
        if level is not None:
            if level == "all":
                _depth = self.depth
            else:
                _depth = self.level_depth[level]
        elif depth is None:
            _depth = 1
        elif depth < 0 or depth > self.depth:
            raise ValueError(
                f"Requested depth {depth} is out of bounds for the current hierarchy"
            )
        else:
            _depth = depth
        if selected is not None:
            selected_dimensions = [
                dim_name
                for dim_name, group in self.dims_to_level_groups.items()
                if all(group.get(k, None) == str(v) for k, v in selected.items())
            ]
        else:
            selected_dimensions = list(self.dims_to_level_groups)
        if len(selected_dimensions) == 0:
            # No dimension matched the query
            return {}
        selected_dimensions_levels = [
            self.dim_to_level[dim] for dim in selected_dimensions
        ]
        selected_dimensions_depths = [
            self.level_depth[level] for level in selected_dimensions_levels
        ]
        if any(d == _depth for d in selected_dimensions_depths):
            # The selection query matches exactly to the depth cutoff we want to use
            selected_dimensions = [
                dim
                for dim, d in zip(selected_dimensions, selected_dimensions_depths)
                if _depth == d
            ]
            observation_indexes = [
                self.get_observation_indexes(self.dim_name_to_node[dim_name])
                for dim_name in selected_dimensions
            ]
        elif all(d > _depth for d in selected_dimensions_depths):
            # The selection query matches dimensions that are deeper than the depth cutoff
            # This means that we need to use the observation_indexes of the matched dimensions
            # but use the dimensions in the ancestors at the cutoff depth
            starting_depth = min(selected_dimensions_depths)
            starting_dim_names = [
                dim
                for dim, d in zip(selected_dimensions, selected_dimensions_depths)
                if d == starting_depth
            ]
            starting_nodes = [
                self.dim_name_to_node[dim_name] for dim_name in starting_dim_names
            ]
            observation_indexes = [
                self.get_observation_indexes(node) for node in starting_nodes
            ]
            n_steps = starting_depth - _depth
            temp = {}
            for node, obs in zip(starting_nodes, observation_indexes):
                for _ in range(n_steps):
                    node = self.dim_name_to_node[node.parent_dim]
                if node.dim_name not in temp:
                    temp[node.dim_name] = obs
                else:
                    temp[node.dim_name] = merge_observation_indexes(
                        [temp[node.dim_name], obs]
                    )
            selected_dimensions = list(temp)
            observation_indexes = list(temp.values())
        return dict(zip(selected_dimensions, observation_indexes))
