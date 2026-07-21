#   Copyright 2023 - present PyMC Labs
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

try:
    import jax

    _jax_available = True
except ModuleNotFoundError:
    _jax_available = False

if _jax_available:
    from jax import numpy as jnp
    from pymc.distributions.multivariate import PosDefMatrix
    from pytensor.graph import Constant
    from pytensor.link.jax.dispatch import jax_funcify
    from pytensor.tensor.extra_ops import FillDiagonal
    from pytensor.tensor.shape import Reshape

    from homepy.blocks.distributions import BallBackwardOp

    # JAX Reshape that works with Deterministics
    # (see https://github.com/aesara-devs/aesara/discussions/807 - historical Aesara discussion)
    @jax_funcify.register(Reshape)
    def _jax_funcify_Reshape(op, node, **kwargs):
        shape = node.inputs[1]
        if isinstance(shape, Constant):
            constant_shape = shape.data

            def reshape(x, _):
                return jax.numpy.reshape(x, constant_shape)

        else:

            def reshape(x, shape):
                return jax.numpy.reshape(x, shape)

        return reshape

    @jax_funcify.register(BallBackwardOp)
    def _jax_funcify_BallBackwardOp(op, node, storage_map, **kwargs):
        def f(value, *inputs):
            radius = jnp.sqrt(jnp.sum(value**2, axis=-1, keepdims=True))
            return (
                jnp.where(radius < 1e-6, value, value / radius * jnp.arctan(radius))
                * 2
                / jnp.pi
            )

        return f

    @jax_funcify.register(FillDiagonal)
    def _jax_funcify_FillDiagonal(op, node, **kwargs):
        def f(value, diagonal):
            i, j = jnp.diag_indices(min(value.shape[-2:]))
            return value.at[..., i, j].set(diagonal)

        return f

    @jax_funcify.register(PosDefMatrix)
    def _jax_funcify_PosDefMatrix(op, node, **kwargs):
        def f(m):
            return ~jnp.isnan(jnp.linalg.cholesky(m)).any()

        return f
