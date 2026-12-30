# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pytype: skip-file
"""Tests for rax._src.losses."""

import doctest
import functools
import math
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import rax
from rax._src import losses

# Export symbols from math for conciser test value definitions.
exp = math.exp
log = math.log
logloss = lambda x: log(1.0 + exp(-x))
sigmoid = lambda x: 1.0 / (1.0 + exp(-x))
discount = lambda r: 1.0 / math.log2(r + 1.0)
dcg2_discount = lambda d: abs(discount(d) - discount(d + 1))


class LossesTest(parameterized.TestCase):

  @parameterized.parameters([
      {
          "loss_fn": losses.softmax_loss,
          "expected_value": -(
              log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
              + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
          ),
      },
      {
          "loss_fn": losses.listmle_loss,
          "expected_value": -sum([
              log(exp(1.0) / (exp(1.0) + exp(2.0) + exp(0.0) + exp(3.0))),
              log(exp(2.0) / (exp(2.0) + exp(0.0) + exp(3.0))),
              log(exp(0.0) / (exp(0.0) + exp(3.0))),
              log(exp(3.0) / (exp(3.0))),
          ]),
      },
      {
          "loss_fn": losses.poly1_softmax_loss,
          "expected_value": (
              -(
                  log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
                  + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
              )
              + (
                  1.0
                  - (
                      0.5
                      * exp(2.0)
                      / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))
                      + 0.5
                      * (exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
                  )
              )
          ),
      },
      {
          "loss_fn": losses.unique_softmax_loss,
          "expected_value": -(
              log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(2.0)))
              + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0)))
          ),
      },
      {
          "loss_fn": functools.partial(losses.poly1_softmax_loss, epsilon=0.1),
          "expected_value": (
              -(
                  log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
                  + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
              )
              + 0.1
              * (
                  1.0
                  - (
                      0.5
                      * exp(2.0)
                      / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))
                      + 0.5
                      * (exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
                  )
              )
          ),
      },
      {
          "loss_fn": losses.pairwise_hinge_loss,
          "expected_value": (3.0 - 1.0 + 1.0) + (3.0 - 2.0 + 1.0),
      },
      {
          "loss_fn": losses.pairwise_logistic_loss,
          "expected_value": (
              logloss(1.0 - 0.0)
              + logloss(1.0 - 3.0)
              + logloss(2.0 - 3.0)
              + logloss(2.0 - 0.0)
          ),
      },
      {
          "loss_fn": losses.lambda_loss,
          "expected_value": (
              (
                  dcg2_discount(1) * (logloss(1.0 - 0.0) + logloss(2.0 - 3.0))
                  + dcg2_discount(2) * (logloss(1.0 - 3.0) + logloss(2.0 - 0.0))
              )
              / (discount(1) + discount(2))
          ),
      },
      {
          "loss_fn": functools.partial(
              losses.lambda_loss,
              lambdaweight_fn=functools.partial(
                  rax.dcg_lambdaweight,
                  normalize=True,
                  scale_by_list_size=False,
              ),
          ),
          "expected_value": (
              (
                  abs(discount(3) - discount(4)) * logloss(1.0 - 0.0)
                  + abs(discount(3) - discount(1)) * logloss(1.0 - 3.0)
                  + abs(discount(2) - discount(1)) * logloss(2.0 - 3.0)
                  + abs(discount(2) - discount(4)) * logloss(2.0 - 0.0)
              )
              / (discount(1) + discount(2))
          ),
      },
      {
          "loss_fn": losses.pairwise_soft_zero_one_loss,
          "expected_value": (
              sigmoid(-(1.0 - 0.0))
              + sigmoid(-(1.0 - 3.0))
              + sigmoid(-(2.0 - 3.0))
              + sigmoid(-(2.0 - 0.0))
          ),
      },
      {
          "loss_fn": losses.pointwise_sigmoid_loss,
          "expected_value": (
              -log(1.0 - sigmoid(0.0))
              - log(1.0 - sigmoid(3.0))
              - log(sigmoid(1.0))
              - log(sigmoid(2.0))
          ),
      },
      {
          "loss_fn": losses.pointwise_mse_loss,
          "expected_value": (
              (0.0 - 0.0) ** 2
              + (3.0 - 0.0) ** 2
              + (1.0 - 1.0) ** 2
              + (2.0 - 1.0) ** 2
          ),
      },
      {
          "loss_fn": losses.pairwise_mse_loss,
          "expected_value": (
              ((0.0 - 3.0) - (0.0 - 0.0)) ** 2
              + ((0.0 - 1.0) - (0.0 - 1.0)) ** 2
              + ((0.0 - 2.0) - (0.0 - 1.0)) ** 2
              + ((3.0 - 0.0) - (0.0 - 0.0)) ** 2
              + ((3.0 - 1.0) - (0.0 - 1.0)) ** 2
              + ((3.0 - 2.0) - (0.0 - 1.0)) ** 2
              + ((1.0 - 0.0) - (1.0 - 0.0)) ** 2
              + ((1.0 - 3.0) - (1.0 - 0.0)) ** 2
              + ((1.0 - 2.0) - (1.0 - 1.0)) ** 2
              + ((2.0 - 0.0) - (1.0 - 0.0)) ** 2
              + ((2.0 - 3.0) - (1.0 - 0.0)) ** 2
              + ((2.0 - 1.0) - (1.0 - 1.0)) ** 2
          ),
      },
      {
          "loss_fn": losses.pairwise_qr_loss,
          "expected_value": (
              0.5
              * (
                  ((1.0 - 0.0) - (1.0 - 0.0))
                  + ((1.0 - 0.0) - (1.0 - 3.0))
                  + ((1.0 - 0.0) - (2.0 - 3.0))
              )
              + 0.5 * (((2.0 - 0.0) - (1.0 - 0.0)))
          ),
      },
      {
          "loss_fn": functools.partial(losses.pairwise_qr_loss, tau=1.0),
          "expected_value": (
              1.0
              * (
                  ((1.0 - 0.0) - (1.0 - 0.0))
                  + ((1.0 - 0.0) - (1.0 - 3.0))
                  + ((1.0 - 0.0) - (2.0 - 3.0))
              )
              + 0.0 * (((2.0 - 0.0) - (1.0 - 0.0)))
          ),
      },
      {
          "loss_fn": functools.partial(losses.pairwise_qr_loss, squared=True),
          "expected_value": (
              0.5
              * (
                  ((1.0 - 0.0) - (1.0 - 0.0)) ** 2
                  + ((1.0 - 0.0) - (1.0 - 3.0)) ** 2
                  + ((1.0 - 0.0) - (2.0 - 3.0)) ** 2
              )
              + 0.5 * (((2.0 - 0.0) - (1.0 - 0.0)) ** 2)
          ),
      },
  ])
  def test_computes_loss_value(self, loss_fn, expected_value):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 1.0, 1.0])

    loss = loss_fn(scores, labels, reduce_fn=jnp.sum)

    np.testing.assert_allclose(jnp.asarray(expected_value), loss, rtol=1e-5)

  @parameterized.parameters([
      {
          "loss_fn": losses.softmax_loss,
          "expected_value": -(
              (-2.1e26 - (0.0 + -2.1e26 + 3.4e37 + 42.0))
              + (3.4e37 - (0.0 + -2.1e26 + 3.4e37 + 42.0))
          ),
      },
      {"loss_fn": losses.listmle_loss, "expected_value": 3.4e37},
      {
          "loss_fn": losses.poly1_softmax_loss,
          "expected_value": -(
              (-2.1e26 - (0.0 + -2.1e26 + 3.4e37 + 42.0))
              + (3.4e37 - (0.0 + -2.1e26 + 3.4e37 + 42.0))
          ),
      },
      {
          "loss_fn": losses.unique_softmax_loss,
          "expected_value": -(
              (-2.1e26 - (0.0 + 42.0)) + (3.4e37 - (0.0 + 3.4e37 + 42.0))
          ),
      },
      {
          "loss_fn": losses.pairwise_hinge_loss,
          "expected_value": (1.0 - (-2.1e26 - 0.0)) + (1.0 - (-2.1e26 - 42.0)),
      },
      {
          "loss_fn": losses.pairwise_logistic_loss,
          "expected_value": 2.1e26 + 2.1e26,
      },
      {
          "loss_fn": losses.lambda_loss,
          "expected_value": (
              2.1e26
              * (dcg2_discount(1) + dcg2_discount(2))
              / (discount(1) + discount(2))
          ),
      },
      {
          "loss_fn": losses.pairwise_soft_zero_one_loss,
          "expected_value": 1.0 + 1.0,
      },
      {
          "loss_fn": losses.pointwise_sigmoid_loss,
          "expected_value": 2.1e26 - log(1.0 - sigmoid(0.0)) + 42.0,
      },
      {
          "loss_fn": losses.pointwise_mse_loss,
          "expected_value": (
              (0.0 - 0.0) ** 2
              + (-2.1e26 - 1.0) ** 2
              + (3.4e37 - 1.0) ** 2
              + (42.0 - 0.0) ** 2
          ),
      },
      {
          "loss_fn": losses.pairwise_mse_loss,
          "expected_value": (
              (2.1e26 - -1.0) ** 2
              + (-3.4e37 - -1.0) ** 2
              + (-42.0 - 0.0) ** 2
              + (-2.1e26 - 1.0) ** 2
              + ((-2.1e26 - 3.4e37) - 0.0) ** 2
              + ((-2.1e26 - 42.0) - 1.0) ** 2
              + (3.4e37 - 1.0) ** 2
              + ((3.4e37 - -2.1e26) - 0.0) ** 2
              + ((3.4e37 - 42.0) - 1.0) ** 2
              + (42.0 - 0.0) ** 2
              + ((42.0 - -2.1e26) - -1.0) ** 2
              + ((42.0 - 3.4e37) - -1.0) ** 2
          ),
      },
      {
          "loss_fn": losses.pairwise_qr_loss,
          "expected_value": (
              0.5
              * (
                  ((1.0 - 0.0) - (-2.1e26 - 0.0))
                  + ((1.0 - 0.0) - (-2.1e26 - 42.0))
              )
              + 0.5
              * (
                  ((3.4e37 - 0.0) - (1.0 - 0.0))
                  + ((3.4e37 - 42.0) - (1.0 - 0.0))
              )
          ),
      },
  ])
  def test_computes_loss_with_extreme_inputs(self, loss_fn, expected_value):
    scores = jnp.asarray([0.0, -2.1e26, 3.4e37, 42.0])
    labels = jnp.asarray([0.0, 1.0, 1.0, 0.0])

    loss = loss_fn(scores, labels, reduce_fn=jnp.sum)

    np.testing.assert_allclose(jnp.asarray(expected_value), loss)

  @parameterized.parameters([
      {"loss_fn": losses.softmax_loss, "expected_value": 0.0},
      {
          "loss_fn": losses.listmle_loss,
          "expected_value": -sum([
              log(exp(0.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))),
              log(exp(3.0) / (exp(3.0) + exp(1.0) + exp(2.0))),
              log(exp(1.0) / (exp(1.0) + exp(2.0))),
              log(exp(2.0) / (exp(2.0))),
          ]),
      },
      {
          "loss_fn": losses.poly1_softmax_loss,
          "expected_value": (
              1.0
              - sum([
                  0.25
                  * (exp(0.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))),
                  0.25
                  * (exp(3.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))),
                  0.25
                  * (exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))),
                  0.25
                  * (exp(2.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))),
              ])
          ),
      },
      {"loss_fn": losses.unique_softmax_loss, "expected_value": 0.0},
      {"loss_fn": losses.pairwise_hinge_loss, "expected_value": 0.0},
      {"loss_fn": losses.pairwise_logistic_loss, "expected_value": 0.0},
      {"loss_fn": losses.lambda_loss, "expected_value": 0.0},
      {
          "loss_fn": losses.pairwise_soft_zero_one_loss,
          "expected_value": 0.0,
      },
      {
          "loss_fn": losses.pointwise_sigmoid_loss,
          "expected_value": (
              -log(1.0 - sigmoid(0.0))
              - log(1.0 - sigmoid(3.0))
              - log(1.0 - sigmoid(1.0))
              - log(1.0 - sigmoid(2.0))
          ),
      },
      {
          "loss_fn": losses.pointwise_mse_loss,
          "expected_value": (
              (0.0 - 0.0) ** 2
              + (3.0 - 0.0) ** 2
              + (1.0 - 0.0) ** 2
              + (2.0 - 0.0) ** 2
          ),
      },
      {
          "loss_fn": losses.pairwise_mse_loss,
          "expected_value": (
              (-3.0) ** 2
              + (-1.0) ** 2
              + (-2.0) ** 2
              + 3.0**2
              + 2.0**2
              + 1.0**2
              + 1.0**2
              + (-2.0) ** 2
              + (-1.0) ** 2
              + 2.0**2
              + (-1.0) ** 2
              + 1.0**2
          ),
      },
      {"loss_fn": losses.pairwise_qr_loss, "expected_value": 0.0},
  ])
  def test_computes_loss_for_zero_labels(self, loss_fn, expected_value):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 0.0, 0.0])

    loss = loss_fn(scores, labels, reduce_fn=jnp.sum)

    np.testing.assert_allclose(jnp.asarray(expected_value), loss)

  @parameterized.parameters([
      {
          "loss_fn": losses.softmax_loss,
          "expected_value": -(
              2.0 * log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
              + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
          ),
      },
      {
          "loss_fn": losses.poly1_softmax_loss,
          "expected_value": (
              -(
                  2.0
                  * log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
                  + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
              )
              + (
                  1.0
                  - (
                      2.0
                      / 3.0
                      * exp(2.0)
                      / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0))
                      + 1.0
                      / 3.0
                      * (exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0) + exp(2.0)))
                  )
              )
          ),
      },
      {
          "loss_fn": losses.unique_softmax_loss,
          "expected_value": -(
              2.0 * log(exp(2.0) / (exp(0.0) + exp(3.0) + exp(2.0)))
              + log(exp(1.0) / (exp(0.0) + exp(3.0) + exp(1.0)))
          ),
      },
      {"loss_fn": losses.pairwise_hinge_loss, "expected_value": 7.0},
      {
          "loss_fn": losses.pairwise_logistic_loss,
          "expected_value": 5.320569,
      },
      {
          "loss_fn": losses.lambda_loss,
          "expected_value": (
              (
                  dcg2_discount(1)
                  * (2.0 * logloss(2.0 - 3.0) + logloss(1.0 - 0.0))
                  + dcg2_discount(2)
                  * (2.0 * logloss(2.0 - 0.0) + logloss(1.0 - 3.0))
              )
              / (discount(1) + discount(2))
          ),
      },
      {
          "loss_fn": losses.pairwise_soft_zero_one_loss,
          "expected_value": 2.850261,
      },
      {
          "loss_fn": losses.pointwise_sigmoid_loss,
          "expected_value": (
              -log(1.0 - sigmoid(0.0))
              - log(1.0 - sigmoid(3.0))
              - 2.0 * log(sigmoid(2.0))
              - log(sigmoid(1.0))
          ),
      },
      {
          "loss_fn": losses.pointwise_mse_loss,
          "expected_value": (
              (0.0 - 0.0) ** 2
              + (3.0 - 0.0) ** 2
              + 2.0 * (2.0 - 1.0) ** 2
              + (1.0 - 1.0) ** 2
          ),
      },
      {
          "loss_fn": losses.pairwise_mse_loss,
          "expected_value": (
              (
                  1.0
                  * (
                      (-3.0 - 0.0) ** 2
                      + (-2.0 - -1.0) ** 2
                      + (-1.0 - -1.0) ** 2
                  )
              )
              + (
                  1.0
                  * ((3.0 - 0.0) ** 2 + (1.0 - -1.0) ** 2 + (2.0 - -1.0) ** 2)
              )
              + (
                  2.0
                  * ((2.0 - 1.0) ** 2 + (-1.0 - 1.0) ** 2 + (1.0 - 0.0) ** 2)
              )
              + (
                  1.0
                  * ((1.0 - 1.0) ** 2 + (-2.0 - 1.0) ** 2 + (-1.0 - 0.0) ** 2)
              )
          ),
      },
  ])
  def test_computes_weighted_loss_value(self, loss_fn, expected_value):
    scores = jnp.asarray([0.0, 3.0, 2.0, 1.0])
    labels = jnp.asarray([0.0, 0.0, 1.0, 1.0])
    weights = jnp.asarray([1.0, 1.0, 2.0, 1.0])

    loss = loss_fn(scores, labels, weights=weights, reduce_fn=jnp.sum)

    np.testing.assert_allclose(jnp.asarray(expected_value), loss, rtol=1e-6)

  @parameterized.parameters([{
      "loss_fn":
          losses.softmax_loss,
      "expected_value": [
          -(log(exp(2.) / (exp(0.) + exp(3.) + exp(1.) + exp(2.))) +
            log(exp(1.) / (exp(0.) + exp(3.) + exp(1.) + exp(2.)))),
          -(2. * log(exp(3.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.))) +
            log(exp(4.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.))))
      ]
  }, {
      "loss_fn":
          losses.listmle_loss,
      "expected_value": [
          -sum([
              log(exp(1.) / (exp(1.) + exp(2.) + exp(0.) + exp(3.))),
              log(exp(2.) / (exp(2.) + exp(0.) + exp(3.))),
              log(exp(0.) / (exp(0.) + exp(3.))),
              log(exp(3.) / (exp(3.))),
          ]), -sum([
              log(exp(3.) / (exp(3.) + exp(4.) + exp(1.) + exp(2.))),
              log(exp(4.) / (exp(4.) + exp(1.) + exp(2.))),
              log(exp(1.) / (exp(1.) + exp(2.))),
              log(exp(2.) / (exp(2.))),
          ])
      ]
  }, {
      "loss_fn":
          losses.poly1_softmax_loss,
      "expected_value": [
          -(log(exp(2.) / (exp(0.) + exp(3.) + exp(1.) + exp(2.))) +
            log(exp(1.) / (exp(0.) + exp(3.) + exp(1.) + exp(2.)))) +
          (1. - (0.5 * (exp(2.) / (exp(0.) + exp(3.) + exp(1.) + exp(2.))) +
                 0.5 * (exp(1.) / (exp(0.) + exp(3.) + exp(1.) + exp(2.))))),
          -(2. * log(exp(3.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.))) +
            log(exp(4.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.)))) +
          (1. - (2. / 3. * (exp(3.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.))) +
                 1. / 3. * (exp(4.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.)))))
      ]
  }, {
      "loss_fn":
          losses.unique_softmax_loss,
      "expected_value": [
          -(log(exp(2.) / (exp(0.) + exp(3.) + exp(2.))) +
            log(exp(1.) / (exp(0.) + exp(3.) + exp(1.)))),
          -(3. * log(exp(3.) / (exp(3.) + exp(1.) + exp(4.) + exp(2.))) +
            log(exp(4.) / (exp(1.) + exp(4.) + exp(2.))))
      ]
  }, {
      "loss_fn": losses.pairwise_hinge_loss,
      "expected_value": [(3. - 1. + 1.) + (3. - 2. + 1.), (4. - 3. + 1.)]
  }, {
      "loss_fn":
          losses.pairwise_logistic_loss,
      "expected_value": [
          logloss(1. - 0.) + logloss(1. - 3.) + logloss(2. - 3.) +
          logloss(2. - 0.),
          logloss(3. - 1.) + logloss(3. - 4.) + logloss(3. - 2.) +
          logloss(4. - 1.) + logloss(4. - 2.)
      ]
  }, {
      "loss_fn":
          losses.lambda_loss,
      "expected_value": [
          (dcg2_discount(1) * (logloss(1. - 0.) + logloss(2. - 3.)) +
           dcg2_discount(2) * (logloss(1. - 3.) + logloss(2. - 0.))) /
          (discount(1) + discount(2)),
          (dcg2_discount(1) * (2. * logloss(3. - 4.) + 3. * logloss(3. - 2.)) +
           dcg2_discount(2) * (3. * logloss(3. - 1.) + logloss(4. - 2.)) +
           dcg2_discount(3) * logloss(4. - 1.)) /
          (3. * discount(1) + discount(2))
      ]
  }, {
      "loss_fn":
          losses.pointwise_sigmoid_loss,
      "expected_value": [
          -log(1. - sigmoid(0.)) - log(1. - sigmoid(3.)) - log(sigmoid(1.)) -
          log(sigmoid(2.)),
          -log(sigmoid(3.)) - log(1. - sigmoid(1.)) - log(sigmoid(4.)) -
          log(1. - sigmoid(2.))
      ]
  }, {
      "loss_fn":
          losses.pointwise_mse_loss,
      "expected_value": [
          (0. - 0.)**2 + (3. - 0.)**2 + (1. - 1.)**2 + (2. - 1.)**2,
          (3. - 2.)**2 + (1. - 0.)**2 + (4. - 1.)**2 + (2. - 0.)**2
      ]
  }, {
      "loss_fn":
          losses.pairwise_mse_loss,
      "expected_value": [
          (-3. - 0.)**2 + (-1. - -1.)**2 + (-2. - -1.)**2 +
          (3. - 0.)**2 + (2. - -1.)**2 + (1. - -1.)**2 +
          (1. - 1.)**2 + (-2. - 1.)**2 + (-1. - 0.)**2 +
          (2. - 1.)**2 + (-1. - 1.)**2 + (1. - 0.)**2,
          (2. - 2.)**2 + (-1. - 1.)**2 + (1. - 2.)**2 +
          (-2. - -2.)**2 + (-3. - -1.)**2 + (-1. - 0.)**2 +
          (1. - -1.)**2 + (3. - 1.)**2 + (2. - 1.)**2 +
          (-1. - -2.)**2 + (1. - 0.)**2 + (-2. - -1.)**2
      ]
  }])  # pyformat: disable
  def test_computes_loss_value_with_vmap(self, loss_fn, expected_value):
    scores = jnp.asarray([[0.0, 3.0, 1.0, 2.0], [3.0, 1.0, 4.0, 2.0]])
    labels = jnp.asarray([[0.0, 0.0, 1.0, 1.0], [2.0, 0.0, 1.0, 0.0]])

    loss_fn = functools.partial(loss_fn, reduce_fn=jnp.sum)
    vmap_loss_fn = jax.vmap(loss_fn, in_axes=(0, 0), out_axes=0)
    loss = vmap_loss_fn(scores, labels)

    np.testing.assert_allclose(jnp.asarray(expected_value), loss, rtol=1e-5)

  @parameterized.parameters([
      {
          "loss_fn": losses.softmax_loss,
          "expected_value": [
              -log(exp(2.0) / (exp(2.0) + exp(1.0) + exp(3.0))),
              -log(exp(1.5) / (exp(1.0) + exp(0.5) + exp(1.5))),
          ],
          "normalizer": 2.0,
      },
      {
          "loss_fn": losses.listmle_loss,
          "expected_value": [
              -sum([
                  log(exp(2.0) / (exp(2.0) + exp(1.0) + exp(3.0))),
                  log(exp(1.0) / (exp(1.0) + exp(3.0))),
                  log(exp(3.0) / (exp(3.0))),
              ]),
              -sum([
                  log(exp(1.5) / (exp(1.5) + exp(1.0) + exp(0.5))),
                  log(exp(1.0) / (exp(1.0) + exp(0.5))),
                  log(exp(0.5) / (exp(0.5))),
              ]),
          ],
          "normalizer": 2.0,
      },
      {
          "loss_fn": losses.poly1_softmax_loss,
          "expected_value": [
              -log(exp(2.0) / (exp(2.0) + exp(1.0) + exp(3.0)))
              + (1.0 - (exp(2.0) / (exp(2.0) + exp(1.0) + exp(3.0)))),
              -log(exp(1.5) / (exp(1.0) + exp(0.5) + exp(1.5)))
              + (1.0 - (exp(1.5) / (exp(1.0) + exp(0.5) + exp(1.5)))),
          ],
          "normalizer": 2.0,
      },
      {
          "loss_fn": losses.unique_softmax_loss,
          "expected_value": [
              -log(exp(2.0) / (exp(2.0) + exp(1.0) + exp(3.0))),
              -log(exp(1.5) / (exp(1.0) + exp(0.5) + exp(1.5))),
          ],
          "normalizer": 2.0,
      },
      {
          "loss_fn": losses.pairwise_hinge_loss,
          "expected_value": [2.0, 0.5],
          "normalizer": 4.0,
      },
      {
          "loss_fn": losses.pairwise_logistic_loss,
          "expected_value": [
              logloss(2.0 - 1.0) + logloss(2.0 - 3.0),
              logloss(1.5 - 1.0) + logloss(1.5 - 0.5),
          ],
          "normalizer": 4.0,
      },
      {
          "loss_fn": losses.lambda_loss,
          "expected_value": [
              dcg2_discount(1) * (logloss(2.0 - 1.0) + logloss(2.0 - 3.0)),
              dcg2_discount(1) * logloss(1.5 - 1.0)
              + dcg2_discount(2) * logloss(1.5 - 0.5),
          ],
          "normalizer": 3.0 * dcg2_discount(1) + dcg2_discount(2),
      },
      {
          "loss_fn": losses.pairwise_soft_zero_one_loss,
          "expected_value": [
              sigmoid(-(2.0 - 1.0)) + sigmoid(-(2.0 - 3.0)),
              sigmoid(-(1.5 - 1.0)) + sigmoid(-(1.5 - 0.5)),
          ],
          "normalizer": 4.0,
      },
      {
          "loss_fn": losses.pointwise_sigmoid_loss,
          "expected_value": [
              -log(sigmoid(2.0))
              - log(1.0 - sigmoid(1.0))
              - log(1.0 - sigmoid(3.0)),
              -log(sigmoid(1.5))
              - log(1.0 - sigmoid(1.0))
              - log(1.0 - sigmoid(0.5)),
          ],
          "normalizer": 6.0,
      },
      {
          "loss_fn": losses.pointwise_mse_loss,
          "expected_value": [
              (2.0 - 1.0) ** 2 + (1.0 - 0.0) ** 2 + (3.0 - 0.0) ** 2,
              (1.0 - 0.0) ** 2 + (0.5 - 0.0) ** 2 + (1.5 - 1.0) ** 2,
          ],
          "normalizer": 6.0,
      },
      {
          "loss_fn": losses.pairwise_mse_loss,
          "expected_value": [
              (1.0 - 1.0) ** 2
              + (-1.0 - 1.0) ** 2
              + (-1.0 - -1.0) ** 2
              + (-2.0 - 0.0) ** 2
              + (1.0 - -1.0) ** 2
              + (2.0 - 0.0) ** 2,
              (0.5 - 0.0) ** 2
              + (-0.5 - -1.0) ** 2
              + (-0.5 - 0.0) ** 2
              + (-1.0 - -1.0) ** 2
              + (0.5 - 1.0) ** 2
              + (1.0 - 1.0) ** 2,
          ],
          "normalizer": 9.0 + 9.0,
      },
      {
          "loss_fn": losses.pairwise_qr_loss,
          "expected_value": [
              0.5 * (((1.0 - 0.0) - (2.0 - 1.0)) + ((1.0 - 0.0) - (2.0 - 3.0))),
              0.5 * (((1.0 - 0.0) - (1.5 - 1.0)) + ((1.0 - 0.0) - (1.5 - 0.5))),
          ],
          "normalizer": 4.0,
      },
  ])
  def test_computes_reduced_loss(self, loss_fn, expected_value, normalizer):
    scores = jnp.array([[2.0, 1.0, 3.0], [1.0, 0.5, 1.5]])
    labels = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    expected_value = jnp.asarray(expected_value)

    mean_loss = loss_fn(scores, labels, reduce_fn=jnp.mean)
    sum_loss = loss_fn(scores, labels, reduce_fn=jnp.sum)

    np.testing.assert_allclose(
        mean_loss, jnp.sum(expected_value) / normalizer, rtol=1e-5
    )
    np.testing.assert_allclose(sum_loss, jnp.sum(expected_value))

  @parameterized.parameters([
      {"loss_fn": losses.softmax_loss, "expected_shape": (2,)},
      {"loss_fn": losses.listmle_loss, "expected_shape": (2,)},
      {"loss_fn": losses.poly1_softmax_loss, "expected_shape": (2,)},
      {"loss_fn": losses.unique_softmax_loss, "expected_shape": (2,)},
      {"loss_fn": losses.pairwise_hinge_loss, "expected_shape": (2, 9)},
      {"loss_fn": losses.pairwise_logistic_loss, "expected_shape": (2, 9)},
      {"loss_fn": losses.lambda_loss, "expected_shape": (2, 9)},
      {
          "loss_fn": losses.pairwise_soft_zero_one_loss,
          "expected_shape": (2, 9),
      },
      {"loss_fn": losses.pairwise_mse_loss, "expected_shape": (2, 9)},
      {"loss_fn": losses.pairwise_qr_loss, "expected_shape": (2, 9)},
      {"loss_fn": losses.pointwise_sigmoid_loss, "expected_shape": (2, 3)},
      {"loss_fn": losses.pointwise_mse_loss, "expected_shape": (2, 3)},
  ])
  def test_computes_unreduced_loss(self, loss_fn, expected_shape):
    scores = jnp.array([[2.0, 1.0, 3.0], [1.0, 0.5, 1.5]])
    labels = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    none_loss = loss_fn(scores, labels, reduce_fn=None)
    sum_loss = loss_fn(scores, labels, reduce_fn=jnp.sum)

    self.assertEqual(none_loss.shape, expected_shape)
    self.assertEqual(jnp.sum(none_loss), sum_loss)

  @parameterized.parameters([
      losses.pointwise_mse_loss,
      losses.pointwise_sigmoid_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      functools.partial(
          losses.lambda_loss,
          lambdaweight_fn=functools.partial(
              rax.dcg2_lambdaweight,
              normalize=True,
              scale_by_list_size=False,
              topn=2,
          ),
      ),
      losses.pairwise_soft_zero_one_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.softmax_loss,
      losses.unique_softmax_loss,
      losses.poly1_softmax_loss,
      losses.listmle_loss,
  ])
  def test_computes_loss_value_with_segments(self, loss_fn):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0, 4.0, 3.0, 0.0, 2.0])
    labels = jnp.asarray([0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0])
    segments = jnp.asarray([0, 0, 1, 1, 1, 2, 3, 3])

    list_scores = jnp.asarray(
        [[0.0, 3.0, 0.0], [1.0, 2.0, 4.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    )
    list_labels = jnp.asarray(
        [[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    )
    list_mask = jnp.asarray(
        [[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=jnp.bool_
    )

    loss = loss_fn(scores, labels, segments=segments)
    expected_loss = loss_fn(list_scores, list_labels, where=list_mask)

    np.testing.assert_allclose(expected_loss, loss, rtol=1e-5)

  @parameterized.parameters([
      losses.pointwise_mse_loss,
      losses.pointwise_sigmoid_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      losses.pairwise_soft_zero_one_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.softmax_loss,
      losses.unique_softmax_loss,
      losses.poly1_softmax_loss,
      losses.listmle_loss,
  ])
  def test_computes_loss_value_with_segments_and_mask(self, loss_fn):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0, 4.0, 3.0, 0.0, 2.0, 0.0, 0.0])
    labels = jnp.asarray([0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    segments = jnp.asarray([0, 0, 1, 1, 1, 2, 3, 3, 0, 0])
    where = jnp.asarray([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=jnp.bool_)

    list_scores = jnp.asarray(
        [[0.0, 3.0, 0.0], [1.0, 2.0, 4.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    )
    list_labels = jnp.asarray(
        [[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    )
    list_mask = jnp.asarray(
        [[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=jnp.bool_
    )

    loss = loss_fn(scores, labels, segments=segments, where=where)
    expected_loss = loss_fn(list_scores, list_labels, where=list_mask)

    np.testing.assert_allclose(expected_loss, loss, rtol=1e-5)

  @parameterized.parameters([
      losses.softmax_loss,
      losses.listmle_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      functools.partial(
          losses.lambda_loss,
          lambdaweight_fn=functools.partial(
              rax.dcg_lambdaweight, normalize=True, scale_by_list_size=False
          ),
      ),
      losses.pairwise_soft_zero_one_loss,
      losses.pointwise_sigmoid_loss,
      losses.pointwise_mse_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.poly1_softmax_loss,
      losses.unique_softmax_loss,
  ])
  def test_computes_loss_value_with_where(self, loss_fn):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 2.0, 1.0])
    where = jnp.asarray([True, True, True, False])
    expected_scores = jnp.asarray([0.0, 3.0, 1.0])
    expected_labels = jnp.asarray([0.0, 0.0, 2.0])

    loss = loss_fn(scores, labels, where=where)
    expected_loss = loss_fn(expected_scores, expected_labels)

    np.testing.assert_allclose(expected_loss, loss)

  @parameterized.parameters([
      losses.softmax_loss,
      losses.listmle_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      losses.pairwise_soft_zero_one_loss,
      losses.pointwise_sigmoid_loss,
      losses.pointwise_mse_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.poly1_softmax_loss,
      losses.unique_softmax_loss,
  ])
  def test_computes_loss_value_with_all_masked(self, loss_fn):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 1.0, 1.0])
    where = jnp.asarray([False, False, False, False])

    loss = loss_fn(scores, labels, where=where)

    np.testing.assert_allclose(jnp.asarray(0.0), loss, atol=1e-7)

  @parameterized.parameters([
      losses.softmax_loss,
      losses.listmle_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      losses.pairwise_soft_zero_one_loss,
      losses.pointwise_sigmoid_loss,
      losses.pointwise_mse_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.poly1_softmax_loss,
      losses.unique_softmax_loss,
  ])
  def test_computes_loss_with_arbitrary_batch_dimensions(self, loss_fn):
    scores = jnp.asarray([2.0, 3.0, 1.0])
    labels = jnp.asarray([0.0, 0.0, 1.0])
    where = jnp.asarray([False, True, True])
    original_loss = loss_fn(scores, labels, where=where)

    scores = jnp.asarray([[[[2.0, 3.0, 1.0]]]])
    labels = jnp.asarray([[[[0.0, 0.0, 1.0]]]])
    where = jnp.asarray([[[[False, True, True]]]])
    batched_loss = loss_fn(scores, labels, where=where)

    np.testing.assert_allclose(original_loss, batched_loss)

  @parameterized.parameters([
      losses.softmax_loss,
      losses.listmle_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      losses.pairwise_soft_zero_one_loss,
      losses.pointwise_sigmoid_loss,
      losses.pointwise_mse_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.poly1_softmax_loss,
      losses.unique_softmax_loss,
  ])
  def test_grad_does_not_return_nan_for_zero_labels(self, loss_fn):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 0.0, 0.0])

    grads = jax.grad(loss_fn)(scores, labels, reduce_fn=jnp.mean)

    np.testing.assert_array_equal(
        jnp.isnan(grads), jnp.zeros_like(jnp.isnan(grads))
    )

  @parameterized.parameters([
      losses.softmax_loss,
      losses.listmle_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      losses.pairwise_soft_zero_one_loss,
      losses.pointwise_sigmoid_loss,
      losses.pointwise_mse_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.poly1_softmax_loss,
      losses.unique_softmax_loss,
  ])
  def test_grad_does_not_return_nan_with_all_masked(self, loss_fn):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 1.0, 1.0])
    where = jnp.asarray([False, False, False, False])

    grads = jax.grad(loss_fn)(scores, labels, where=where, reduce_fn=jnp.mean)

    np.testing.assert_array_equal(
        jnp.isnan(grads), jnp.zeros_like(jnp.isnan(grads))
    )

  @parameterized.parameters([
      losses.softmax_loss,
      losses.listmle_loss,
      losses.pairwise_hinge_loss,
      losses.pairwise_logistic_loss,
      losses.lambda_loss,
      losses.pairwise_soft_zero_one_loss,
      losses.pointwise_sigmoid_loss,
      losses.pointwise_mse_loss,
      losses.pairwise_mse_loss,
      losses.pairwise_qr_loss,
      losses.poly1_softmax_loss,
      losses.unique_softmax_loss,
  ])
  def test_ignores_lists_containing_only_invalid_items(self, loss_fn):
    scores = jnp.asarray([[0.0, 3.0, 1.0, 2.0], [3.0, 1.0, 4.0, 2.0]])
    labels = jnp.asarray([[0.0, 0.0, 1.0, 1.0], [2.0, 0.0, 1.0, 0.0]])
    mask = jnp.asarray([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=jnp.bool_)

    output = loss_fn(scores, labels, where=mask)
    expected = loss_fn(scores[0, :], labels[0, :])

    np.testing.assert_allclose(output, expected)

  @parameterized.parameters(2, 4)
  def test_poly1_softmax_loss_with_masked_segmented_batch(self, batch_size):
    scores = jnp.zeros((batch_size, 4))
    labels = jnp.tile(jnp.asarray([1.0, 0.0, 1.0, 0.0]), (batch_size, 1))
    segments = jnp.tile(jnp.asarray([0, 0, 1, 1]), (batch_size, 1))
    where = jnp.ones_like(scores, dtype=jnp.bool_).at[0].set(False)

    loss, grads = jax.value_and_grad(losses.poly1_softmax_loss)(
        scores, labels, segments=segments, where=where, reduce_fn=jnp.sum
    )

    # Each unmasked segment has target probability 1/2 at equal scores.
    expected = 2 * (batch_size - 1) * (log(2.0) + 0.5)
    np.testing.assert_allclose(loss, expected, rtol=1e-6)
    np.testing.assert_allclose(grads[0], 0.0)
    np.testing.assert_allclose(grads[1:], 0.75 - 1.5 * labels[1:])

  def test_listmle_loss_with_topn(self):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0])
    labels = jnp.asarray([0.0, 0.0, 2.0, 1.0])

    # Sorted by labels descending: scores are [1.0, 2.0, 0.0, 3.0].
    # With topn=2, only the top-2 Plackett-Luce steps contribute.
    expected = -(
        log(exp(1.0) / (exp(1.0) + exp(2.0) + exp(0.0) + exp(3.0)))
        + log(exp(2.0) / (exp(2.0) + exp(0.0) + exp(3.0)))
    )
    loss = losses.listmle_loss(scores, labels, topn=2, reduce_fn=jnp.sum)
    np.testing.assert_allclose(loss, expected, rtol=1e-5)

  def test_listmle_loss_with_topn_and_segments(self):
    scores = jnp.asarray([0.0, 3.0, 1.0, 2.0, 4.0, 1.0])
    labels = jnp.asarray([0.0, 2.0, 1.0, 0.0, 2.0, 1.0])
    segments = jnp.asarray([0, 0, 0, 1, 1, 1])

    list_scores = jnp.asarray([[0.0, 3.0, 1.0], [2.0, 4.0, 1.0]])
    list_labels = jnp.asarray([[0.0, 2.0, 1.0], [0.0, 2.0, 1.0]])

    loss = losses.listmle_loss(scores, labels, segments=segments, topn=1)
    expected = losses.listmle_loss(list_scores, list_labels, topn=1)
    np.testing.assert_allclose(loss, expected, rtol=1e-5)

  def test_lambda_loss_stops_gradient_through_lambdaweight_fn(self):
    scores = jnp.asarray([1.0, 2.0, 0.5])
    labels = jnp.asarray([0.0, 2.0, 1.0])

    def score_dependent_lw(s, y, *, where=None, segments=None, weights=None):
      del y, where, segments, weights
      return jax.nn.sigmoid(s[:, None] - s[None, :]).reshape(-1)

    grads = jax.grad(
        lambda s: losses.lambda_loss(
            s, labels, lambdaweight_fn=score_dependent_lw, reduce_fn=jnp.sum
        )
    )(scores)
    fixed_weights = score_dependent_lw(scores, labels)
    expected_grads = jax.grad(
        lambda s: losses.lambda_loss(
            s,
            labels,
            lambdaweight_fn=lambda *args, **kwargs: fixed_weights,
            reduce_fn=jnp.sum,
        )
    )(scores)
    np.testing.assert_allclose(grads, expected_grads, rtol=1e-5)

  def test_lambda_loss_masked_inf_scores_produce_finite_grads(self):
    scores = jnp.asarray([0.3, 1.9, -jnp.inf, 1.2, -jnp.inf])
    labels = jnp.asarray([0.0, 1.0, 0.0, 2.0, 0.0])
    where = jnp.asarray([True, True, False, True, False])

    val, grads = jax.value_and_grad(
        lambda s: losses.lambda_loss(s, labels, where=where)
    )(scores)
    expected_val, expected_grads = jax.value_and_grad(
        lambda s: losses.lambda_loss(s, labels[where])
    )(scores[where])

    np.testing.assert_allclose(val, expected_val, rtol=1e-5)
    self.assertTrue(jnp.all(jnp.isfinite(grads)))
    np.testing.assert_allclose(grads[where], expected_grads, rtol=1e-5)
    np.testing.assert_allclose(grads[~where], 0.0)

  @parameterized.parameters(jnp.mean, jnp.sum, None)
  def test_lambda_loss_preserves_valid_nan_and_ignores_masked_nan(
      self, reduce_fn
  ):
    labels = jnp.asarray([0.0, 1.0, 2.0])
    where = jnp.asarray([True, True, False])

    # Valid NaN propagates even when lambdaweights are all zero.
    zero_lw = lambda s, y, **kwargs: jnp.zeros((s.shape[-1] ** 2,))
    nan_scores = jnp.asarray([jnp.nan, 1.0, 2.0])
    out = losses.lambda_loss(
        nan_scores,
        labels,
        where=where,
        lambdaweight_fn=zero_lw,
        reduce_fn=reduce_fn,
    )
    self.assertTrue(jnp.any(jnp.isnan(out)))

    # Masked NaN is ignored.
    masked_nan_scores = jnp.asarray([0.5, 1.0, jnp.nan])
    masked_out = losses.lambda_loss(
        masked_nan_scores, labels, where=where, reduce_fn=reduce_fn
    )
    self.assertTrue(jnp.all(jnp.isfinite(masked_out)))


def load_tests(loader, tests, ignore):
  del loader, ignore  # Unused.
  tests.addTests(
      doctest.DocTestSuite(losses, globs={"jax": jax, "jnp": jnp, "rax": rax})
  )
  return tests


if __name__ == "__main__":
  absltest.main()
