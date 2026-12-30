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

"""Implementations of common ranking losses in JAX.

A ranking loss is a differentiable function that expresses the cost of a ranking
induced by item scores compared to a ranking induced from relevance labels. Rax
provides a number of ranking losses as JAX functions that are implemented
according to the :class:`~rax.types.LossFn` interface.

Loss functions are designed to operate on the last dimension of its inputs. The
leading dimensions are considered batch dimensions. To compute per-list losses,
for example to apply per-list weighting or for distributed computing of losses
across devices, please use standard JAX transformations such as :func:`jax.vmap`
or :func:`jax.pmap`.

Standalone usage:

>>> scores = jnp.array([2., 1., 3.])
>>> labels = jnp.array([1., 0., 0.])
>>> loss = rax.softmax_loss(scores, labels)
>>> print(f"{loss:.5f}")
1.40761

Usage with a batch of data and a mask to indicate valid items.

>>> scores = jnp.array([[2., 1., 0.], [1., 0.5, 1.5]])
>>> labels = jnp.array([[1., 0., 0.], [0., 0., 1.]])
>>> where = jnp.array([[True, True, False], [True, True, True]])
>>> loss = rax.pairwise_hinge_loss(
...     scores, labels, where=where, reduce_fn=jnp.mean
... )
>>> print(f"{loss:.5f}")
0.16667

To compute gradients of each loss function, please use standard JAX
transformations such as :func:`jax.grad` or :func:`jax.value_and_grad`:

>>> scores = jnp.asarray([[0., 1., 3.], [1., 2., 0.]])
>>> labels = jnp.asarray([[0., 0., 1.], [1., 0., 0.]])
>>> grads = jax.grad(rax.softmax_loss)(scores, labels, reduce_fn=jnp.mean)
>>> for row in grads:
...   print("[" + ", ".join(f"{grad:.5f}" for grad in row) + "]")
[0.02101, 0.05710, -0.07810]
[-0.37764, 0.33262, 0.04502]
"""

import functools
import operator
from typing import Callable, Optional

import jax
import jax.numpy as jnp
from rax._src import lambdaweights
from rax._src import metrics
from rax._src import segment_utils
from rax._src import types
from rax._src import utils

Array = types.Array
LambdaweightFn = types.LambdaweightFn
ReduceFn = types.ReduceFn


def softmax_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    label_fn: Callable[..., Array] = lambda a, where: a,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Softmax loss.

  Definition:

  .. math::
      \ell(s, y) = -\sum_i y_i \log \frac{\exp(s_i)}{\sum_j \exp(s_j)}

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    label_fn: A label function that maps labels to probabilities. Default keeps
      labels as-is. See :func:`rax.utils.normalize_probabilities` for example.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The softmax loss.
  """
  # Applies mask so that masked elements do not count towards the loss.
  if where is not None:
    labels = jnp.where(where, labels, jnp.zeros_like(labels))
    scores = jnp.where(where, scores, -jnp.ones_like(scores) * jnp.inf)

  # Apply weights to labels.
  if weights is not None:
    labels *= weights

  # Scales labels and scores to match the cross entropy loss.
  labels_probabilities = label_fn(labels, where=where)
  if segments is None:
    scores_log_softmax = jax.nn.log_softmax(scores, axis=-1)
  else:
    scores_log_softmax = segment_utils.segment_log_softmax(scores, segments)

  # Computes per-element cross entropy.
  softmax_cross_entropy = labels_probabilities * scores_log_softmax

  # Reduces softmax cross-entropy loss.
  if segments is None:
    loss = -jnp.sum(softmax_cross_entropy, axis=-1, where=where)
  else:
    loss = -segment_utils.segment_sum(
        softmax_cross_entropy, segments, where=where
    )

  # In the segmented case, values retain their list dimension. This constructs
  # a mask so that only the first item per segment is used in reduce_fn.
  if segments is not None:
    where = segment_utils.first_item_segment_mask(segments, where=where)

  # Setup mask to ignore lists with only invalid items in reduce_fn.
  elif where is not None:
    where = jnp.any(where, axis=-1)

  return utils.safe_reduce(loss, where=where, reduce_fn=reduce_fn)


def poly1_softmax_loss(
    scores: Array,
    labels: Array,
    *,
    epsilon: float = 1.0,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Poly1 softmax loss.

  Definition :cite:p:`leng2022polyloss`:

  .. math::
      \ell(s, y) = \op{softmax}(s, y) + \epsilon * (1 - \op{pt})

  where :math:`\op{softmax}` is the standard softmax loss as implemented in
  :func:`~rax.softmax_loss` and :math:`\op{pt}` is the target softmax
  probability defined as:

  .. math::
      \op{pt} = \sum_i \frac{y_i}{\sum_j y_j} \frac{\exp(s_i)}{\sum_j \exp(s_j)}

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    epsilon: A float hyperparameter indicating the weight of the leading
      polynomial coefficient in the poly loss.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The poly1 softmax loss.
  """
  # Compute softmax cross-entropy loss without batch reduction.
  ce = softmax_loss(
      scores,
      labels,
      where=where,
      segments=segments,
      weights=weights,
      reduce_fn=None,
  )

  # Applies mask so that masked elements do not count towards the loss.
  if where is not None:
    labels = jnp.where(where, labels, jnp.zeros_like(labels))
    scores = jnp.where(where, scores, -jnp.ones_like(scores) * jnp.inf)

  # Apply weights to labels.
  if weights is not None:
    labels *= weights

  # Compute target probabilities.
  if segments is None:
    scores_softmax = jax.nn.softmax(scores)
    labels_normalized = utils.normalize_probabilities(labels, where=where)
    pt = jnp.sum(labels_normalized * scores_softmax, where=where, axis=-1)
  else:
    scores_softmax = segment_utils.segment_softmax(scores, segments)
    labels_normalized = utils.normalize_probabilities(
        labels, segments=segments, where=where
    )
    pt = segment_utils.segment_sum(
        labels_normalized * scores_softmax, segments, where=where
    )

  # For lists where all items are masked, this sets pt to 1 so that the term
  # (1 - pt) is set to 0 for the loss computation.
  if where is not None:
    all_masked = jnp.all(
        jnp.logical_not(where), axis=-1, keepdims=segments is not None
    )
    pt = jnp.where(all_masked, 1.0, pt)

  # In the segmented case, values retain their list dimension. This constructs
  # a mask so that only the first item per segment is used in reduce_fn.
  if segments is not None:
    where = segment_utils.first_item_segment_mask(segments, where=where)

  # Setup mask to ignore lists with only invalid items in reduce_fn.
  elif where is not None:
    where = jnp.any(where, axis=-1)

  # Compute and return the poly1 loss.
  loss = ce + epsilon * (1.0 - pt)
  return utils.safe_reduce(loss, where=where, reduce_fn=reduce_fn)


def unique_softmax_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    gain_fn: Optional[Callable[[Array], Array]] = metrics.default_gain_fn,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Unique softmax loss.

  Definition :cite:p:`zhu2020listwise`:

  .. math::
      \ell(s, y) = -\sum_i \op{gain}(y_i) \log
                   \frac{\exp(s_i)}{\exp(s_i) + \sum_{j : y_j < y_i} \exp(s_j)}

  where :math:`\op{gain}(y_i)` is a user-specified gain function
  applied to label :math:`y_i` to boost items with higher relevance.

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    gain_fn: An optional function that maps relevance labels to gain values. If
      provided, the per-item losses are multiplied by ``gain_fn(label)`` to
      boost the importance of relevant items.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The unique softmax loss.
  """
  # Construct pairwise matrices for scores and labels. The labels matrix will
  # indicate, for each item, which other items have a smaller label.
  labels_lt = jnp.expand_dims(labels, -2) < jnp.expand_dims(labels, -1)
  scores_repeated = jnp.repeat(
      jnp.expand_dims(scores, -2), scores.shape[-1], axis=-2
  )
  if segments is not None:
    labels_lt = labels_lt & segment_utils.same_segment_mask(segments)

  # Build an identity mask to select items during softmax computation.
  identity_mask = jnp.identity(scores.shape[-1], dtype=jnp.bool_)

  # Apply mask to ignore invalid items.
  if where is not None:
    labels_lt &= jnp.expand_dims(where, -2)
    identity_mask &= jnp.expand_dims(where, -2)

  # Compute log-softmax for each of the items' unique softmax distribution. This
  # effectively computes the log_softmax for each item using only itself and
  # items with a smaller relevance label in the denominator. The computed
  # log_softmax distribution is reduced by selecting its diagonal elements.
  log_softmax = jax.nn.log_softmax(
      scores_repeated,
      axis=-1,
      where=identity_mask | labels_lt,
  )
  log_softmax = jnp.diagonal(log_softmax, axis1=-2, axis2=-1)

  # Apply per-item weights.
  if weights is not None:
    log_softmax *= weights

  # Apply per-item `gain_fn` boost.
  if gain_fn is not None:
    log_softmax *= gain_fn(labels)

  # Compute per-list loss and return a reduced loss.
  if segments is None:
    loss = -jnp.sum(log_softmax, axis=-1, where=where)
  else:
    loss = -segment_utils.segment_sum(log_softmax, segments, where=where)

  # In the segmented case, values retain their list dimension. This constructs
  # a mask so that only the first item per segment is used in reduce_fn.
  if segments is not None:
    where = segment_utils.first_item_segment_mask(segments, where=where)

  # Setup mask to ignore lists with only invalid items in reduce_fn.
  elif where is not None:
    where = jnp.any(where, axis=-1)

  return utils.safe_reduce(loss, where=where, reduce_fn=reduce_fn)


def listmle_loss(
    scores: Array,
    labels: Array,
    *,
    key: Optional[Array] = None,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    topn: Optional[int] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""ListMLE Loss.

  .. note::

    This loss performs sorting using the given labels. If the labels contain
    multiple identical values, you should provide a :func:`~jax.random.PRNGKey`
    to the ``key`` argument to make sure ties are broken randomly during the
    segments: Optional[Array] = None,
    sorting operation.

  Definition :cite:p:`xia2008listwise`:

  .. math::
      \ell(s, y) = -\sum_i \log
                   \frac{\exp(s_i)}
                   {\sum_j \II{\op{rank}(y_j) \ge \op{rank}(y_i)} \exp(s_j)}

  where :math:`\op{rank}(y_i)` indicates the rank of item :math:`i`
  after sorting all labels :math:`y`.

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    key: An optional :func:`~jax.random.PRNGKey` to perform random tie-breaking.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    topn: An optional integer cutoff. If provided, only the top ``topn`` ranked
      items in the ground-truth permutation contribute Plackett-Luce log-loss
      terms while all valid items remain in the suffix partition denominator.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The listmle loss.
  """
  # Sort scores and mask by labels.
  if where is None:
    where = jnp.ones_like(scores, dtype=jnp.bool_)

  scores_sorted, where_sorted = utils.sort_by(
      labels, [scores, where], segments=segments, where=where, key=key
  )

  if topn is not None:
    if segments is None:
      topn_mask = (jnp.arange(scores.shape[-1]) + 1) <= topn
    else:
      topn_mask = (segment_utils.in_segment_indices(segments) + 1) <= topn
    loss_where = where_sorted & topn_mask
  else:
    loss_where = where_sorted

  # Compute cumulative logsumexp and loss.
  if segments is None:
    lse = utils.logcumsumexp(
        scores_sorted, axis=-1, where=where_sorted, reverse=True
    )
    loss = -jnp.sum(scores_sorted - lse, axis=-1, where=loss_where)
  else:
    lse = segment_utils.segment_logcumsumexp(
        scores_sorted, segments, axis=-1, where=where_sorted, reverse=True
    )
    loss = -segment_utils.segment_sum(
        scores_sorted - lse, segments, where=loss_where
    )

  # In the segmented case, values retain their list dimension. This constructs
  # a mask so that only the first item per segment is used in reduce_fn.
  if segments is not None:
    where = segment_utils.first_item_segment_mask(segments, where=where)

  # Setup mask to ignore lists with only invalid items in reduce_fn.
  elif where is not None:
    where = jnp.any(where, axis=-1)

  return utils.safe_reduce(loss, where=where, reduce_fn=reduce_fn)


def pairwise_loss(
    scores: Array,
    labels: Array,
    *,
    pair_loss_fn: Callable[[Array, Array], tuple[Array, Array]],
    lambdaweight_fn: Optional[LambdaweightFn] = None,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Generic pairwise loss.

  The ``pair_loss_fn`` takes ``(scores_diff, labels_diff)`` and returns the loss
  for each pair and also the valid pairs considered in the loss.

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    pair_loss_fn: A function that outputs ``(pair_losses, valid_pairs)`` given
      ``(scores_diff, labels_diff)``.
    lambdaweight_fn: An optional function that outputs lambdaweights.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The pairwise loss.
  """
  # Expand scores and labels into pairwise versions.
  scores_diff = utils.compute_pairs(scores, operator.sub)
  labels_diff = utils.compute_pairs(labels, operator.sub)

  # Compute losses and validity of all pairs.
  pair_losses, valid_pairs = pair_loss_fn(scores_diff, labels_diff)

  # Apply mask to valid pairs.
  if where is not None:
    valid_pairs &= utils.compute_pairs(where, operator.and_)

  # Apply segments to valid pairs.
  if segments is not None:
    valid_pairs &= utils.compute_pairs(segments, operator.eq)

  # Apply weights to losses.
  if weights is not None:
    pair_losses *= utils.compute_pairs(weights, lambda x, y: x)

  # Apply lambda weights to losses.
  if lambdaweight_fn is not None:
    pair_losses *= lambdaweight_fn(
        scores, labels, where=where, segments=segments, weights=weights
    )

  return utils.safe_reduce(pair_losses, where=valid_pairs, reduce_fn=reduce_fn)


def pairwise_hinge_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    lambdaweight_fn: Optional[LambdaweightFn] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Pairwise hinge loss.

  Definition:

  .. math::
      \ell(s, y) = \sum_i \sum_j \II{y_i > y_j} \max(0, 1 - (s_i - s_j))

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    lambdaweight_fn: An optional function that outputs lambdaweights.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The pairwise hinge loss.
  """

  def _hinge_loss(
      scores_diff: Array, labels_diff: Array
  ) -> tuple[Array, Array]:
    return jax.nn.relu(1.0 - scores_diff), labels_diff > 0

  return pairwise_loss(
      scores,
      labels,
      pair_loss_fn=_hinge_loss,
      segments=segments,
      where=where,
      weights=weights,
      lambdaweight_fn=lambdaweight_fn,
      reduce_fn=reduce_fn,
  )


def _logistic_pair_loss(
    scores_diff: Array, labels_diff: Array
) -> tuple[Array, Array]:
  """Computes pairwise logistic losses and valid-pair mask."""
  return (
      jax.nn.relu(-scores_diff) + jnp.log1p(jnp.exp(-jnp.abs(scores_diff))),
      labels_diff > 0,
  )


def pairwise_logistic_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    lambdaweight_fn: Optional[LambdaweightFn] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Pairwise logistic loss.

  Definition :cite:p:`burges2005learning`:

  .. math::
      \ell(s, y) = \sum_i \sum_j \II{y_i > y_j} \log(1 + \exp(-(s_i - s_j)))

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    lambdaweight_fn: An optional function that outputs lambdaweights.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The pairwise logistic loss.
  """
  return pairwise_loss(
      scores,
      labels,
      pair_loss_fn=_logistic_pair_loss,
      where=where,
      segments=segments,
      weights=weights,
      lambdaweight_fn=lambdaweight_fn,
      reduce_fn=reduce_fn,
  )


_DEFAULT_LAMBDAWEIGHT_FN: LambdaweightFn = functools.partial(
    lambdaweights.dcg2_lambdaweight,
    normalize=True,
    scale_by_list_size=False,
)


def lambda_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    lambdaweight_fn: LambdaweightFn = _DEFAULT_LAMBDAWEIGHT_FN,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""LambdaLoss with weight-normalized scalar reduction.

  Simplifies LambdaLoss :cite:p:`wang2018lambdaloss` usage by combining
  pairwise logistic loss with stop-gradient lambdaweights (normalized DCG2
  without list-size scaling by default) and applying weight-normalized
  reduction:

  - When ``reduce_fn`` is :func:`jax.numpy.mean`, returns the weight-normalized
    scalar ``sum(w_ij * loss_ij) / sum(w_ij)`` over valid pairs (or ``0.0`` if
    total weight is zero), making the loss scale invariant to padding length and
    segment packing.
  - When ``reduce_fn`` is :func:`jax.numpy.sum`, returns ``sum(w_ij * loss_ij)``
    over valid pairs.
  - When ``reduce_fn`` is ``None``, returns the unreduced weighted pair losses
    of shape ``[..., list_size * list_size]`` with invalid pairs set to ``0.0``.

  Custom lambdaweight configurations can be composed with
  :func:`functools.partial`, for example::

    rax.lambda_loss(
        scores,
        labels,
        lambdaweight_fn=functools.partial(
            rax.dcg2_lambdaweight,
            normalize=True,
            scale_by_list_size=False,
            topn=10,
        ),
    )

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    lambdaweight_fn: A function that outputs lambdaweights. Defaults to
      :func:`~rax.dcg2_lambdaweight` with ``normalize=True`` and
      ``scale_by_list_size=False``.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.mean` (weight-normalized mean), :func:`jax.numpy.sum`, or
      ``None`` for unreduced weighted pair losses.

  Returns:
    The weighted scalar loss when ``reduce_fn`` is specified, or unreduced
    weighted pair losses of shape ``[..., list_size * list_size]`` when
    ``reduce_fn`` is ``None``.
  """
  # Zero out masked scores before pairing so that padded `-inf` scores do not
  # produce `inf - inf = NaN` pair differences (and NaN gradients).
  safe_scores = scores if where is None else jnp.where(where, scores, 0.0)
  scores_diff = utils.compute_pairs(safe_scores, operator.sub)
  labels_diff = utils.compute_pairs(labels, operator.sub)
  pair_losses, valid_pairs = _logistic_pair_loss(scores_diff, labels_diff)

  if where is not None:
    valid_pairs &= utils.compute_pairs(where, operator.and_)

  if segments is not None:
    valid_pairs &= utils.compute_pairs(segments, operator.eq)

  pair_weights = jax.lax.stop_gradient(
      lambdaweight_fn(
          safe_scores, labels, where=where, segments=segments, weights=None
      )
  )

  if weights is not None:
    pair_weights = pair_weights * utils.compute_pairs(weights, lambda x, y: x)

  effective_weights = jnp.where(valid_pairs, pair_weights, 0.0)
  active_pairs = valid_pairs & (
      (effective_weights != 0.0) | jnp.isnan(pair_losses)
  )
  weighted_pair_losses = (
      jnp.where(active_pairs, pair_losses, 0.0) * effective_weights
  )

  effective_reduce_fn = reduce_fn
  if reduce_fn is jnp.mean:

    def _weighted_mean(values: Array, where: Optional[Array] = None) -> Array:
      weighted_sum = jnp.sum(values, where=where)
      total_weight = jnp.sum(effective_weights, where=where)
      safe_total_weight = jnp.where(total_weight != 0.0, total_weight, 1.0)
      output = jnp.where(
          total_weight != 0.0, weighted_sum / safe_total_weight, 0.0
      )
      is_valid = jnp.logical_not(jnp.isnan(weighted_sum)) & jnp.logical_not(
          jnp.isnan(total_weight)
      )
      return jnp.where(is_valid, output, jnp.nan)

    effective_reduce_fn = _weighted_mean

  return utils.safe_reduce(
      weighted_pair_losses, where=valid_pairs, reduce_fn=effective_reduce_fn
  )


def pairwise_soft_zero_one_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    lambdaweight_fn: Optional[LambdaweightFn] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Pairwise soft zero-one loss.

  Definition:

  .. math::
      \ell(s, y) = \sum_i \sum_j \II{y_i > y_j} \op{sigmoid}(-(s_i - s_j))

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    lambdaweight_fn: An optional function that outputs lambdaweights.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The pairwise soft zero-one loss value.
  """

  def _soft_zero_one_loss(
      scores_diff: Array, labels_diff: Array
  ) -> tuple[Array, Array]:
    return (
        jnp.where(
            scores_diff > 0,
            1.0 - jax.nn.sigmoid(scores_diff),
            jax.nn.sigmoid(-scores_diff),
        ),
        labels_diff > 0,
    )

  return pairwise_loss(
      scores,
      labels,
      pair_loss_fn=_soft_zero_one_loss,
      where=where,
      segments=segments,
      weights=weights,
      lambdaweight_fn=lambdaweight_fn,
      reduce_fn=reduce_fn,
  )


def pointwise_sigmoid_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Sigmoid cross entropy loss.

  .. note::

    This loss clips label values so that ``0 <= label <= 1``.

  Definition:

  .. math::
      \ell(s, y) = \sum_i y_i * -\log(\op{sigmoid}(s_i)) +
                          (1 - y_i) * -\log(1 - \op{sigmoid}(s_i))

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional [..., list_size]-Array, indicating which items are valid
      for computing the loss. Items for which this is False will be ignored when
      computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The sigmoid cross entropy loss.
  """
  # Segments can be ignored by pointwise losses, but we wish to keep the kwarg
  # in the function signature to make sure `rax.segment_t12n` can call into the
  # implementation directly without overhead.
  del segments  # Unused by pointwise losses.

  # Clips labels to be in [0, 1].
  labels = jnp.clip(labels, 0.0, 1.0)

  # A numerically stable version of sigmoid cross entropy.
  loss = (
      jax.nn.relu(scores)
      - scores * labels
      + jnp.log(1.0 + jnp.exp(-jnp.abs(scores)))
  )

  if weights is not None:
    loss *= weights

  return utils.safe_reduce(loss, where=where, reduce_fn=reduce_fn)


def pointwise_mse_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Mean squared error loss.

  Definition:

  .. math::
      \ell(s, y) = \sum_i (y_i - s_i)^2

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The mean squared error loss.
  """
  # Segments can be ignored by pointwise losses, but we wish to keep the kwarg
  # in the function signature to make sure `rax.segment_t12n` can call into the
  # implementation directly without overhead.
  del segments  # Unused by pointwise losses.

  loss = jnp.square(scores - labels)

  if weights is not None:
    loss *= weights

  return utils.safe_reduce(loss, where=where, reduce_fn=reduce_fn)


def pairwise_mse_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    lambdaweight_fn: Optional[LambdaweightFn] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Pairwise mean squared error loss.

  Definition:

  .. math::
      \ell(s, y) = \sum_i \sum_j ((y_i - y_j) - (s_i - s_j))^2

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    lambdaweight_fn: An optional function that outputs lambdaweights.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The pairwise mean squared error loss.
  """

  def _mse_loss(scores_diff: Array, labels_diff: Array) -> tuple[Array, Array]:
    return (
        jnp.square(scores_diff - labels_diff),
        jnp.ones_like(labels_diff, dtype=jnp.bool_),  # MSE loss uses all pairs.
    )

  return pairwise_loss(
      scores,
      labels,
      pair_loss_fn=_mse_loss,
      where=where,
      segments=segments,
      weights=weights,
      lambdaweight_fn=lambdaweight_fn,
      reduce_fn=reduce_fn,
  )


def pairwise_qr_loss(
    scores: Array,
    labels: Array,
    *,
    where: Optional[Array] = None,
    segments: Optional[Array] = None,
    weights: Optional[Array] = None,
    tau: float = 0.5,
    squared: bool = False,
    lambdaweight_fn: Optional[LambdaweightFn] = None,
    reduce_fn: Optional[ReduceFn] = jnp.mean,
) -> Array:
  r"""Pairwise quantile regression loss.

  Definition:

  .. math::
    \ell(s, y) = \sum_i \sum_j \II{y_i > y_j} \op{loss}_{ij} \\
    \op{loss}_{ij} = \tau \max(0, (y_i - y_j) - (s_i - s_j)) +
                     (1-\tau) \max(0, (s_i - s_j) - (y_i - y_j))

  When ``squared`` is True, each hinge loss is squared. Please note that only
  the pairs that have different labels are considered. When ``tau`` = 0.5, this
  boils down to median regression or mse with some small difference on the tied
  labels.

  Args:
    scores: A ``[..., list_size]``-:class:`~jax.Array`, indicating the score of
      each item.
    labels: A ``[..., list_size]``-:class:`~jax.Array`, indicating the relevance
      label for each item.
    where: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      which items are valid for computing the loss. Items for which this is
      False will be ignored when computing the loss.
    segments: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      segments within each list. The loss will only be computed on items that
      share the same segment.
    weights: An optional ``[..., list_size]``-:class:`~jax.Array`, indicating
      the weight for each item.
    tau: A float in (0, 1.0] to define the quantile. When tau = 0.5, it becomes
      median regression.
    squared: If True, square each individual pairwise loss value.
    lambdaweight_fn: An optional function that outputs lambdaweights.
    reduce_fn: An optional function that reduces the loss values. Can be
      :func:`jax.numpy.sum` or :func:`jax.numpy.mean`. If ``None``, no reduction
      is performed.

  Returns:
    The pairwise quantile regression loss.
  """

  def _qr_loss(scores_diff: Array, labels_diff: Array) -> tuple[Array, Array]:
    loss_1 = jax.nn.relu(labels_diff - scores_diff)
    loss_2 = jax.nn.relu(scores_diff - labels_diff)
    if squared:
      loss_1, loss_2 = jnp.square(loss_1), jnp.square(loss_2)
    return tau * loss_1 + (1 - tau) * loss_2, labels_diff > 0

  if not (tau > 0.0 and tau <= 1.0):
    raise ValueError(
        f'tau should be in the range of (0.0, 1.0], but {tau} is given.'
    )

  return pairwise_loss(
      scores,
      labels,
      pair_loss_fn=_qr_loss,
      where=where,
      segments=segments,
      weights=weights,
      lambdaweight_fn=lambdaweight_fn,
      reduce_fn=reduce_fn,
  )
