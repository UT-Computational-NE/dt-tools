"""Wrap a trained prediction strategy as a component.

A trained model maps named input features to named output features.  A
``dt_tools`` component declares named ``requires`` and ``provides`` against a
shared context.  Those are the same shape, so a surrogate should drop into a
twin without per-model glue::

    from dt_tools.components.ml import PredictionComponent

    twin.add(PredictionComponent(trained_strategy))

The component then requires whatever the strategy was trained on and provides
whatever it predicts, and the resolver places it like any other component --
including inside a coupled group, where a surrogate can stand in for the
physics it was trained against.

A model can also give a *parameter*, such as a delayed neutron fraction or
a feedback coefficient, as a function of the state.
:class:`PredictionParameter` is one predicted feature as a
:class:`~dt_tools.components.parameters.Parameter`, so it can be used
wherever a parameter can::

    KineticsParameters(data, beta_eff=PredictionParameter(strategy, "beta_eff"),
                       generation_time=4.6e-5)

No dependency on ml_tools
-------------------------

This module does **not** import ``ml_tools`` when it is loaded, and
``dt_tools`` does not depend on it.  Two reasons, both measured:
``import ml_tools`` costs about 2.5 s and pulls in tensorflow, keras,
scikit-learn, lightgbm, matplotlib, pandas and scipy -- some 4,800 modules --
and every one of its submodules costs the same, because its package
``__init__`` imports eagerly.  Putting that behind ``import
dt_tools.components``, which is currently 55 ms, would hand tensorflow to
every model that only wanted a decay chain.

So this module is deliberately *not* re-exported from
:mod:`dt_tools.components`; it is imported by its full path, by someone who
has already decided to pay for it.

Reading a strategy's feature names needs no import at all -- they are plain
dicts and lists.  Only the prediction call needs ml_tools' container types,
so only that sits behind a seam (:func:`mltools_predict`), imported on first
use.  A caller with a different predictor supplies its own ``predict``, and
the tests use a stub, which is what lets the suite run without ml_tools
installed.

What is expected of a strategy
------------------------------

=====================================  ======================================
``strategy.input_features``            Iterable of input feature names.
``strategy.predicted_feature_names``   Ordered output feature names.
``strategy.isTrained``                 Bool.  Optional; checked when present.
=====================================  ======================================

and whatever :func:`mltools_predict` needs, which for ``ml_tools`` is
``strategy.predict(SeriesCollection) -> SeriesCollection``.

Requires numpy::

    pip install "reactor-dt-tools[physics]"
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from dt_tools.components.parameters import Parameter
from dt_tools.core.checkpoint import _Fixed
from dt_tools.core.component import Component

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = ["PredictionComponent", "PredictionParameter", "mltools_predict"]


def mltools_predict(
    strategy: Any, values: Mapping[str, Any]
) -> dict[str, Any]:
    """Predict once from named values, using ``ml_tools`` containers.

    ``ml_tools`` predicts over a ``SeriesCollection`` -- a batch of time
    series of states -- so a single point is a collection of one series of
    one state, read back at ``[0][0]``.

    Imported here rather than at module load, so that merely importing this
    module does not pull in tensorflow.

    Args:
        strategy: A trained ``ml_tools`` prediction strategy.
        values: Input feature name to value.

    Returns:
        Predicted feature name to value, in whatever form the strategy
        returns -- typically a 1-D array per feature.

    Raises:
        ImportError: If ``ml_tools`` is not installed.
    """
    try:
        from ml_tools import (  # pylint: disable=import-outside-toplevel
            SeriesCollection,
            State,
            StateSeries,
        )
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ImportError(
            "predicting with an ml_tools strategy requires ml_tools. Install "
            "it, or pass a `predict` callable of your own to "
            "PredictionComponent."
        ) from exc

    state = State({name: np.atleast_1d(value) for name, value in values.items()})
    predicted = strategy.predict(SeriesCollection([StateSeries([state])]))
    return {name: predicted[0][0][name] for name in strategy.predicted_feature_names}


def _feature_names(strategy: Any, attribute: str) -> tuple[str, ...]:
    """Read an ordered tuple of feature names off a strategy.

    Args:
        strategy: The strategy to inspect.
        attribute: ``input_features`` or ``predicted_feature_names``.

    Returns:
        The names, in declaration order.

    Raises:
        TypeError: If the attribute is missing or is not iterable, which
            means this object is not a prediction strategy.
        ValueError: If it is empty.
    """
    try:
        value = getattr(strategy, attribute)
    except AttributeError:
        raise TypeError(
            f"{type(strategy).__name__} has no {attribute!r}; a prediction "
            "strategy must declare its input and predicted features"
        ) from None
    # A bare string is iterable, so it would silently become one feature per
    # character. ml_tools accepts a bare str as a FeatureSpec when *setting*
    # features, which makes this a realistic thing to be handed.
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{type(strategy).__name__}.{attribute} is the single value "
            f"{value!r}; iterating it would split it into one feature per "
            f"character. Wrap it in a list: [{value!r}]"
        )
    try:
        names = tuple(str(name) for name in value)
    except TypeError:
        raise TypeError(
            f"{type(strategy).__name__}.{attribute} is not iterable, so its "
            "feature names cannot be read"
        ) from None
    if not names:
        raise ValueError(
            f"{type(strategy).__name__}.{attribute} is empty; a strategy with "
            "no features cannot be wired into a context"
        )
    return names


class PredictionComponent(Component):
    """A trained model, as a component.

    The strategy already declares what it needs and what it produces, so the
    component takes ``requires`` and ``provides`` straight from it.  There is
    nothing to restate and nothing to keep in step:

        >>> component = PredictionComponent(strategy)
        >>> component.requires == set(strategy.input_features)
        True
        >>> component.provides == set(strategy.predicted_feature_names)
        True

    Feature names are therefore context keys.  If a model was trained on
    columns whose names do not match the keys a twin uses, rename one or the
    other -- a component that renames keys is useful across the whole
    framework, and belongs there rather than as a special case here.

    Gathers its inputs from the context, predicts, and writes the results
    back.  A trained model is a deterministic function of its inputs, so it
    satisfies the repeatability contract that Gauss-Seidel iteration needs
    with nothing extra: there is no state to advance and therefore no
    ``finalize_step``.

    A model that predicted a *time derivative*, or that carried history
    between steps, would need one.  That is out of scope here; this wraps a
    stateless point predictor.

    A size-1 prediction is unwrapped to a float.  A strategy returns an array
    per feature even for a scalar quantity, and the rest of a twin expects a
    number -- a reactivity worth, not a one-element array.  Anything longer
    is passed through untouched.

    Args:
        strategy: A trained prediction strategy.
        name: Component name, which a model needs only to tell two
            predictors apart.
        predict: Called as ``predict(strategy, values) -> mapping``.
            Defaults to :func:`mltools_predict`.  This is the seam that
            keeps ``ml_tools`` out of the import path.

    Raises:
        TypeError: If *strategy* does not expose feature names.
        ValueError: If the strategy declares no features, or reports
            ``isTrained`` as False.
    """

    configuration_attrs = ("predict",)

    strategy = _Fixed("The trained prediction strategy.")

    def __init__(
        self,
        strategy: Any,
        *,
        name: str = "prediction",
        predict: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self._strategy = strategy
        self._name = str(name)
        self.predict = mltools_predict if predict is None else predict

        self.input_names = _feature_names(strategy, "input_features")
        self.output_names = _feature_names(strategy, "predicted_feature_names")

        # Checked rather than assumed: an untrained strategy fails deep in
        # the backend with nothing to say about which component it was.
        if getattr(strategy, "isTrained", True) is False:
            raise ValueError(
                f"{self._name}: {type(strategy).__name__} is not trained, so "
                "it cannot predict; train or load it first"
            )

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set[str]:
        """The strategy's input features."""
        return set(self.input_names)

    @property
    def provides(self) -> set[str]:
        """The strategy's predicted features."""
        return set(self.output_names)

    def execute(self, ctx: Any) -> None:
        """Gather inputs, predict, and write the outputs back.

        Repeatable by construction: the strategy is a pure function of the
        values handed to it, and nothing here is retained between calls.

        Raises:
            KeyError: If the strategy returns nothing for a feature it
                declared, which would otherwise leave a provided key unset
                and fail later somewhere unrelated.
        """
        values = {name: ctx[name] for name in self.input_names}
        predicted = self.predict(self.strategy, values)

        for name in self.output_names:
            if name not in predicted:
                raise KeyError(
                    f"{self._name}: the strategy declared {name!r} among its "
                    f"predicted features but returned {sorted(predicted)}"
                )
            self._write(ctx, name, predicted[name])

    def _write(self, ctx: Any, name: str, value: Any) -> None:
        """Publish one predicted value.

        The hook a subclass overrides when a prediction is not a number --
        :class:`~dt_tools.components.multigroup.xs_set.XsSetComponent`
        publishes a whole cross-section set through it.

        Args:
            ctx: The model state.
            name: The predicted feature.
            value: What the strategy returned for it.
        """
        ctx[name] = _as_scalar(value)

    def __repr__(self) -> str:
        """Return a string representation of the component."""
        return (
            f"PredictionComponent(name={self._name!r}, "
            f"strategy={type(self.strategy).__name__}, "
            f"requires={sorted(self.requires)!r}, "
            f"provides={sorted(self.provides)!r})"
        )


class PredictionParameter(Parameter):
    """One feature of a trained model's prediction, as a parameter.

    The parameter counterpart of :class:`PredictionComponent`.  The
    strategy's input features are :attr:`depends_on`, so a component given
    this parameter requires them, and the resolver checks they are produced.

    The strategy predicts again only when an input changes: its type,
    dtype, shape or bytes, so an array edited in place counts.  A component
    evaluates its parameters on every sweep of every step, and inputs such
    as rod positions or burnup change rarely.  An input numpy cannot make
    a plain array of, such as a ragged list or an object, is predicted
    every time.

    The strategy predicts again, too, once :attr:`predict` is reassigned to
    another object, or :attr:`feature` to another name.  A strategy changed
    in place, such as one retrained, is not seen: a strategy is fixed once
    given, so build a new parameter for a retrained one.

    A size-1 prediction is returned as a float.

    Args:
        strategy: A trained prediction strategy.
        feature: The predicted feature that is this parameter's value.
        predict: Called as ``predict(strategy, values) -> mapping``.
            Defaults to :func:`mltools_predict`.

    Raises:
        TypeError: If *strategy* does not expose feature names.
        ValueError: If the strategy does not predict *feature*, declares no
            features, or reports ``isTrained`` as False.
    """

    configuration_attrs = ("feature", "predict")

    strategy = _Fixed("The trained prediction strategy.")

    def __init__(
        self,
        strategy: Any,
        feature: str,
        *,
        predict: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self._strategy = strategy
        self.feature = str(feature)
        self.predict = mltools_predict if predict is None else predict
        self.input_names = _feature_names(strategy, "input_features")
        outputs = _feature_names(strategy, "predicted_feature_names")
        if self.feature not in outputs:
            raise ValueError(
                f"{type(strategy).__name__} predicts {list(outputs)}, not "
                f"{self.feature!r}"
            )
        if getattr(strategy, "isTrained", True) is False:
            raise ValueError(
                f"{type(strategy).__name__} is not trained, so it cannot "
                "predict; train or load it first"
            )
        # The predict, feature and inputs a prediction was made with, and
        # the prediction.
        self._last: (
            tuple[Callable, str, list[tuple[tuple, np.ndarray]], Any] | None
        ) = None

    @property
    def depends_on(self) -> frozenset[str]:
        """The strategy's input features."""
        return frozenset(self.input_names)

    def _evaluate(self, ctx: Mapping[str, Any]) -> Any:
        """Predict at *ctx*, or reuse the last prediction if nothing it read
        has changed.

        The last one is reused while :attr:`predict` is the very object it
        was made with, :attr:`feature` an equal name, and the inputs the
        same bits.

        Each evaluation hands back its own copy of the prediction, and the
        stored one is a copy too, so neither a caller nor a predictor that
        reuses its own array can change what a later evaluation returns.

        Raises:
            KeyError: If the strategy returns nothing for :attr:`feature`.
        """
        values = [ctx[name] for name in self.input_names]
        inputs = _inputs(values)
        if (
            inputs is not None
            and self._last is not None
            # By identity: a predictor that says it equals the stored one
            # may still predict differently.
            and self._last[0] is self.predict
            and self._last[1] == self.feature
            and _same(inputs, self._last[2])
        ):
            return _copy(self._last[3])
        predicted = self.predict(self.strategy, dict(zip(self.input_names, values)))
        if self.feature not in predicted:
            raise KeyError(
                f"{type(self.strategy).__name__} returned {sorted(predicted)}, "
                f"not {self.feature!r}"
            )
        value = _copy(_as_scalar(predicted[self.feature]))
        if inputs is not None:
            # The bits are copied now, so an input edited in place later
            # does not match them.
            stored = [(head, bits.copy()) for head, bits in inputs]
            self._last = (self.predict, self.feature, stored, _copy(value))
        return value

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"PredictionParameter({type(self.strategy).__name__}, "
            f"{self.feature!r}, depends_on={sorted(self.input_names)!r})"
        )


#: The unsigned integer type of each item size, to compare items by bits.
_UNSIGNED = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _inputs(values: Sequence[Any]) -> list[tuple[tuple, np.ndarray]] | None:
    """Each input's type, dtype and shape, and its bits.

    The predictor reads each input as given, so ``0`` and ``0.0``, a list and
    an array, and ``-0.0`` and ``0.0`` each count as different inputs.  The
    bits are a view where the item size allows, so checking a large input
    against the stored one costs no copy of it.

    None when an input has no plain array form, so it is predicted every
    time: numpy refuses it (a ragged list, or an object whose ``__array__``
    raises), or it is of object dtype.
    """
    inputs = []
    for value in values:
        # numpy calls the input's own __array__, which may raise anything,
        # and refuses to view an object array's pointers as integers.
        try:
            array = np.asarray(value)
            head = (type(value), array.dtype.str, array.shape)
            inputs.append((head, _bits(array)))
        except Exception:  # pylint: disable=broad-exception-caught
            return None
    return inputs


def _bits(array: np.ndarray) -> np.ndarray:
    """*array*'s items as unsigned integers of their size, a view if it can be.

    An item size with no unsigned type, such as a complex or a string's,
    is taken as bytes.
    """
    unsigned = _UNSIGNED.get(array.dtype.itemsize)
    if unsigned is None:
        return np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    return array.view(unsigned)


def _same(
    inputs: list[tuple[tuple, np.ndarray]],
    stored: list[tuple[tuple, np.ndarray]],
) -> bool:
    """Whether every input has the stored type, dtype, shape and bits."""
    return all(
        head == stored_head and np.array_equal(bits, stored_bits)
        for (head, bits), (stored_head, stored_bits) in zip(inputs, stored)
    )


def _copy(value: Any) -> Any:
    """A copy of a prediction no one else holds.

    A float is handed back as it is, since it cannot be edited, and an array
    of numbers by its own copy, which is cheaper than ``deepcopy``.  An
    array of objects is copied deeply, as anything else is, since its own
    copy would share the objects it holds.
    """
    if isinstance(value, float):
        return value
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return value.copy()
    return deepcopy(value)


def _as_scalar(value: Any) -> Any:
    """Unwrap a size-1 prediction to a float, passing anything longer through."""
    array = np.asarray(value)
    if array.size == 1:
        return float(array.reshape(-1)[0])
    return value
