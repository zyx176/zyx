"""Event-level metrics for ordered binary NILM state sequences."""

from __future__ import annotations

import numpy as np


def extract_positive_events(states):
    """Return inclusive ``(start, end)`` intervals for positive state runs."""
    states = np.asarray(states, dtype=np.int64).reshape(-1)
    if not len(states):
        return []
    positive = states == 1
    changes = np.diff(np.r_[False, positive, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def interval_iou(first, second):
    start = max(first[0], second[0])
    end = min(first[1], second[1])
    intersection = max(0, end - start + 1)
    union = max(first[1], second[1]) - min(first[0], second[0]) + 1
    return float(intersection / union) if union > 0 else 0.0


def event_detection_counts(targets, predictions, iou_threshold=0.1):
    """One-to-one event matching by descending interval IoU."""
    if not 0.0 < float(iou_threshold) <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    predictions = np.asarray(predictions, dtype=np.int64).reshape(-1)
    if targets.shape != predictions.shape:
        raise ValueError("targets and predictions must have identical shape")
    true_events = extract_positive_events(targets)
    predicted_events = extract_positive_events(predictions)
    candidates = []
    for true_index, true_event in enumerate(true_events):
        for predicted_index, predicted_event in enumerate(predicted_events):
            iou = interval_iou(true_event, predicted_event)
            if iou >= float(iou_threshold):
                candidates.append((iou, true_index, predicted_index))
    matched_true, matched_predicted, matched_ious = set(), set(), []
    for iou, true_index, predicted_index in sorted(candidates, reverse=True):
        if true_index in matched_true or predicted_index in matched_predicted:
            continue
        matched_true.add(true_index)
        matched_predicted.add(predicted_index)
        matched_ious.append(float(iou))
    true_positive = len(matched_true)
    return {
        "true_events": len(true_events),
        "predicted_events": len(predicted_events),
        "true_positive_events": true_positive,
        "false_positive_events": len(predicted_events) - true_positive,
        "false_negative_events": len(true_events) - true_positive,
        "matched_iou_sum": float(sum(matched_ious)),
    }


def extract_positive_events_at_positions(states, positions, sample_stride):
    """Return physical positive intervals from regularly sampled NILM states.

    Unlike :func:`extract_positive_events`, this helper does not silently
    treat adjacent *rows* as adjacent time points.  Each sampled state is
    represented by a cell of width ``sample_stride`` centred at its raw sample
    position.  Positive cells are merged only when their centres are no more
    than one sampling interval apart.  Large gaps (for example, a missing
    signal segment) therefore cannot create an artificial single event.
    """
    states = np.asarray(states, dtype=np.int64).reshape(-1)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1)
    stride = float(sample_stride)
    if states.shape != positions.shape:
        raise ValueError("states and positions must have identical shape")
    if not np.isfinite(stride) or stride <= 0:
        raise ValueError("sample_stride must be positive")
    if not len(states):
        return []
    if not np.isfinite(positions).all() or np.any(np.diff(positions) < 0):
        raise ValueError("positions must be finite and nondecreasing")

    events, start, end = [], None, None
    previous_position = None
    half = stride / 2.0
    for state, position in zip(states, positions):
        positive = int(state) == 1
        contiguous = (
            previous_position is not None
            and position - previous_position <= stride * 1.5
        )
        if positive and (start is None or not contiguous):
            if start is not None:
                events.append((float(start), float(end)))
            start = position - half
        if positive:
            end = position + half
        elif start is not None:
            events.append((float(start), float(end)))
            start, end = None, None
        previous_position = position
    if start is not None:
        events.append((float(start), float(end)))
    return events


def interval_iou_continuous(first, second):
    """IoU of half-open physical intervals ``[start, end]``."""
    start = max(float(first[0]), float(second[0]))
    end = min(float(first[1]), float(second[1]))
    intersection = max(0.0, end - start)
    union = max(float(first[1]), float(second[1])) - min(
        float(first[0]), float(second[0])
    )
    return float(intersection / union) if union > 0 else 0.0


def event_detection_counts_at_positions(targets, predictions, positions,
                                        sample_stride, iou_threshold=0.1):
    """One-to-one event matching on physical sample positions.

    This is intended for dense post-hoc evaluation of frozen checkpoints.  It
    leaves the legacy index-grid metric unchanged while making the temporal
    sampling assumption explicit in the audit protocol.
    """
    if not 0.0 < float(iou_threshold) <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    predictions = np.asarray(predictions, dtype=np.int64).reshape(-1)
    if targets.shape != predictions.shape:
        raise ValueError("targets and predictions must have identical shape")
    true_events = extract_positive_events_at_positions(
        targets, positions, sample_stride
    )
    predicted_events = extract_positive_events_at_positions(
        predictions, positions, sample_stride
    )
    # Both event lists are ordered and internally disjoint.  Enumerating all
    # pairs is quadratic and becomes impractical for long saved prediction
    # streams.  Only temporally overlapping intervals can have non-zero IoU,
    # so a moving start index enumerates exactly the same candidate set.
    candidates, first_possible = [], 0
    for true_index, true_event in enumerate(true_events):
        while (first_possible < len(predicted_events)
               and predicted_events[first_possible][1] <= true_event[0]):
            first_possible += 1
        predicted_index = first_possible
        while (predicted_index < len(predicted_events)
               and predicted_events[predicted_index][0] < true_event[1]):
            predicted_event = predicted_events[predicted_index]
            iou = interval_iou_continuous(true_event, predicted_event)
            if iou >= float(iou_threshold):
                candidates.append((iou, true_index, predicted_index))
            predicted_index += 1
    matched_true, matched_predicted, matched_ious = set(), set(), []
    for iou, true_index, predicted_index in sorted(candidates, reverse=True):
        if true_index in matched_true or predicted_index in matched_predicted:
            continue
        matched_true.add(true_index)
        matched_predicted.add(predicted_index)
        matched_ious.append(float(iou))
    true_positive = len(matched_true)
    return {
        "true_events": len(true_events),
        "predicted_events": len(predicted_events),
        "true_positive_events": true_positive,
        "false_positive_events": len(predicted_events) - true_positive,
        "false_negative_events": len(true_events) - true_positive,
        "matched_iou_sum": float(sum(matched_ious)),
    }


def event_metrics_from_counts(counts):
    tp = int(counts.get("true_positive_events", 0))
    fp = int(counts.get("false_positive_events", 0))
    fn = int(counts.get("false_negative_events", 0))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    matches = tp
    return {
        **counts,
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "mean_matched_iou": (
            float(counts.get("matched_iou_sum", 0.0)) / matches
            if matches else float("nan")
        ),
    }


def event_detection_metrics(targets, predictions, iou_threshold=0.1):
    return event_metrics_from_counts(event_detection_counts(
        targets, predictions, iou_threshold=iou_threshold
    ))


def temporal_run_length_decode(predictions, positions, sample_stride,
                               min_on_cells=1, max_off_gap_cells=0):
    """Apply a deterministic, gap-aware binary event decoder.

    The decoder only bridges short *internal* off gaps and removes short on
    runs.  It never joins discontinuous calendar segments.  Parameters are
    intentionally expressed in sampled cells so they can be selected on a
    calibration month and then applied unchanged to a test month.
    """
    values = np.asarray(predictions, dtype=np.int64).reshape(-1).copy()
    positions = np.asarray(positions, dtype=np.float64).reshape(-1)
    if values.shape != positions.shape:
        raise ValueError("predictions and positions must have identical shape")
    if int(min_on_cells) < 1 or int(max_off_gap_cells) < 0:
        raise ValueError("invalid temporal decoder parameters")
    if not len(values):
        return values
    boundaries = np.r_[0, np.flatnonzero(
        np.diff(positions) > float(sample_stride) * 1.5
    ) + 1, len(values)]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        segment = values[left:right]
        # Fill short gaps only when bounded by positive states.
        index = 0
        while index < len(segment):
            if segment[index] != 0:
                index += 1
                continue
            stop = index
            while stop < len(segment) and segment[stop] == 0:
                stop += 1
            if (index > 0 and stop < len(segment)
                    and stop - index <= int(max_off_gap_cells)):
                segment[index:stop] = 1
            index = stop
        # Remove isolated or short positive runs after gap filling.
        index = 0
        while index < len(segment):
            if segment[index] != 1:
                index += 1
                continue
            stop = index
            while stop < len(segment) and segment[stop] == 1:
                stop += 1
            if stop - index < int(min_on_cells):
                segment[index:stop] = 0
            index = stop
        values[left:right] = segment
    return values


def hysteresis_decode(scores, positions, sample_stride, on_threshold,
                      off_threshold):
    """Convert scores to gap-aware states with separate on/off thresholds.

    A state can switch on only at ``on_threshold`` and switch off only below
    ``off_threshold``.  Values between them retain the previous state.  The
    state is reset at every temporal gap, so no event can be carried through a
    missing month or an unobserved stretch.  This is distinct from a
    run-length smoother: it uses model confidence, not a selected minimum
    duration, to suppress threshold chatter.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1)
    if scores.shape != positions.shape:
        raise ValueError("scores and positions must have identical shape")
    if not len(scores):
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(scores).all() or not np.isfinite(positions).all():
        raise ValueError("scores and positions must be finite")
    if np.any(np.diff(positions) < 0) or float(sample_stride) <= 0:
        raise ValueError("positions must be ordered and sample_stride positive")
    on_threshold, off_threshold = float(on_threshold), float(off_threshold)
    if not 0.0 <= off_threshold <= on_threshold <= 1.0:
        raise ValueError("require 0 <= off_threshold <= on_threshold <= 1")
    decoded = np.zeros(len(scores), dtype=np.int64)
    state = 0
    previous = None
    for index, (score, position) in enumerate(zip(scores, positions)):
        if previous is None or position - previous > float(sample_stride) * 1.5:
            state = 0
        if state == 0 and score >= on_threshold:
            state = 1
        elif state == 1 and score < off_threshold:
            state = 0
        decoded[index] = state
        previous = position
    return decoded


def select_hysteresis_decoder(targets, scores, positions, sample_stride,
                              base_threshold, iou_threshold=0.1):
    """Calibrate a small fixed hysteresis family on a calibration month only.

    The original single-threshold rule is included exactly as the ``0,0``
    candidate.  The eight alternatives are a pre-specified `±0.05/±0.10`
    band around the already selected macro-F1 threshold, not a test-set grid
    search.  Ties prefer less hysteresis and values closer to the base rule.
    """
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1)
    if not (targets.shape == scores.shape == positions.shape):
        raise ValueError("targets, scores and positions must have identical shape")
    offsets = (0.0, 0.05, 0.10)
    candidates = []
    for on_offset in offsets:
        for off_offset in offsets:
            on = min(1.0, float(base_threshold) + on_offset)
            off = max(0.0, float(base_threshold) - off_offset)
            decoded = hysteresis_decode(scores, positions, sample_stride, on, off)
            metrics = event_metrics_from_counts(event_detection_counts_at_positions(
                targets, decoded, positions, sample_stride, iou_threshold
            ))
            candidates.append((metrics["event_f1"], on_offset + off_offset,
                               on_offset, off_offset, on, off, decoded))
    best = max(candidates, key=lambda item: (
        item[0], -item[1], -abs(item[4] - float(base_threshold)),
        -abs(item[5] - float(base_threshold)),
    ))
    return {
        "on_threshold": float(best[4]), "off_threshold": float(best[5]),
        "on_offset": float(best[2]), "off_offset": float(best[3]),
        "min_on_cells": 1, "max_off_gap_cells": 0,
        "calibration_event_f1": float(best[0]), "decoded": best[6],
    }


def select_event_decoder(targets, scores, positions, sample_stride,
                         threshold, iou_threshold=0.1):
    """Choose a small run-length decoder family using calibration events only."""
    base = (np.asarray(scores, dtype=np.float64) >= float(threshold)).astype(int)
    candidates = [(min_on, gap) for min_on in (1, 2, 3) for gap in (0, 1, 2)]
    records = []
    for min_on, gap in candidates:
        decoded = temporal_run_length_decode(
            base, positions, sample_stride, min_on, gap
        )
        metrics = event_metrics_from_counts(event_detection_counts_at_positions(
            targets, decoded, positions, sample_stride, iou_threshold
        ))
        records.append((metrics["event_f1"], min_on, gap, decoded))
    # Deterministic tie-break: prefer the least intervention.
    best = max(records, key=lambda item: (
        item[0], -(item[1] - 1 + item[2]), -item[1], -item[2]
    ))
    return {
        "min_on_cells": int(best[1]), "max_off_gap_cells": int(best[2]),
        "calibration_event_f1": float(best[0]), "predictions": best[3],
    }
