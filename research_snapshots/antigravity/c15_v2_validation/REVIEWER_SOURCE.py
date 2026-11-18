import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ('00', '01', '10', '11')
NODE_NAMES = ('A', 'B', 'C')
RIDGE = 1e-8


def ridge(design, target):
    gram = design.T @ design
    gram += RIDGE * np.eye(design.shape[1])
    return np.linalg.solve(gram, design.T @ target)


def columns(*vectors):
    return np.column_stack((np.ones(len(vectors[0])), *vectors))


def mse(target, prediction):
    return float(np.mean((target - prediction) ** 2))


def r_squared(target, prediction):
    total = np.sum((target - np.mean(target)) ** 2)
    if total == 0:
        return None
    return float(1 - np.sum((target - prediction) ** 2) / total)


def xy_one(rows):
    return np.asarray([row[0] for row in rows], dtype=float), np.asarray(
        [row[1] for row in rows], dtype=float
    )


def train_phase_two(batches, starting_slopes, reuse, integration):
    representation = np.zeros((3, len(starting_slopes)))
    if reuse:
        representation[:] = starting_slopes
    heads = np.tile([0.0, 0.5], (3, 1))
    for _ in range(32):
        representation_updates = np.zeros_like(representation)
        head_updates = np.zeros_like(heads)
        for index, (x, y) in enumerate(batches):
            hidden = x @ representation[index]
            design = columns(hidden)
            residual = design @ heads[index] - y
            head_updates[index] = design.T @ residual / len(y)
            representation_updates[index] = x.T @ (residual * heads[index, 1]) / len(y)
        if integration:
            representation_updates[:] = np.mean(representation_updates, axis=0)
        representation -= 0.04 * representation_updates
        heads -= 0.04 * head_updates
    return representation, heads


def run_track_one(raw):
    initial_x, initial_y = xy_one(raw['phase1'])
    starting_slopes = ridge(columns(*initial_x.T), initial_y)[1:]
    batches = [xy_one(rows) for rows in raw['phase2']]
    validation = [xy_one(rows) for rows in raw['validation']]
    support_x, support_y = xy_one(raw['support'])
    query_x, query_y = xy_one(raw['query'])
    shuffle = np.asarray(raw['shuffle'], dtype=int)
    predictions = {}
    metrics = {}
    for arm in (*ARMS, 'fixed'):
        if arm == 'fixed':
            representation = np.zeros((3, len(starting_slopes)))
            representation[:, 0] = 1
            heads = np.stack([
                ridge(columns(x @ w), y) for (x, y), w in zip(batches, representation)
            ])
        else:
            reuse, integration = (int(flag) for flag in arm)
            representation, heads = train_phase_two(batches, starting_slopes, reuse, integration)

        support_hidden = support_x @ representation[0]
        transfer_head = ridge(columns(support_hidden, support_hidden ** 2), support_y)
        query_hidden = query_x @ representation[0]
        hidden_conditions = {
            'r4': query_hidden,
            'remove': np.zeros_like(query_hidden),
            'shuffle': query_hidden[shuffle],
        }
        outputs = {key: columns(h, h ** 2) @ transfer_head for key, h in hidden_conditions.items()}
        validation_outputs = [
            columns(x @ w) @ head
            for (x, _), w, head in zip(validation, representation, heads)
        ]
        predictions[arm] = {key: array.tolist() for key, array in outputs.items()}
        predictions[arm]['validation'] = [array.tolist() for array in validation_outputs]
        metrics[arm] = {key: r_squared(query_y, array) for key, array in outputs.items()}
        metrics[arm]['validation'] = [
            r_squared(y, array) for (_, y), array in zip(validation, validation_outputs)
        ]
    return predictions, metrics


def xy_two(rows):
    return np.asarray([row[1] for row in rows], dtype=float), np.asarray(
        [row[2] for row in rows], dtype=float
    )


def design_two(node, parent, x, labels):
    if node != 1:
        return columns(x[:, node], x[:, 3])
    if parent == -1:
        return columns(x[:, 1])
    return columns(x[:, 1], labels[:, parent])


def fit_node(node, parent, x, labels):
    return ridge(design_two(node, parent, x, labels), labels[:, node])


def detect_a_events(rows, coefficients):
    if not rows:
        return [], []
    x, labels = xy_two(rows)
    deviations = np.abs(design_two(0, -1, x, labels) @ coefficients - labels[:, 0])
    matches = [row for row, deviation in zip(rows, deviations) if deviation > 0.75]
    return matches, [float(deviation) for deviation in deviations]


def select_parent(raw, x, labels):
    validation_x, validation_y = xy_two(raw['graph_validation'])
    choices = []
    for candidate in (-1, 0, 2):
        coefficients = fit_node(1, candidate, x, labels)
        validation_design = design_two(1, candidate, validation_x, validation_y)
        loss = mse(validation_y[:, 1], validation_design @ coefficients)
        if candidate != -1:
            loss += 0.0001
        choices.append((loss, candidate, coefficients))
    _, parent, coefficients = min(choices, key=lambda choice: choice[0])
    return parent, coefficients


def predictions_two(coefficients, parent, query, c_query):
    x, labels = query
    c_x, c_labels = c_query
    result = {NODE_NAMES[node]: design_two(node, parent, x, labels) @ coefficients[node]
              for node in (0, 2)}
    result['B_direct'] = design_two(1, parent, x, labels) @ coefficients[1]
    if parent == -1:
        result['B'] = result['B_direct']
    else:
        result['B'] = columns(x[:, 1], result[NODE_NAMES[parent]]) @ coefficients[1]
    result['C'] = design_two(2, parent, c_x, c_labels) @ coefficients[2]
    return result


def run_track_two(raw):
    x, labels = xy_two(raw['pre'])
    parent, b_coefficients = select_parent(raw, x, labels)
    previous = [fit_node(0, parent, x, labels), b_coefficients, fit_node(2, parent, x, labels)]
    archive, archive_deviations = detect_a_events(raw['archive_candidates'], previous[0])
    events, current_deviations = detect_a_events(raw['current'][:1], previous[0])
    archive_ids = [row[0] for row in archive]
    event_ids = [row[0] for row in events]
    expected_archive_ids = [row[0] for row in raw['archive']]
    if archive_ids != expected_archive_ids or event_ids != raw['events']:
        raise ValueError(
            f'Detector mismatch: archive={archive_ids}, expected archive={expected_archive_ids}, '
            f'events={event_ids}, expected events={raw["events"]}'
        )
    detector = {
        'archive_ids': archive_ids,
        'event_ids': event_ids,
        'archive_candidate_deviations': archive_deviations,
        'current_first_deviation': current_deviations,
    }
    validation_x, validation_y = xy_two(raw['validation'])
    query, c_query = xy_two(raw['query']), xy_two(raw['c_query'])
    before = predictions_two(previous, parent, query, c_query)
    truth = {'A': query[1][:, 0], 'B': query[1][:, 1], 'B_direct': query[1][:, 1],
             'C': c_query[1][:, 2]}
    predictions = {}
    metrics = {}
    for arm in (*ARMS, 'retirement', 'purge'):
        selected, validated, approved, changed = [], [], [], []
        archived_replay = []
        validation_losses = []
        current = previous.copy()
        if events and arm != 'retirement':
            use_memory = arm in ('10', '11')
            old_size = 24
            if use_memory:
                archived_replay = archive[-8:]
                old_size = 16
            rows = raw['old'][-old_size:] + archived_replay + raw['current']
            update_x, update_y = xy_two(rows)
            if arm == 'purge':
                selected = [0, 1, 2]
            else:
                b_is_child = arm in ('01', '11') and parent == 0
                selected = [0, 1 if b_is_child else raw['priority'][0]]
            for node in selected:
                proposed = fit_node(node, parent, update_x, update_y)
                design = design_two(node, parent, validation_x, validation_y)
                old_loss = mse(validation_y[:, node], design @ previous[node])
                new_loss = mse(validation_y[:, node], design @ proposed)
                validated.append(node)
                validation_losses.append({'node': node, 'old_mse': old_loss, 'proposed_mse': new_loss})
                if arm != 'purge' and new_loss + 1e-12 >= old_loss:
                    continue
                approved.append(node)
                current[node] = proposed
                if not np.array_equal(proposed, previous[node]):
                    changed.append(node)

        after = predictions_two(current, parent, query, c_query)
        predictions[arm] = {
            'pre': {key: value.tolist() for key, value in before.items()},
            'post': {key: value.tolist() for key, value in after.items()},
            'selected': selected,
            'validated': validated,
            'changed': changed,
            'replay': [row[0] for row in archived_replay],
            'parent': parent,
            'c_retained': bool(np.array_equal(previous[2], current[2])),
        }
        metrics[arm] = {
            'pre': {key: r_squared(truth[key], value) for key, value in before.items()},
            'post': {key: r_squared(truth[key], value) for key, value in after.items()},
            'b_recall': int(1 in validated),
            'approved': approved,
            'validation_losses': validation_losses,
            'c_unnecessary_selected': int(2 in selected),
            'c_unnecessary_changed': int(2 in changed),
        }
    return predictions, metrics, detector


def run(raw):
    predictions = {'worlds': []}
    metrics = {'worlds': []}
    for world in raw['worlds']:
        one_predictions, one_metrics = run_track_one(world['one'])
        try:
            two_predictions, two_metrics, detector = run_track_two(world['two'])
        except ValueError as exc:
            raise ValueError(f'World {world["id"]}: {exc}') from exc
        predictions['worlds'].append({'id': world['id'], 'one': one_predictions, 'two': two_predictions})
        metrics['worlds'].append({'id': world['id'], 'one': one_metrics, 'two': two_metrics,
                                  'two_detector': detector})
    return predictions, metrics


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n',
                    encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Recompute V2 predictions from the synthetic inputs.')
    parser.add_argument('raw', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('metrics', type=Path)
    args = parser.parse_args()
    raw = json.loads(args.raw.read_text(encoding='utf-8'))
    predictions, metrics = run(raw)
    write_json(args.predictions, predictions)
    write_json(args.metrics, metrics)


if __name__ == '__main__':
    main()
