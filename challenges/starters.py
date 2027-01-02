"""Two CPU mini-games. Python 3.8+ with no dependencies or downloads.

Run both with python3 starters.py or pass cache-rush or echo-match.
Edit only evict or align. Beat the example on seed 2027, then try --seed 91.
The goal is to generalize to fresh seeds. Use only function arguments, with
no global state, input/output, generator inspection or hardcoded answers.
Each seed has 24 independent 640-request streams and 96 text pairs.
Scores are local practice results. Report seed, raw counts and your method.
"""
import argparse
import difflib
import random

SLOTS = 8
CACHE_CASES = 24
TEXT_CASES = 96
SEED = 2027


# EDIT HERE. Both examples leave room for improvement.
def evict(residents, history, incoming):
    """Cache Rush. A miss needs space. Return the ID to evict.

    residents is a tuple of 8 distinct IDs, oldest insertion first. history
    is a tuple of up to 64 prior requests, oldest first. Return incoming
    to skip caching it. Hits are automatic. Maximize the fraction of hits.
    """
    # Example policy. Drop the least recently requested item.
    recent = {item: index for index, item in enumerate(history)}
    return min(residents, key=lambda item: recent.get(item, -1))


def align(clean, noisy):
    """Echo Match. Recover original letters that survived editing.

    Return a list of zero-based (clean_index, noisy_index) tuples. Each
    pair must match equal letters. Both indices must strictly increase.
    Example for 'AB' and 'AXB' is [(0, 0), (1, 2)]. Maximize pooled F1.
    """
    # Example policy. Find contiguous equal blocks, then fill smaller gaps.
    blocks = difflib.SequenceMatcher(None, clean, noisy, autojunk=False)
    return [(i + k, j + k) for i, j, n in blocks.get_matching_blocks()
            for k in range(n)]


# FIXED BENCHMARK. Keep all code below unchanged for comparable results.
def fifo(residents, history, incoming):
    return residents[0]


def diagonal(clean, noisy):
    return [(i, i) for i, (a, b) in enumerate(zip(clean, noisy)) if a == b]


def requests(rng):
    # Ten phases of 64 requests. A small hot set competes with one-off scans.
    for _ in range(10):
        hot = rng.sample(range(48), 6)
        start = rng.randrange(8, 48)
        for t in range(64):
            if start <= t < start + 12:
                yield 48 + t - start
            elif rng.random() < 0.8:
                yield rng.choice(hot)
            else:
                yield rng.randrange(48)


def hits(policy, stream):
    loaded, history = [], []
    count = 0
    for incoming in stream:
        if incoming in loaded:
            count += 1
        elif len(loaded) < SLOTS:
            loaded.append(incoming)
        else:
            victim = policy(tuple(loaded), tuple(history[-64:]), incoming)
            if type(victim) is not int or (victim != incoming and victim not in loaded):
                raise ValueError("evict must return a resident ID or the incoming ID")
            if victim != incoming:
                loaded.remove(victim)
                loaded.append(incoming)
        history.append(incoming)
    return count


def text_pair(rng):
    # A 72-letter message with repeated motifs. Its echo has insertions,
    # deletions and substitutions. Only unchanged original letters count.
    letters = 'ABCDEFGH'
    motifs = [''.join(rng.choice(letters) for _ in range(6)) for _ in range(5)]
    clean = ''.join(rng.choice(motifs) for _ in range(12))
    out, truth = [], set()
    for i, letter in enumerate(clean):
        if rng.random() < 0.14:
            out.append(rng.choice(letters))
        draw = rng.random()
        if draw < 0.12:
            continue
        if draw < 0.22:
            out.append(rng.choice(letters.replace(letter, '')))
        else:
            truth.add((i, len(out)))
            out.append(letter)
    return clean, ''.join(out), truth


def check_pairs(clean, noisy, pairs):
    if type(pairs) is not list or len(pairs) > min(len(clean), len(noisy)):
        raise ValueError("align must return a list of at most one pair per letter")
    a = b = -1
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2 or any(type(x) is not int for x in pair):
            raise ValueError("each pair must be an (int, int) tuple")
        i, j = pair
        if not (a < i < len(clean) and b < j < len(noisy) and clean[i] == noisy[j]):
            raise ValueError("pairs must increase in both texts and match equal letters")
        a, b = i, j
    return set(pairs)


def cache_score(policy, seed):
    rng = random.Random(seed)
    correct = total = 0
    for _ in range(CACHE_CASES):
        stream = tuple(requests(rng))
        correct += hits(policy, stream)
        total += len(stream)
    return correct / total, f'{correct}/{total} hits'


def text_score(policy, seed):
    rng = random.Random(seed)
    correct = predicted = actual = 0
    for _ in range(TEXT_CASES):
        clean, noisy, truth = text_pair(rng)
        pairs = check_pairs(clean, noisy, policy(clean, noisy))
        correct += len(pairs & truth)
        predicted += len(pairs)
        actual += len(truth)
    # Pooled F1 = 2 * true positives / (predicted + actual).
    score = 2 * correct / (predicted + actual) if predicted + actual else 1.0
    return score, f'{correct} correct, {predicted} predicted, {actual} true'


def compare(title, scorer, baseline, candidate, seed):
    print(title + ' | higher is better')
    for label, method in [('Baseline', baseline), ('Candidate', candidate)]:
        score, detail = scorer(method, seed)
        print(f'  {label} ({method.__name__}) {score:.4%}  [{detail}]')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', nargs='?', default='both',
                        choices=['both', 'cache-rush', 'echo-match'])
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    print(f'Practice | seed {args.seed}')
    if args.game in ('both', 'cache-rush'):
        compare('Cache Rush | hit rate', cache_score, fifo, evict, args.seed)
    if args.game in ('both', 'echo-match'):
        compare('Echo Match | pooled pair F1', text_score, diagonal, align, args.seed)


if __name__ == '__main__':
    main()
