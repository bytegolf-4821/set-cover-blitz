import os
import sys


def solve_one(universe_size, subsets):
    full = (1 << universe_size) - 1
    masks = []
    seen = set()
    union = 0
    for subset in subsets:
        mask = 0
        for element in subset:
            mask |= 1 << element
        union |= mask
        if mask and mask not in seen:
            seen.add(mask)
            masks.append(mask)
    if union != full:
        return -1
    if full in seen:
        return 1

    # A subset contained in another can never help a minimum cover.
    masks.sort(key=lambda mask: -mask.bit_count())
    kept = []
    for mask in masks:
        if not any(mask | other == other for other in kept):
            kept.append(mask)
    masks = kept
    largest = masks[0].bit_count()

    # Greedy cover gives the first upper bound.
    uncovered = full
    greedy = 0
    while uncovered:
        best_mask = max(masks, key=lambda mask: (mask & uncovered).bit_count())
        uncovered &= ~best_mask
        greedy += 1
    best = greedy

    # For each element, the subsets that contain it.
    covering = [[] for _ in range(universe_size)]
    for mask in masks:
        rest = mask
        while rest:
            low = rest & -rest
            covering[low.bit_length() - 1].append(mask)
            rest ^= low

    # Elements sharing a subset conflict: a set of pairwise conflicting
    # uncovered elements needs one distinct subset per element, which is
    # a strong lower bound.  conflict[e] holds every element that shares
    # some subset with e (including e itself).
    conflict = [0] * universe_size
    for element in range(universe_size):
        merged = 0
        for mask in covering[element]:
            merged |= mask
        conflict[element] = merged
    # Try the most constrained elements first when packing.
    packing_pairs = [
        (1 << element, conflict[element])
        for element in sorted(
            range(universe_size), key=lambda e: conflict[e].bit_count()
        )
    ]

    def packing_bound(uncovered, cap=100):
        count = 0
        rest = uncovered
        for bit, blocked in packing_pairs:
            if rest & bit:
                count += 1
                if count > cap:
                    return count
                rest &= ~blocked
                if not rest:
                    break
        return count

    lower = max(
        (universe_size + largest - 1) // largest,
        packing_bound(full),
    )
    if greedy == lower:
        return greedy

    sys.setrecursionlimit(10000)
    visited = {}

    def search(uncovered, chosen, limit):
        if not uncovered:
            return True
        if chosen >= limit:
            return False
        previous = visited.get(uncovered)
        if previous is not None and previous <= chosen:
            return False
        visited[uncovered] = chosen
        remaining = uncovered.bit_count()
        bound = (remaining + largest - 1) // largest
        if chosen + bound > limit:
            return False
        if packing_bound(uncovered, limit - chosen) > limit - chosen:
            return False
        # Branch on the uncovered element with the fewest choices.
        options = None
        rest = uncovered
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            rest ^= low
            candidates = covering[element]
            if options is None or len(candidates) < len(options):
                options = candidates
                if len(options) == 1:
                    break
        # Biggest gain first; drop candidates dominated on what is left.
        gains = sorted(
            ((mask & uncovered).bit_count(), mask) for mask in options
        )[::-1]
        kept = []
        for _, mask in gains:
            part = mask & uncovered
            if not any(part | other == other for other in kept):
                kept.append(part)
                if search(uncovered & ~mask, chosen + 1, limit):
                    return True
        return False

    # Decide coverability for the lower bound, then one more, and so on;
    # the greedy cover caps how far this ever has to go.
    for target in range(lower, greedy):
        visited.clear()
        if search(full, 0, target):
            return target
    return greedy


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))

    position = 0
    answers = []
    if numbers:
        instances = numbers[0]
        position = 1
        for _ in range(instances):
            universe_size = numbers[position]
            subset_count = numbers[position + 1]
            position += 2
            subsets = []
            for _ in range(subset_count):
                size = numbers[position]
                position += 1
                subsets.append(numbers[position:position + size])
                position += size
            answers.append(str(solve_one(universe_size, subsets)))

    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(output_dir, output_name), "w") as handle:
        if answers:
            handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
