# Set Cover Blitz: exact minimum set cover by bitmask branch and bound,
# with dominated-set/redundant-element reduction and a packing bound.
import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    # drop empty / duplicate masks
    masks = list({m & full for m in masks if m & full})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if U == 0:
        return 0
    # remove dominated sets (subset of another)
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if m & k == m:
                break
        else:
            kept.append(m)
    masks = kept
    # remove redundant elements: f is redundant if every set containing
    # some other element e also contains f (covering e covers f).
    # coverers[e] = bitmask over set indices
    changed = True
    while changed and U > 1:
        changed = False
        coverers = [0] * U
        for i, m in enumerate(masks):
            mm = m
            while mm:
                b = mm & -mm
                coverers[b.bit_length() - 1] |= 1 << i
                mm ^= b
        redundant = 0
        for f in range(U):
            cf = coverers[f]
            for e in range(U):
                if e != f and coverers[e] & ~cf == 0 and (coverers[e] != cf or e < f):
                    redundant |= 1 << f
                    break
        if redundant and redundant != full:
            keep_bits = [e for e in range(U) if not (redundant >> e) & 1]
            remap = {e: i for i, e in enumerate(keep_bits)}
            new_masks = []
            for m in masks:
                nm = 0
                mm = m & ~redundant
                while mm:
                    b = mm & -mm
                    nm |= 1 << remap[b.bit_length() - 1]
                    mm ^= b
                if nm:
                    new_masks.append(nm)
            masks = list(set(new_masks))
            U = len(keep_bits)
            full = (1 << U) - 1
            changed = True
    # split into connected components (elements linked by a set)
    parent = list(range(U))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for m in masks:
        elems = []
        mm = m
        while mm:
            b = mm & -mm
            elems.append(b.bit_length() - 1)
            mm ^= b
        r = find(elems[0])
        for e in elems[1:]:
            parent[find(e)] = r
    comps = {}
    for e in range(U):
        comps.setdefault(find(e), []).append(e)
    if len(comps) > 1:
        total = 0
        for elems in comps.values():
            remap = {e: i for i, e in enumerate(elems)}
            cmasks = []
            for m in masks:
                if m >> elems[0] & 1 or any((m >> e) & 1 for e in elems):
                    nm = 0
                    mm = m
                    while mm:
                        b = mm & -mm
                        e = b.bit_length() - 1
                        if e in remap:
                            nm |= 1 << remap[e]
                        mm ^= b
                    if nm:
                        cmasks.append(nm)
            total += solve_one(len(elems), cmasks)
        return total
    return branch_and_bound(U, masks, full)

def branch_and_bound(U, masks, full):
    n = len(masks)
    sizes = [m.bit_count() for m in masks]
    max_size = max(sizes)
    # sets covering each element
    cover = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            cover[b.bit_length() - 1].append(i)
            mm ^= b
    # conflict[e]: elements that share a set with e (for packing bound)
    conflict = [0] * U
    for e in range(U):
        c = 0
        for i in cover[e]:
            c |= masks[i]
        conflict[e] = c
    # greedy upper bound, several deterministic variants
    best = [10 ** 9]
    def greedy(score):
        uncovered = full
        chosen = []
        while uncovered:
            bi, bs = -1, -1
            for i in range(n):
                g = (masks[i] & uncovered).bit_count()
                if g:
                    s = score(g, sizes[i], i)
                    if s > bs:
                        bs, bi = s, i
            chosen.append(bi)
            uncovered &= ~masks[bi]
        # drop redundant chosen sets
        cov = [0] * U
        for i in chosen:
            mm = masks[i]
            while mm:
                b = mm & -mm
                cov[b.bit_length() - 1] += 1
                mm ^= b
        cnt = len(chosen)
        for i in chosen:
            mm = masks[i]
            ok = True
            while mm:
                b = mm & -mm
                if cov[b.bit_length() - 1] < 2:
                    ok = False
                    break
                mm ^= b
            if ok:
                cnt -= 1
                mm = masks[i]
                while mm:
                    b = mm & -mm
                    cov[b.bit_length() - 1] -= 1
                    mm ^= b
        if cnt < best[0]:
            best[0] = cnt
    greedy(lambda g, s, i: g)
    greedy(lambda g, s, i: g * 1000 - s)
    greedy(lambda g, s, i: g * g)
    def packing_bound(uncovered):
        cnt = 0
        u = uncovered
        while u:
            # pick element whose conflict covers fewest uncovered
            be, bc = -1, 10 ** 9
            mm = u
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                c = (conflict[e] & u).bit_count()
                if c < bc:
                    bc, be = c, e
                    if c == 1:
                        break
                mm ^= b
            cnt += 1
            u &= ~conflict[be]
        return cnt
    seen = {}
    def dfs(uncovered, depth):
        if not uncovered:
            if depth < best[0]:
                best[0] = depth
            return
        if depth + 1 >= best[0]:
            return
        prev = seen.get(uncovered)
        if prev is not None and prev <= depth:
            return
        seen[uncovered] = depth
        # lower bounds
        pc = uncovered.bit_count()
        lb = -(-pc // max_size)
        if depth + lb >= best[0]:
            return
        if depth + packing_bound(uncovered) >= best[0]:
            return
        # branch on uncovered element with fewest covering sets
        be, bcands = -1, None
        mm = uncovered
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            cands = cover[e]
            if bcands is None or len(cands) < len(bcands):
                be, bcands = e, cands
                if len(cands) <= 2:
                    break
            mm ^= b
        gains = []
        for i in bcands:
            g = masks[i] & uncovered
            gains.append((g.bit_count(), g))
        gains.sort(key=lambda x: -x[0])
        # skip candidates whose gain is a subset of an earlier candidate's
        tried = []
        for gc, g in gains:
            dominated = False
            for t in tried:
                if g & t == g:
                    dominated = True
                    break
            if dominated:
                continue
            tried.append(g)
            dfs(uncovered & ~g, depth + 1)
            if depth + 1 >= best[0]:
                return
    dfs(full, 0)
    return best[0]

def main():
    data = sys.stdin.buffer.read().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out = []
    for _ in range(t):
        try:
            U = int(next(it)); M = int(next(it))
        except StopIteration:
            break
        masks = []
        for _ in range(M):
            k = int(next(it))
            m = 0
            for _ in range(k):
                m |= 1 << int(next(it))
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
