import os, sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    if not masks:
        return -1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in masks:
        for k in keep:
            if m & ~k == 0:
                break
        else:
            keep.append(m)
    masks = keep
    # essential sets
    base = 0
    uncovered = full
    while True:
        cnt = [0] * U
        last = [0] * U
        for m in masks:
            mm = m & uncovered
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                cnt[e] += 1
                last[e] = m
                mm ^= b
        forced = 0
        for e in range(U):
            if uncovered >> e & 1 and cnt[e] == 1:
                forced |= last[e]
        if not forced:
            break
        # count distinct forced sets
        fm = []
        for m in masks:
            if m & uncovered and m in [last[e] for e in range(U) if uncovered >> e & 1 and cnt[e] == 1]:
                fm.append(m)
        base += len(set(fm))
        uncovered &= ~forced
        if not uncovered:
            return base
    masks = list({m & uncovered for m in masks if m & uncovered})
    masks.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in masks:
        for k in keep:
            if m & ~k == 0:
                break
        else:
            keep.append(m)
    masks = keep
    by_elem = [[] for _ in range(U)]
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            by_elem[b.bit_length() - 1].append(m)
            mm ^= b
    # kill[e]: elements sharing a set with e (for packing lower bound)
    kill = [0] * U
    for e in range(U):
        km = 0
        for m in by_elem[e]:
            km |= m
        kill[e] = km
    elem_order = sorted(range(U), key=lambda e: len(by_elem[e]))
    maxsz = masks[0].bit_count()
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    # greedy upper bound, a few deterministic tie variants
    ub = 10 ** 9
    for variant in range(3):
        rem = uncovered
        cnt = 0
        while rem:
            if variant == 0:
                best = max(masks, key=lambda m: (m & rem).bit_count())
            elif variant == 1:
                best = max(masks, key=lambda m: ((m & rem).bit_count(), m.bit_count()))
            else:
                # prefer sets covering rare elements
                best = None
                best_score = -1.0
                for m in masks:
                    gain = m & rem
                    if not gain:
                        continue
                    score = 0.0
                    g = gain
                    while g:
                        b = g & -g
                        score += 1.0 / len(by_elem[b.bit_length() - 1])
                        g ^= b
                    if score > best_score:
                        best_score = score
                        best = m
            rem &= ~best
            cnt += 1
        if cnt < ub:
            ub = cnt
    def packing_lb(rem, cap):
        cnt = 0
        r = rem
        while r:
            # pick element in r with smallest kill intersection
            best_e = -1
            best_k = 10 ** 9
            rr = r
            while rr:
                b = rr & -rr
                e = b.bit_length() - 1
                kc = (kill[e] & r).bit_count()
                if kc < best_k:
                    best_k = kc
                    best_e = e
                    if kc <= 2:
                        break
                rr ^= b
            cnt += 1
            if cnt > cap:
                return cnt
            r &= ~kill[best_e]
        return cnt
    lb = 0
    pc = uncovered.bit_count()
    while prefix[lb] < pc:
        lb += 1
    lb = max(lb, packing_lb(uncovered, ub))
    if lb >= ub:
        return base + ub
    seen = {}
    def dfs(rem, k):
        if not rem:
            return True
        if k == 0:
            return False
        pc = rem.bit_count()
        if prefix[k] < pc:
            return False
        if k == 1:
            for m in masks:
                if m & rem == rem:
                    return True
            return False
        prev = seen.get(rem)
        if prev is not None and prev >= k:
            return False
        # cheap packing bound, first-element order, early exit
        cnt = 0
        r = rem
        while r:
            b = r & -r
            cnt += 1
            if cnt > k:
                seen[rem] = k
                return False
            r &= ~kill[b.bit_length() - 1]
        cand = None
        for e in elem_order:
            if rem >> e & 1:
                lst = by_elem[e]
                if cand is None or len(lst) < len(cand):
                    cand = lst
                    if len(lst) <= 2:
                        break
        need_gain = pc - prefix[k - 1]
        for m in cand:
            if (m & rem).bit_count() < need_gain:
                continue
            if dfs(rem & ~m, k - 1):
                return True
        seen[rem] = k
        return False
    for k in range(lb, ub):
        seen.clear()
        if dfs(uncovered, k):
            return base + k
    return base + ub

def main():
    inp = "/input"
    try:
        names = os.listdir(inp)
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(inp, name), "rb") as f:
            data = f.read()
    else:
        name = "entry.in"
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    out = []
    if nums:
        t = nums[0]
        i = 1
        for _ in range(t):
            U, M = nums[i], nums[i + 1]
            i += 2
            masks = []
            for _ in range(M):
                k = nums[i]
                i += 1
                m = 0
                for _ in range(k):
                    m |= 1 << nums[i]
                    i += 1
                masks.append(m)
            out.append(str(solve_one(U, masks)))
    text = "\n".join(out) + ("\n" if out else "")
    if names:
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name.rsplit(".", 1)[0] + ".out"), "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)

if __name__ == "__main__":
    main()
