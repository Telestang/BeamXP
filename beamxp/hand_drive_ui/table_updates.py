"""2026-11-07: Apply only changed Treeview rows within short Tk callbacks."""

import time


class TkSteps:
    """2026-11-07: Run a supersedable sequence of small Tk operations."""

    def __init__(self, owner, *, budget=.006, batch=32):
        self.owner, self.budget, self.batch = owner, budget, batch
        self.generation = 0
        self.after = None
        self.iterator = None

    def cancel(self):
        self.generation += 1
        if self.after is not None:
            self.owner.after_cancel(self.after)
            self.after = None
        iterator, self.iterator = self.iterator, None
        if (close := getattr(iterator, "close", None)) is not None:
            try:
                close()
            except ValueError:
                # 2026-11-07: A running sort can replace itself after a table
                # edit. Its generator returns immediately after that request.
                pass

    def start(self, steps, *, valid=lambda: True, completed=lambda: None):
        self.cancel()
        generation = self.generation
        iterator = self.iterator = iter(steps)

        def step():
            if generation != self.generation:
                return
            self.after = None
            if not valid():
                self.cancel()
                return
            deadline = time.perf_counter() + self.budget
            for _ in range(self.batch):
                try:
                    next(iterator)
                except StopIteration:
                    if generation == self.generation:
                        self.iterator = None
                        completed()
                    return
                if generation != self.generation:
                    return
                if time.perf_counter() >= deadline:
                    break
            self.after = self.owner.after(1, step)

        self.after = self.owner.after(1, step)


class TreeRowsWriter:
    def __init__(self, owner, tree, row_tags, *, budget=.006, batch=32):
        self.owner, self.tree, self.row_tags = owner, tree, row_tags
        self.budget, self.batch = budget, batch
        self.generation = 0
        self.after = None
        self.rows = {}
        self.branches = set()
        self.pending = False

    def cancel(self):
        self.generation += 1
        if self.after is not None:
            self.owner.after_cancel(self.after)
            self.after = None
        self.pending = False

    def invalidate(self, ids=()):
        for iid in ids:
            self.rows.pop(iid, None)

    def submit(self, rows, *, valid=lambda: True, completed=lambda: None, parents=None):
        self.cancel()
        generation = self.generation
        desired = {iid: (str(text), tuple(str(value) for value in values)) for iid, text, values in rows}
        self.desired = desired
        self.pending_kind = "table"
        self.parents = parents or {}
        previous = tuple(self.tree.get_children(""))
        desired_branches = set(self.parents.values())
        candidates = (self.branches | desired_branches).intersection(previous)
        live = {parent: items for parent in candidates if (items := self.tree.get_children(parent))}
        self.branches = set(live)
        if live:
            previous += tuple(child for parent in previous for child in live.get(parent, ()))
        existing = set(previous)
        if previous != getattr(self, "order", previous):
            self.rows.clear()
        order = [iid for iid in previous if iid in desired]
        seen = set(order)
        order.extend(iid for iid in desired if iid not in seen)
        self.order = tuple(order)
        delete = iter(iid for iid in reversed(previous) if iid not in desired)
        new_branches = desired_branches - self.branches
        update = iter(enumerate(order))
        self.pending = True
        phase = "delete"

        def step():
            nonlocal phase
            if generation != self.generation:
                return
            self.after = None
            if not valid():
                self.pending = False
                return
            deadline = time.perf_counter() + self.budget
            count = 0
            while count < self.batch and time.perf_counter() < deadline:
                if phase == "delete":
                    iid = next(delete, None)
                    if iid is not None:
                        self.tree.delete(iid)
                        self.rows.pop(iid, None)
                        count += 1
                        continue
                    phase = "update"
                item = next(update, None)
                if item is None:
                    self.pending = False
                    # 2026-11-07: Retained rows keep their live selection; do
                    # not restore a selection the user cleared during batching.
                    completed()
                    return
                index, iid = item
                text, values = desired[iid]
                tags = tuple(self.row_tags(index))
                target = text, values, tags
                if iid not in existing:
                    parent = self.parents.get(iid, "")
                    self.tree.insert(parent, "end", iid=iid, text=text, values=values, tags=tags)
                    if parent in new_branches:
                        self.branches.add(parent)
                        self.tree.item(parent, open=True)
                        new_branches.remove(parent)
                else:
                    cached = self.rows.get(iid)
                    if cached is None:
                        current = self.tree.item(iid)
                        cached = (str(current.get("text", "")),
                                  tuple(str(value) for value in current.get("values", ())),
                                  tuple(current.get("tags", ())))
                    if cached != target:
                        self.tree.item(iid, text=text, values=values, tags=tags)
                self.rows[iid] = target
                count += 1
            self.after = self.owner.after(1, step)

        self.after = self.owner.after(1, step)
        return order

    def patch(self, rows, *, valid=lambda: True, completed=lambda: None):
        """2026-11-08: Update existing rows without scanning unrelated widgets."""
        desired = getattr(self, "desired", {})
        changes = {iid: (str(text), tuple(str(value) for value in values))
                   for iid, text, values in rows if iid in desired}
        desired.update(changes)
        if self.pending and self.pending_kind == "table":
            # 2026-11-08: Keep not-yet-inserted rows and supersede old values.
            self.submit([(iid, text, values) for iid, (text, values) in desired.items()],
                        valid=valid, completed=completed, parents=self.parents)
            return
        pending_ids = getattr(self, "pending_ids", set()) if self.pending else set()
        self.cancel()
        generation = self.generation
        self.pending_kind = "patch"
        self.pending_ids = pending_ids | set(changes)
        updates = iter(tuple(self.pending_ids))
        self.pending = True

        def step():
            if generation != self.generation:
                return
            self.after = None
            if not valid():
                self.pending = False
                return
            deadline = time.perf_counter() + self.budget
            for _ in range(self.batch):
                iid = next(updates, None)
                if iid is None:
                    self.pending = False
                    completed()
                    return
                text, values = desired[iid]
                cached = self.rows.get(iid)
                if cached is None:
                    current = self.tree.item(iid)
                    cached = (str(current.get("text", "")),
                              tuple(str(value) for value in current.get("values", ())),
                              tuple(current.get("tags", ())))
                target = text, values, cached[2]
                if cached != target:
                    self.tree.item(iid, text=text, values=values)
                self.rows[iid] = target
                self.pending_ids.discard(iid)
                if time.perf_counter() >= deadline:
                    break
            self.after = self.owner.after(1, step)

        self.after = self.owner.after(1, step)
