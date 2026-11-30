"""2026-11-12: Resolve unique recipes first, compose them with bounded threads."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed


class MaterialBatch:
    def __init__(self):
        self.jobs = []
        self.results = []
        self.reported = set()

    def add(self, compute):
        index = len(self.jobs)
        self.jobs.append(compute)
        return index

    def run(self, workers, on_completed=lambda _index: None):
        def calculate(compute):
            errors, warnings = [], []
            try:
                return compute(errors, warnings), errors, warnings, None
            except Exception as exc:
                return None, errors, warnings, exc

        count = max(1, min(int(workers) or min(4, os.cpu_count() or 1), len(self.jobs) or 1))
        self.results = [None] * len(self.jobs)
        if count == 1:
            for index, job in enumerate(self.jobs):
                self.results[index] = calculate(job)
                on_completed(index)
        else:
            # 2026-11-12: Pillow resizing and NumPy blending run independently;
            # stage blending within a material retains its original order.
            with ThreadPoolExecutor(max_workers=count) as pool:
                futures = {pool.submit(calculate, job): index for index, job in enumerate(self.jobs)}
                for future in as_completed(futures):
                    index = futures[future]
                    self.results[index] = future.result()
                    on_completed(index)

    def result(self, index, errors, warnings):
        value, messages, notices, error = self.results[index]
        if index not in self.reported:
            if errors is not None:
                errors.extend(messages)
            if warnings is not None:
                for notice in notices:
                    if notice not in warnings:
                        warnings.append(notice)
            self.reported.add(index)
        if error is not None:
            raise error
        return value
