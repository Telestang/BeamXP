"""2026-11-12: Count overlapping preparation phases without filling the bar early."""

from threading import Lock


def combined_preparation_progress(progress):
    if progress is None:
        return None
    weights = {"sweep_parts": .35, "prepare_surgery_masks": .03, "detect_surgery_glyphs": .25}
    completed = dict.fromkeys(weights, 0.)
    lock = Lock()

    def report(event):
        phase = event.get("phase")
        with lock:
            if phase in weights:
                total, current = event.get("total", 0), event.get("current", 0)
                fraction = current / total if total else float(event.get("event") == "end")
                completed[phase] = max(completed[phase], min(1., max(0., fraction)))
                event = {**event, "stage_fraction": .01 + sum(weights[key] * value
                                                               for key, value in completed.items())}
            progress(event)

    return report
