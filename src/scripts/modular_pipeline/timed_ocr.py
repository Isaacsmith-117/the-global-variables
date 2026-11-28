"""Bound time spent waiting for fast OCR on a matched station passage."""

from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter


class TimedOCR:
    # Leave time in the three-second station budget to emit the decision.
    budget_seconds = 2.85

    def __init__(self, reader):
        self.reader = reader
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast-ocr")
        self.pending = None

    @classmethod
    def from_directory(cls, directory):
        if __package__:
            from .fast_ocr import FastBottleOCR
            from .fast_ocr_models import FastOCRModels
        else:
            from fast_ocr import FastBottleOCR
            from fast_ocr_models import FastOCRModels
        models = FastOCRModels(directory)
        models.warmup()
        return cls(FastBottleOCR(models))

    def inspect(self, crops, boxes, started):
        """The offline runner calls sequentially. A late result belongs only to its original bottle."""
        cutoff = started + self.budget_seconds

        def finished(future):
            remaining = cutoff - perf_counter()
            return remaining > 0 and bool(wait([future], timeout=remaining).done)

        # A timed-out native call can still be running. Never queue a backlog behind it.
        if (self.pending is None or finished(self.pending)) and perf_counter() < cutoff:
            self.pending = self.worker.submit(self.reader.read_bottle, crops, boxes,
                                              can_retry=lambda: perf_counter() < cutoff)
            if finished(self.pending):
                evidence, fields = self.pending.result()
                self.pending = None
                if perf_counter() < cutoff:
                    return {"ocr_status": "complete", "ocr": evidence, "ocr_fields": fields}

        fields = {name: {"status": "timeout", "value": None}
                  for name in ("tare_kg", "approval_until_date")}
        return {"ocr_status": "timeout", "ocr": {}, "ocr_fields": fields}

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
