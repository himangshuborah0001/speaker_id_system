"""
Worker seam for production scaling (Phase 10).

This starts as an in-process queue so the pipeline can be developed and
tested without standing up Kafka/RabbitMQ. To scale horizontally later:

  1. Replace `queue.Queue` with a Kafka consumer (e.g. `kafka-python`),
     subscribed to an "incoming-audio" topic.
  2. Run this file as multiple independent processes/containers; each
     becomes one consumer in the same consumer group so Kafka
     load-balances audio files across workers automatically.
  3. Point ingestion (folder watcher / upload endpoint) at producing to
     that topic instead of calling `queue.put` directly.

The `SpeakerIdPipeline` object itself is already stateless per call, so no
changes are needed there to support multiple worker processes.
"""
from __future__ import annotations

import logging
import queue
import threading

from pipeline import SpeakerIdPipeline

logger = logging.getLogger("worker")
logging.basicConfig(level=logging.INFO)


class InProcessWorkerPool:
    def __init__(self, num_workers: int = 2, **pipeline_kwargs):
        self.task_queue: "queue.Queue[str]" = queue.Queue()
        self.pipeline = SpeakerIdPipeline(**pipeline_kwargs)
        self.threads = [
            threading.Thread(target=self._worker_loop, daemon=True)
            for _ in range(num_workers)
        ]

    def start(self) -> None:
        for t in self.threads:
            t.start()
        logger.info("Started %d worker threads", len(self.threads))

    def submit(self, audio_path: str) -> None:
        self.task_queue.put(audio_path)

    def _worker_loop(self) -> None:
        while True:
            audio_path = self.task_queue.get()
            try:
                call_id = self.pipeline.process_file(audio_path)
                logger.info("Processed %s -> call_id=%s", audio_path, call_id)
            except Exception:
                logger.exception("Failed to process %s", audio_path)
            finally:
                self.task_queue.task_done()


if __name__ == "__main__":
    import sys

    pool = InProcessWorkerPool(num_workers=2)
    pool.start()
    for path in sys.argv[1:]:
        pool.submit(path)
    pool.task_queue.join()
