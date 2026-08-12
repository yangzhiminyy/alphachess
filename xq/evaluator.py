from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .model_io import LoadedCheckpoint, load_checkpoint
from .nn import state_to_tensor


SparseEvaluation = Tuple[Dict[int, float], float]


@dataclass
class EvaluatorMetrics:
	requests: int = 0
	forward_calls: int = 0
	total_batch_size: int = 0
	max_batch_size: int = 0
	evaluation_seconds: float = 0.0
	forward_seconds: float = 0.0
	postprocessing_seconds: float = 0.0
	queue_wait_seconds: float = 0.0
	max_queue_wait_seconds: float = 0.0
	timeouts: int = 0
	errors: int = 0
	live: bool = True
	batch_size_histogram: Dict[int, int] = field(default_factory=dict)
	started_at: float = field(default_factory=time.perf_counter)
	_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

	def record_batch(
		self,
		batch_size: int,
		evaluation_seconds: float,
		forward_seconds: float,
		postprocessing_seconds: float,
		queue_waits: Sequence[float],
	) -> None:
		with self._lock:
			self.requests += batch_size
			self.forward_calls += 1
			self.total_batch_size += batch_size
			self.max_batch_size = max(self.max_batch_size, batch_size)
			self.evaluation_seconds += evaluation_seconds
			self.forward_seconds += forward_seconds
			self.postprocessing_seconds += postprocessing_seconds
			self.batch_size_histogram[batch_size] = self.batch_size_histogram.get(batch_size, 0) + 1
			if queue_waits:
				wait_total = sum(max(0.0, float(wait)) for wait in queue_waits)
				self.queue_wait_seconds += wait_total
				self.max_queue_wait_seconds = max(
					self.max_queue_wait_seconds,
					max(max(0.0, float(wait)) for wait in queue_waits),
				)

	def record_timeout(self) -> None:
		with self._lock:
			self.timeouts += 1

	def record_error(self) -> None:
		with self._lock:
			self.errors += 1

	def set_live(self, live: bool) -> None:
		with self._lock:
			self.live = bool(live)

	def to_dict(self) -> Dict[str, object]:
		elapsed = max(time.perf_counter() - self.started_at, 1e-9)
		with self._lock:
			return {
				"requests": self.requests,
				"forward_calls": self.forward_calls,
				"average_batch_size": self.total_batch_size / max(self.forward_calls, 1),
				"max_batch_size": self.max_batch_size,
				"positions_per_second": self.requests / elapsed,
				"evaluation_seconds": self.evaluation_seconds,
				"forward_seconds": self.forward_seconds,
				"postprocessing_seconds": self.postprocessing_seconds,
				"queue_wait_seconds": self.queue_wait_seconds,
				"average_queue_wait_ms": (
					1000.0 * self.queue_wait_seconds / max(self.requests, 1)
				),
				"max_queue_wait_ms": 1000.0 * self.max_queue_wait_seconds,
				"timeouts": self.timeouts,
				"errors": self.errors,
				"live": self.live,
				"batch_size_histogram": dict(sorted(self.batch_size_histogram.items())),
			}


class NeuralEvaluator:
	accepts_legal_actions = True

	def __init__(self, checkpoint: LoadedCheckpoint, device: torch.device) -> None:
		self.model = checkpoint.model.to(device).eval()
		self.network_version = checkpoint.network_version
		self.generation = checkpoint.generation
		self.device = device
		self.metrics = EvaluatorMetrics()

	@classmethod
	def from_path(cls, path: str, device: torch.device, expected_network_version: Optional[str] = None):
		return cls(load_checkpoint(path, device, expected_network_version), device)

	def encode(self, state) -> torch.Tensor:
		return state_to_tensor(state, network_version=self.network_version)

	def evaluate_tensors(
		self,
		tensors: Sequence[torch.Tensor],
		legal_actions: Sequence[Sequence[int]],
		queue_waits: Optional[Sequence[float]] = None,
	) -> List[SparseEvaluation]:
		if not tensors:
			return []
		if len(tensors) != len(legal_actions):
			raise ValueError("tensors and legal_actions must have the same length")
		if queue_waits is not None and len(queue_waits) != len(tensors):
			raise ValueError("queue_waits must match the tensor batch length")
		started = time.perf_counter()
		batch_size = len(tensors)
		try:
			inputs = torch.stack(list(tensors)).to(self.device)
			max_actions = max((len(actions) for actions in legal_actions), default=0)
			padded_width = max(1, max_actions)
			indices_cpu = torch.zeros((batch_size, padded_width), dtype=torch.long)
			valid_cpu = torch.zeros((batch_size, padded_width), dtype=torch.bool)
			for row, actions in enumerate(legal_actions):
				if not actions:
					continue
				action_tensor = torch.as_tensor(tuple(actions), dtype=torch.long)
				indices_cpu[row, : len(actions)] = action_tensor
				valid_cpu[row, : len(actions)] = True

			indices = indices_cpu.to(self.device)
			valid = valid_cpu.to(self.device)
			forward_started = time.perf_counter()
			start_event = end_event = None
			if self.device.type == "cuda":
				start_event = torch.cuda.Event(enable_timing=True)
				end_event = torch.cuda.Event(enable_timing=True)
				start_event.record()
			with torch.inference_mode():
				logits, values = self.model(inputs)
			if logits.ndim != 2 or logits.shape[0] != batch_size:
				raise ValueError("policy model must return [batch, actions] logits")
			if indices_cpu.numel() and (
				int(indices_cpu.min()) < 0 or int(indices_cpu.max()) >= logits.shape[1]
			):
				raise ValueError("legal action index exceeds policy output width")
			if start_event is not None and end_event is not None:
				end_event.record()

			post_started = time.perf_counter()
			legal_logits = logits.gather(1, indices)
			legal_logits = legal_logits.masked_fill(~valid, float("-inf"))
			# Empty legal-action rows are terminal in normal MCTS use.  Keep them
			# numerically finite here so direct callers still receive the value.
			empty_rows = ~valid.any(dim=1)
			legal_logits = torch.where(empty_rows.unsqueeze(1), 0.0, legal_logits)
			probs = torch.softmax(legal_logits, dim=1)
			probs = probs.masked_fill(~valid, 0.0)
			packed = torch.cat((probs, values.reshape(batch_size, 1)), dim=1).detach().cpu()
			finished = time.perf_counter()

			if start_event is not None and end_event is not None:
				forward_seconds = start_event.elapsed_time(end_event) / 1000.0
			else:
				forward_seconds = post_started - forward_started
			postprocessing_seconds = finished - post_started

			results: List[SparseEvaluation] = []
			for row, actions in enumerate(legal_actions):
				count = len(actions)
				row_probs = packed[row, :count].tolist()
				value = float(packed[row, padded_width])
				results.append((dict(zip(actions, map(float, row_probs))), value))
			self.metrics.record_batch(
				batch_size,
				finished - started,
				forward_seconds,
				postprocessing_seconds,
				queue_waits or (),
			)
			return results
		except BaseException:
			self.metrics.record_error()
			raise

	def __call__(self, state, legal_actions: Sequence[int]) -> SparseEvaluation:
		return self.evaluate_tensors([self.encode(state)], [legal_actions])[0]

	def snapshot_metrics(self) -> Dict[str, object]:
		return self.metrics.to_dict()

	def close(self) -> None:
		self.metrics.set_live(False)


@dataclass
class _Request:
	tensor: torch.Tensor
	legal_actions: Sequence[int]
	enqueued_at: float = field(default_factory=time.perf_counter)
	done: threading.Event = field(default_factory=threading.Event)
	result: Optional[SparseEvaluation] = None
	error: Optional[BaseException] = None


class BatchedNeuralEvaluator:
	accepts_legal_actions = True

	def __init__(
		self,
		evaluator: NeuralEvaluator,
		max_batch_size: int = 8,
		max_wait_ms: float = 2.0,
		queue_size: int = 256,
		request_timeout_s: float = 60.0,
	) -> None:
		if max_batch_size <= 0:
			raise ValueError("max_batch_size must be positive")
		self.evaluator = evaluator
		self.network_version = evaluator.network_version
		self.generation = evaluator.generation
		self.max_batch_size = max_batch_size
		self.max_wait_s = max(0.0, max_wait_ms) / 1000.0
		self.request_timeout_s = max(0.1, float(request_timeout_s))
		self._queue: queue.Queue[Optional[_Request]] = queue.Queue(maxsize=queue_size)
		self._closed = False
		self._thread = threading.Thread(target=self._run, name="alphachess-gpu-evaluator", daemon=True)
		self._thread.start()

	@classmethod
	def from_path(
		cls,
		path: str,
		device: torch.device,
		expected_network_version: Optional[str] = None,
		max_batch_size: int = 8,
		max_wait_ms: float = 2.0,
		request_timeout_s: float = 60.0,
	):
		direct = NeuralEvaluator.from_path(path, device, expected_network_version)
		return cls(
			direct,
			max_batch_size=max_batch_size,
			max_wait_ms=max_wait_ms,
			request_timeout_s=request_timeout_s,
		)

	def __call__(self, state, legal_actions: Sequence[int]) -> SparseEvaluation:
		if self._closed:
			raise RuntimeError("evaluator is closed")
		request = _Request(self.evaluator.encode(state), tuple(legal_actions))
		try:
			self._queue.put(request, timeout=self.request_timeout_s)
		except queue.Full as exc:
			self.evaluator.metrics.record_timeout()
			raise TimeoutError("timed out enqueueing a neural evaluation") from exc
		if not request.done.wait(timeout=self.request_timeout_s):
			self.evaluator.metrics.record_timeout()
			raise TimeoutError("timed out waiting for a neural evaluation")
		if request.error is not None:
			raise RuntimeError("batched neural evaluation failed") from request.error
		assert request.result is not None
		return request.result

	def _run(self) -> None:
		while True:
			first = self._queue.get()
			if first is None:
				return
			batch = [first]
			deadline = time.perf_counter() + self.max_wait_s
			while len(batch) < self.max_batch_size:
				remaining = deadline - time.perf_counter()
				if remaining <= 0:
					break
				try:
					request = self._queue.get(timeout=remaining)
				except queue.Empty:
					break
				if request is None:
					self._queue.put(None)
					break
				batch.append(request)
			try:
				batch_started = time.perf_counter()
				results = self.evaluator.evaluate_tensors(
					[request.tensor for request in batch],
					[request.legal_actions for request in batch],
					queue_waits=[batch_started - request.enqueued_at for request in batch],
				)
				for request, result in zip(batch, results):
					request.result = result
			except BaseException as exc:
				for request in batch:
					request.error = exc
			finally:
				for request in batch:
					request.done.set()

	def snapshot_metrics(self) -> Dict[str, object]:
		return self.evaluator.snapshot_metrics()

	def close(self) -> None:
		if self._closed:
			return
		self._closed = True
		deadline = time.perf_counter() + min(10.0, self.request_timeout_s)
		while self._thread.is_alive():
			try:
				self._queue.put(None, timeout=0.1)
				break
			except queue.Full:
				if time.perf_counter() >= deadline:
					self.evaluator.metrics.record_timeout()
					break
		self._thread.join(timeout=max(0.0, deadline - time.perf_counter()))
		self.evaluator.close()
