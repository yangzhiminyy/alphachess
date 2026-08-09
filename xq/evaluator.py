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
	started_at: float = field(default_factory=time.perf_counter)

	def to_dict(self) -> Dict[str, float]:
		elapsed = max(time.perf_counter() - self.started_at, 1e-9)
		return {
			"requests": self.requests,
			"forward_calls": self.forward_calls,
			"average_batch_size": self.total_batch_size / max(self.forward_calls, 1),
			"max_batch_size": self.max_batch_size,
			"positions_per_second": self.requests / elapsed,
			"evaluation_seconds": self.evaluation_seconds,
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
	) -> List[SparseEvaluation]:
		if not tensors:
			return []
		started = time.perf_counter()
		inputs = torch.stack(list(tensors)).to(self.device)
		with torch.inference_mode():
			logits, values = self.model(inputs)
		values_cpu = values.detach().cpu().tolist()
		results: List[SparseEvaluation] = []
		for row, actions in enumerate(legal_actions):
			indices = torch.tensor(list(actions), dtype=torch.long, device=self.device)
			if indices.numel() == 0:
				results.append(({}, float(values_cpu[row])))
				continue
			probs = torch.softmax(logits[row].index_select(0, indices), dim=0).detach().cpu().tolist()
			results.append((dict(zip(actions, map(float, probs))), float(values_cpu[row])))
		batch_size = len(tensors)
		self.metrics.requests += batch_size
		self.metrics.forward_calls += 1
		self.metrics.total_batch_size += batch_size
		self.metrics.max_batch_size = max(self.metrics.max_batch_size, batch_size)
		self.metrics.evaluation_seconds += time.perf_counter() - started
		return results

	def __call__(self, state, legal_actions: Sequence[int]) -> SparseEvaluation:
		return self.evaluate_tensors([self.encode(state)], [legal_actions])[0]

	def snapshot_metrics(self) -> Dict[str, float]:
		return self.metrics.to_dict()

	def close(self) -> None:
		return None


@dataclass
class _Request:
	tensor: torch.Tensor
	legal_actions: Sequence[int]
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
	) -> None:
		if max_batch_size <= 0:
			raise ValueError("max_batch_size must be positive")
		self.evaluator = evaluator
		self.network_version = evaluator.network_version
		self.generation = evaluator.generation
		self.max_batch_size = max_batch_size
		self.max_wait_s = max(0.0, max_wait_ms) / 1000.0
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
	):
		direct = NeuralEvaluator.from_path(path, device, expected_network_version)
		return cls(direct, max_batch_size=max_batch_size, max_wait_ms=max_wait_ms)

	def __call__(self, state, legal_actions: Sequence[int]) -> SparseEvaluation:
		if self._closed:
			raise RuntimeError("evaluator is closed")
		request = _Request(self.evaluator.encode(state), tuple(legal_actions))
		self._queue.put(request)
		request.done.wait()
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
				results = self.evaluator.evaluate_tensors(
					[request.tensor for request in batch],
					[request.legal_actions for request in batch],
				)
				for request, result in zip(batch, results):
					request.result = result
			except BaseException as exc:
				for request in batch:
					request.error = exc
			finally:
				for request in batch:
					request.done.set()

	def snapshot_metrics(self) -> Dict[str, float]:
		return self.evaluator.snapshot_metrics()

	def close(self) -> None:
		if self._closed:
			return
		self._closed = True
		self._queue.put(None)
		self._thread.join(timeout=10.0)
